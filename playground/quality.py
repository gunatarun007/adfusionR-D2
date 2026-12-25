"""Proof V2 local critic. Report uncertain observations separately from defects."""

import json, time
import cv2 as cv
import numpy as np
import psutil
from .physical_review import rectify
from .agent_cv import MOVIES
from .agent_tools import ToolError


def status(fail, known):
    return "FAIL" if fail else "PASS" if known else "UNKNOWN"


def observe(src, out, q):
    raw = rectify(src, q).astype(np.float32)
    rgb = rectify(out, q).astype(np.float32)
    # Native-pixel difference at the projected boundary, excluding source edges.
    x, y, w, h = cv.boundingRect(q)
    x, y = max(0, x - 4), max(0, y - 4)
    roi = np.s_[y : y + h + 8, x : x + w + 8]
    diff = cv.absdiff(out[roi], src[roi])
    edge = np.zeros(diff.shape[:2], np.uint8)
    cv.polylines(edge, [np.int32(q - [x, y])], True, 255, 3)
    ring = cv.dilate(edge, np.ones((9, 9), np.uint8))
    cv.fillConvexPoly(ring, np.int32(q - [x, y]), 0)
    wall = cv.mean(src[roi], ring)[:3] if ring.any() else raw.mean((0, 1))
    return rgb, raw, np.float32(wall), float(np.mean(cv.mean(diff, edge)[:3]))


def changes(prev, cur):
    a, b, w, e = prev
    c, d, u, f = cur
    z = (c - a) - (u - w)
    inside = z[6:-6, 6:-6]
    tiles = cv.resize(np.abs(inside).mean(2), (12, 16), interpolation=cv.INTER_AREA)
    y, x = np.unravel_index(tiles.argmax(), tiles.shape)
    delta = inside.mean((0, 1))
    contrast = lambda v: float(np.abs(v[6:-6, 6:-6]).mean())
    base = contrast(a - b)
    now = contrast(c - d)
    edge = (
        float(
            np.abs(z[:4]).mean()
            + np.abs(z[-4:]).mean()
            + np.abs(z[:, :4]).mean()
            + np.abs(z[:, -4:]).mean()
        )
        / 4
    )
    return dict(
        brightness=float(delta.mean()),
        color=float(np.ptp(delta)),
        tile=float(tiles.max()),
        region=[int(x), int(y)],
        edge=edge,
        native_edge=abs(e - f),
        source_change=contrast(d - b),
        opacity_ratio=now / max(1, base),
        alpha_residual=contrast((c - d) - (a - b) * (now / max(1, base))),
        effect=now,
        prior_effect=base,
        texture=float(np.abs(cv.Laplacian(inside.mean(2), cv.CV_32F)).mean()),
    )


def classify(v):
    if v["prior_effect"] > 12 and v["effect"] < 3:
        return "disappearance"
    if v["prior_effect"] < 3 and v["effect"] > 12:
        return "reappearance"
    if v["color"] > 15:
        return "color"
    if (
        v["prior_effect"] > 12
        and abs(v["opacity_ratio"] - 1) > 0.38
        and v["alpha_residual"] < 3
    ):
        return "opacity"
    if abs(v["brightness"]) > 14:
        return "brightness"
    if v["edge"] > 15 or v["native_edge"] > 12:
        return "edge shimmer"
    if v["prior_effect"] > 12 and abs(v["opacity_ratio"] - 1) > 0.38:
        return "opacity"
    if v["tile"] > 34:
        return "localized flash"
    if v["texture"] > 24:
        return "texture instability"


def sequence(d, path, folder, a, start, end, q, focus, file):
    caps = [
        cv.VideoCapture(str(p))
        for p in (d.src, path, folder / MOVIES[1], folder / MOVIES[2])
    ]
    lo = max(start, min(focus - 3, end - 7))
    rows = []
    try:
        for cap, j in zip(caps, [lo, lo - start, max(0, lo - a), max(0, lo - a)]):
            cap.set(1, j)
        for i in range(lo, min(end, lo + 7)):
            src, out = [cap.read()[1] for cap in caps[:2]]
            if src is None or out is None:
                raise ToolError("Incomplete event evidence.")
            if path == folder / MOVIES[0] and src.shape != out.shape:
                x0, y0, x1, y1 = d.box
                layout = src.copy()
                layout[y0:y1, x0:x1] = out
                out = layout
            valid = np.isfinite(q[i]).all()
            if valid:
                x, y, w, h = cv.boundingRect(q[i])
                roi = np.s_[max(0, y - 16) : y + h + 16, max(0, x - 16) : x + w + 16]
                crop = rectify(out, q[i])
            else:
                roi = np.s_[:, :]
                crop = np.zeros((128, 96, 3), np.uint8)
            overlays = [cap.read()[1] if i >= a else None for cap in caps[2:]]
            if not src[roi].size:
                roi = np.s_[:, :]
            tiles = [src[roi], out[roi], crop] + [
                v if v is not None else np.zeros_like(src) for v in overlays
            ]
            row = np.hstack(
                [cv.resize(v, (160, 110), interpolation=cv.INTER_AREA) for v in tiles]
            )
            cv.putText(row, str(i), (3, 16), 0, 0.5, (0, 255, 255), 1)
            rows.append(row)
    finally:
        for cap in caps:
            cap.release()
    if not cv.imwrite(str(file), np.vstack(rows)):
        raise ToolError("Cannot save event sequence.")


class Critic:
    def __init__(self, d, start, end, path):
        self.d = d
        self.start = start
        self.end = end
        self.path = path
        self.prefix = d.current + ("-full" if path == d.root / MOVIES[0] else "-proof")
        self.rows = []
        self.events = []
        self.prev = None
        self.start_time = time.perf_counter()
        self.proc = psutil.Process()
        self.rss = self.proc.memory_info().rss
        self.peak = self.rss
        self.stability = {}
        if (d.dest / "stability.npz").exists():
            with np.load(d.dest / "stability.npz") as z:
                self.stability = {k: z[k] for k in ("mask_delta", "opacity", "gain")}

    def event(self, kind, region="poster", confidence="medium"):
        i = self.rows[-1]["frame"]
        options = [
            "inspect_temporal_defects",
            "adjust_ad_placement",
            "switch_candidate",
        ]
        if kind in ("brightness", "color", "opacity"):
            options.insert(0, "tune_appearance")
        if kind == "mask instability":
            options.insert(0, "inspect_occlusion")
        if kind == "wall slip":
            options.insert(0, "refine_wall_geometry")
        self.events.append(
            dict(
                frame=i,
                local=i - self.start,
                seconds=round(i / self.d.meta["fps"], 4),
                kind=kind,
                region=region,
                severity="high" if confidence == "high" else "moderate",
                confidence=confidence,
                possible_cause={
                    "wall slip": "registration or parallax",
                    "mask instability": "foreground matte toggling",
                    "edge shimmer": "sampling or motion blur",
                    "brightness": "illumination or compositing change",
                    "opacity": "alpha or lighting change",
                    "color": "color integration",
                    "disappearance": "mask or lost anchor",
                    "reappearance": "mask or anchor return",
                }.get(kind, "local rendering or sampling change"),
                recovery=options,
            )
        )

    def frame(self, i, src, out, q, cov):
        row = dict(frame=i, coverage=float(cov), projected=bool(np.isfinite(q).all()))
        self.rows.append(row)
        if i % 10 == 0:
            self.peak = max(self.peak, self.proc.memory_info().rss)
        if (
            not np.isfinite(q).all()
            or (q < 0).any()
            or (q > np.array(src.shape[1::-1]) - 1).any()
        ):
            self.prev = None
            return
        cur = observe(src, out, q)
        j = i - self.d.span[0]
        if 0 <= j < self.d.span[1] - self.d.span[0]:
            row.update({k: float(v[j]) for k, v in self.stability.items()})
        if self.prev is not None:
            prev, coverage = self.prev
            v = changes(prev, cur)
            row.update(v)
            if v["source_change"] > 45:
                row["uncertain"] = "scene transition or rapid foreground"
            elif max(cov, coverage) >= 0.005:
                if (
                    max(abs(cov - coverage), row.get("mask_delta", 0)) > 0.12
                    and v["source_change"] < 3
                ):
                    self.event("mask instability", "foreground")
            else:
                row["clear"] = True
                kind = classify(v)
                if kind:
                    self.event(
                        kind,
                        v["region"] if kind == "localized flash" else "poster",
                        "high" if v["source_change"] < 4 else "medium",
                    )
        self.prev = cur, cov

    def finish(self, m, q, folder, a):
        clear = [v for v in self.rows if v.get("clear")]
        bright = np.array(
            [v.get("brightness", 0) if v.get("clear") else 0 for v in self.rows]
        )
        spectrum = np.abs(np.fft.rfft(bright - bright.mean()))
        freq = (
            float(np.argmax(spectrum) * self.d.meta["fps"] / len(bright))
            if spectrum.max() > 1
            else None
        )
        issues = {e["kind"] for e in self.events}
        count = m["projected_frames"]
        tracking = (
            m["wall_error_p95_px"] is not None
            and m["drift_p95_px"] is not None
            and m["wall_pairs"] >= max(3, count * 0.1)
            and m["drift_samples"] >= max(1, count // 60)
        )
        consistency = m["solver_consistency_px"]
        from .surface_evidence import plane_path

        path = plane_path(m, tracking)
        m["geometry_path"] = path or "unresolved orientation"
        geom = bool(path)
        rows = m.pop("baseline_rows")
        read = self.d.stats.get("readability") or {}
        dims = dict(
            geometry=status(consistency is not None and consistency > 1, geom),
            drift=status(
                "wall slip" in issues or (m["wall_error_p95_px"] or 0) > 2, tracking
            ),
            flicker=status(
                bool(issues - {"wall slip", "mask instability", "export mismatch"})
                or (m["clear_rgb_mae_p95"] or 0) > 12,
                len(clear) >= max(2, count * 0.25)
                and not any(v.get("uncertain") for v in self.rows),
            ),
            occlusion=status(
                "mask instability" in issues,
                all("mask_delta" in v for v in self.rows if v["coverage"] >= 0.005),
            )
            if any(v["coverage"] >= 0.005 for v in self.rows)
            else "NOT_APPLICABLE",
            readability=status(
                bool(read and read["poster"][1] < 10),
                bool(read and min(read["size_px"]) >= 24 and read["poster"][1] >= 20),
            ),
            integrity=status("export mismatch" in issues, True),
        )
        if m["failed_frames"] and "FAIL" not in dims.values():
            dims["flicker"] = "FAIL"
        unknown = [k for k, v in dims.items() if v == "UNKNOWN"]
        ranked = sorted(self.events, key=lambda e: e["severity"] != "high")
        selected = []
        for event in ranked:
            if len(selected) >= 5:
                break
            if all(abs(event["frame"] - s["frame"]) > 3 for s in selected):
                selected.append(event)
        for event in selected:
            name = f"{self.prefix}-{event['frame']}.jpg"
            sequence(
                self.d,
                self.path,
                folder,
                a,
                self.start,
                self.end,
                q,
                event["frame"],
                self.d.root / name,
            )
            event["sheet"] = name
        timeline = [0] * len(self.rows)
        for e in self.events:
            timeline[e["local"]] = 2 if e["severity"] == "high" else 1
        m.update(
            dimensions=dims,
            missing=unknown,
            passed=not unknown and "FAIL" not in dims.values(),
            anomalies=selected,
            event_count=len(self.events),
            timeline=timeline,
            peak_brightness=round(float(abs(bright).max()), 3),
            dominant_hz=freq,
            seconds=round(time.perf_counter() - self.start_time, 3),
            rss_growth_mb=round((self.peak - self.rss) / 1e6, 2),
            measurements=self.prefix + ".json",
        )
        (self.d.root / m["measurements"]).write_text(
            json.dumps(
                dict(summary=m, frames=self.rows, events=self.events, baselines=rows),
                allow_nan=False,
            )
        )
        return m


def brief(m):
    return {
        **{
            k: v
            for k, v in m.items()
            if k not in ("timeline", "anomalies", "measurements")
        },
        "events_to_review": m.get("anomalies", [])[:2],
    }


def references(d):
    """Local source lines near the projected wall. Never substitute for measured normals."""
    from adfusion.geometry import lines_in, vanishing
    from .direction import frames, SOURCE
    from .physical_review import planes

    info, pics = planes(d.dest)
    with np.load(d.dest / "motion.npz") as z:
        quads = z["quads"]
    indices = sorted({0, len(quads) // 2, len(quads) - 1})
    strips = []
    info["structural_checks"] = []
    for i, frame in zip(indices, frames(d.dest / SOURCE, indices)):
        q = quads[i]
        h, w = frame.shape[:2]
        center = q.mean(0)
        lines = lines_in(frame)
        mid = (lines[:, :2] + lines[:, 2:]) / 2
        near = lines[
            np.linalg.norm(mid - center, axis=1) < 2.5 * np.ptp(q, axis=0).max()
        ]
        delta = near[:, 2:] - near[:, :2]
        flat = near[abs(delta[:, 1]) < 0.5 * abs(delta[:, 0])]
        flat = flat[np.argsort(-np.linalg.norm(flat[:, 2:] - flat[:, :2], axis=1))[:24]]
        vp = vanishing((flat - [w / 2, h / 2, w / 2, h / 2]) / w)
        for l in np.int32(flat):
            cv.line(frame, tuple(l[:2]), tuple(l[2:]), (0, 240, 250), 2)
        cv.polylines(frame, [np.int32(q)], True, (0, 235, 50), 2)
        info["structural_checks"].append(
            dict(
                frame=i + d.span[0],
                lines=len(flat),
                vp_px=None
                if vp is None
                else (vp * w + [w / 2, h / 2]).round(1).tolist(),
            )
        )
        strips.append(cv.resize(frame, None, fx=220 / h, fy=220 / h))
    pics["Nearby lines / projection, temporal samples. Coplanarity unconfirmed."] = (
        np.hstack(strips)
    )
    return info, pics
