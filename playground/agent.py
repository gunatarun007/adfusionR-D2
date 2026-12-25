"""A single autonomous run. State is published atomically after each local or remote action."""

import json, sys, time, subprocess as sp
from pathlib import Path
import cv2 as cv
import numpy as np
from .agent_api import DirectorSession, MODEL, Unavailable
from .agent_tools import check, rectangle, safe_area, ToolError
from . import proof, quality, surface_evidence
from . import agent_cv as engine, physical_review, world
from .direction import frames, read, SOURCE
from .media import HERE


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=True), encoding="utf8"
    )
    for retry in range(5):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if retry == 4:
                raise
            time.sleep(0.025)


def down(im):
    ratio = min(1, 960 / max(im.shape[:2]))
    return cv.resize(im, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)


class Director:
    def __init__(self, root, limit, paid=False, cap=0):
        if not 5 <= limit <= 16:
            raise ValueError("Invalid tool limit")
        self.root = root
        self.meta = read(root / "source.json")
        self.w, self.h, self.n = [self.meta[k] for k in ("width", "height", "frames")]
        self.src = root / SOURCE
        self.t0 = time.monotonic()
        self.data = dict(
            model=MODEL.removesuffix(":free") if paid else MODEL,
            cap=cap,
            limit=limit,
            steps=[],
            calls=[],
            regions={},
            excluded=[],
            attempts=[],
            current="Inspecting keyframes",
            state="running",
        )
        self.api = DirectorSession(self.data["calls"], paid, cap)
        self.region = None
        self.holes = []
        self.seen = set()
        self.attempts = set()
        self.failed_tracks = set()
        self.plane_runs = set()
        self.pending_plane = False
        self.last_span = None
        self.error = None
        self.current = None
        self.reviewed = False
        self.images = []
        self.extended = None
        self.verified = None
        self.plane_review = None
        self.receipt = {}
        self.masks = {}
        self.proofs = {}
        self.data["proofs"] = []
        self.compared = False
        self.recovery_keys = set()

    def phase(self, state, **detail):
        self.data.setdefault("phases", []).append(
            dict(candidate=self.current, state=state, **detail)
        )

    def eligible(self):
        if self.current not in getattr(self, "proofs", {}):
            return False
        row = self.proofs[self.current][1]
        return bool(
            row.get("images")
            and row["metrics"]["passed"]
            and not any(
                c["candidate"] == self.current and not c["metrics"]["passed"]
                for c in self.data.get("full_checks", [])
            )
        )

    def checkpoint(self, label=None):
        if label:
            self.data["current"] = label
        self.data["seconds"] = round(time.monotonic() - self.t0, 2)
        calls = self.data["calls"]
        self.data["usd"] = (
            sum(c["usd"] for c in calls)
            if all(c["usd"] is not None for c in calls)
            else None
        )
        save(self.root / "agent.json", self.data)

    def pictures(self, pics):
        self.images = []
        refs = []
        for i, (label, im) in enumerate(pics.items()):
            if im is None:
                continue
            name = f"view-{len(self.data['steps'])}-{i}.jpg"
            if not cv.imwrite(str(self.root / name), down(im)):
                raise ToolError("Cannot save visual evidence.")
            refs.append(dict(label=label, file=name))
            self.images.append(im)
        return refs

    def options(self):
        choices = [
            "inspect_video",
            "get_keyframes",
            "get_frame",
            "detect_scene_boundaries",
            "isolate_region",
            "exclude_region",
            "decline",
        ]
        if self.region:
            choices += [
                "inspect_motion",
                "select_reference",
                "inspect_anchors",
                "detect_walls",
                "inspect_segmentation",
                "inspect_depth",
                "propose_placement",
                "solve_geometry",
                "track_surface",
            ]
            if self.attempts:
                choices += ["refine_placement"]
        if (
            not self.current
            and self.region
            and getattr(self, "box", self.region) not in self.plane_runs
            and len(self.attempts) < 3
        ):
            choices.append("initialize_wall_plane")
            if self.pending_plane:
                return ["initialize_wall_plane"] + (
                    ["compare_attempts"] if getattr(self, "proofs", {}) else []
                )
        if self.current:
            choices += ["inspect_persistent_anchor", "inspect_readability"]
            if self.extended == self.current:
                choices.append("verify_recovery")
            elif hasattr(self, "span") and self.span != (0, self.n):
                choices.append("relocalize_wall")
            choices += ["inspect_occlusion", "inspect_planes", "inspect_temporal"]
            if (
                getattr(self, "stats", {}).get("geometry") != "Low"
                or self.plane_review == self.current
            ):
                choices.extend(["render_preview", "render_proof_10s"])
            if self.current in getattr(self, "proofs", {}):
                choices += [
                    "inspect_proof",
                    "inspect_flicker",
                    "check_wall_alignment",
                    "inspect_temporal_defects",
                    "compare_attempts",
                ]
                if len(self.attempts) < 3:
                    choices += [
                        "refine_wall_geometry",
                        "adjust_ad_placement",
                        "tune_appearance",
                        "switch_candidate",
                    ]
                    if (
                        getattr(self, "spatial_rows", None)
                        and self.box == (0, 0, self.w, self.h)
                        and not self.holes
                    ):
                        choices.append("try_spatial_anchor")
                choices = [
                    k
                    for k in choices
                    if k
                    not in ("render_preview", "render_proof_10s", "relocalize_wall")
                ]
            if (
                not self.current in getattr(self, "proofs", {})
                and "relocalize_wall" in choices
                and self.data.get("independent_candidate") == self.current
                and not (self.dest / "world-attempt").exists()
            ):
                choices = [
                    k
                    for k in choices
                    if k not in ("render_preview", "render_proof_10s")
                ]
            if (
                self.eligible()
                and not (
                    self.data.get("independent_candidate") == self.current
                    and "relocalize_wall" in choices
                    and not (self.dest / "world-attempt").exists()
                )
                and self.current in getattr(self, "proofs", {})
                and (len(self.proofs) == 1 or self.compared)
                and (self.extended != self.current or self.verified == self.current)
            ):
                choices += ["verify_full_render", "render_final"]
        if (
            self.current
            and self.extended == self.current
            and self.verified != self.current
        ):
            choices = [
                k for k in choices if k not in ("render_preview", "render_proof_10s")
            ]
        if getattr(self, "proofs", {}) and "compare_attempts" not in choices:
            choices.append("compare_attempts")
        if self.error:
            choices.append("inspect_failure")
        if (
            getattr(self, "spatial", False)
            and not self.current
            and self.region
            and self.box == (0, 0, self.w, self.h)
            and self.box in self.plane_runs
            and self.attempts
            and self.w * 9 == self.h * 16
            and self.w >= 960
        ):
            if not hasattr(self, "spatial_rows"):
                if (
                    len(self.data["calls"]) - int("pending" in self.data) + 1
                    < self.data["limit"]
                ):
                    return ["inspect_spatial_map"] + (
                        ["compare_attempts"] if getattr(self, "proofs", {}) else []
                    )
            elif self.spatial_rows and len(self.attempts) < 3:
                choices.append("try_spatial_anchor")
                if (
                    len(self.data["calls"]) + 1 < self.data["limit"]
                    and "decline" in choices
                ):
                    choices.remove("decline")
        if self.current in getattr(self, "proofs", {}):
            choices.append("inspect_registration")
        if self.region:
            choices.append("inspect_surfaces")
        if not self.current and not self.attempts:
            choices.remove("decline")
            choices.append("reject_unsuitable")
        return choices

    def overview(self):
        im = frames(self.src, [self.span[0] if self.current else 0])[0]
        for x, y, r, t in self.holes:
            im[y:t, x:r] = cv.addWeighted(
                im[y:t, x:r], 0.4, np.full_like(im[y:t, x:r], (40, 40, 220)), 0.6, 0
            )
        if self.region:
            cv.rectangle(im, self.box[:2], self.box[2:], (30, 230, 90), 3)
        return im

    def setup(self, name, a):
        box = rectangle(a, self.w, self.h, name == "exclude_region")
        if name == "exclude_region":
            if len(self.holes) >= 6:
                raise ToolError("Exclusion limit. Select a smaller physical camera.")
            holes = self.holes + [box]
            if self.region:
                self.box = safe_area(self.region, holes)
            self.holes = holes
            self.data["excluded"].append(
                dict(id="X" + str(len(holes)), kind=a["kind"], pixels=box)
            )
        else:
            self.box = safe_area(box, self.holes)
            self.region = box
            self.data["region"] = "R" + str(len(self.data["regions"]) + 1)
            self.data["regions"][self.data["region"]] = dict(
                pixels=box, layout=a["layout"], foreground=a["foreground"]
            )
        self.last_span = None
        self.current = None
        self.reviewed = False
        self.data.pop("candidate", None)
        if hasattr(self, "dest"):
            del self.dest
        if self.region:
            self.box = safe_area(self.region, self.holes)
            self.data["camera"] = self.box
        return dict(
            region=self.data.get("region"),
            camera_pixels=self.data.get("camera"),
            excluded=list(self.data["excluded"]),
        ), {"Camera in green · exclusions in red": self.overview()}

    def segment(self):
        from adfusion.surfaces import segment

        x, y, r, t = self.box
        a, b = self.span if self.current else (0, self.n)
        key = (self.box, a, b)
        if key not in self.masks:
            ids = sorted({a, (a + b) // 2, b - 1})
            ims = [im[y:t, x:r] for im in frames(self.src, ids)]
            maps = segment(ims)
            masks = []
            fractions = []
            pics = {}
            for i, im, pred in zip(ids, ims, maps, strict=True):
                wall = (
                    cv.resize(pred[1], (r - x, t - y), interpolation=cv.INTER_NEAREST)
                    == 0
                )
                masks.append(wall)
                fractions.append(round(float(wall.mean()), 4))
                layer = np.where(wall[:, :, None], [55, 214, 80], [40, 40, 200]).astype(
                    "uint8"
                )
                pics[f"Wall mask · frame {i}"] = cv.addWeighted(
                    im, 0.65, layer, 0.35, 0
                )
            hypotheses = surface_evidence.candidates(masks)
            details = {}
            if hypotheses:
                sample = max(hypotheses, key=lambda c: c["fraction"])["sample"]
                try:
                    details, context = surface_evidence.context(
                        ims[sample], masks[sample]
                    )
                    pics["Boundary lines and inverse depth"] = context
                    details["frame"] = ids[sample]
                except ValueError as exc:
                    details = {"unavailable": str(exc)[:150]}
            self.masks[key] = (
                dict(
                    frames=ids,
                    wall_fractions=fractions,
                    candidates=hypotheses,
                    geometry=details,
                    note="Semantic evidence only. Validate with propose_placement.",
                ),
                pics,
            )
        self.data["surface_evidence"] = self.masks[key][0]
        return self.masks[key]

    def propose(self, a, local=None):
        span = (round(a["start"] * self.n), round(a["end"] * self.n))
        if span[1] - span[0] < min(self.n, max(3, round(self.meta["fps"]))):
            raise ToolError(
                "Use an interval of at least one second or the entire short clip."
            )
        box = safe_area(self.region, self.holes)
        target = (
            box
            if a["position"] == "any"
            else safe_area(box, [], a["position"], a["size"])
        )
        x, y, r, t = box
        reference = {"first": 0, "middle": 3, "last": -1}[a.get("reference", "first")]
        if reference == 3 and span[1] - span[0] < 7:
            raise ToolError(
                "Use first or last on an interval shorter than seven frames."
            )
        config = dict(
            reference=reference,
            lift=a.get("lighting") == "lift",
            compact=a["size"] == "smaller",
            window=(
                (np.array(target) - [x, y, x, y]) / [r - x, t - y, r - x, t - y]
            ).tolist(),
        )
        if local is not None:
            config.update(independent=True, local_track=local)
            reference = "local"
        track_key = (span, box, reference)
        # Small coordinate rounding differences do not constitute a new recovery plan.
        if any(
            ref == reference
            and max(abs(i - j) for i, j in zip(tried_box, box)) <= 2
            and max(abs(i - j) for i, j in zip(tried_span, span)) <= 1
            for tried_span, tried_box, ref in self.failed_tracks
        ):
            raise ToolError(
                "Registration already failed here. Changing poster size or position cannot help. Change reference, physical camera or interval."
            )
        key = (track_key, target, config["compact"], config["lift"])
        if key in self.attempts:
            raise ToolError(
                "This camera and time window was already tried. Change the framing or interval."
            )
        if len(self.attempts) >= 3:
            raise ToolError(
                "Three draft attempts exhausted. Decline if no safe preview remains."
            )
        self.attempts.add(key)
        self.last_span = span
        cid = f"C{len(self.attempts)}"
        self.dest = self.root / cid
        self.span, self.box = span, box
        self.current = None
        self.reviewed = False
        self.data.pop("candidate", None)
        self.data["camera"] = box
        attempt = dict(
            id=cid,
            region=self.data["region"],
            camera=box,
            placement=target,
            frames=span,
            plan=a,
        )
        self.data["attempts"].append(attempt)
        self.checkpoint("Validating " + cid)
        try:
            self.receipt, self.stats = engine.draft(
                self.root, self.dest, box, span, self.meta, self.checkpoint, config
            )
        except (ValueError, sp.SubprocessError) as exc:
            attempt["failure"] = (
                str(exc)[:440]
                if isinstance(exc, ValueError)
                else "Local video preparation failed."
            )
            if getattr(exc, "registration", False):
                self.failed_tracks.add(track_key)
                self.pending_plane = box not in self.plane_runs
                attempt["stage"] = "registration"
                attempt["failure"] += (
                    " Inspect anchors. Independent plane validation is required before declining if available."
                )
            raise ToolError(attempt["failure"]) from exc
        self.pending_plane = False
        self.checkpoint("Measuring temporal stability")
        self.stats["temporal"] = physical_review.measure(self.dest)
        self.stats["readability"] = world.readability(self.dest)[0]
        self.stats["anchor"] = world.seed(self.dest, span[0])
        if local is not None:
            self.data["independent_candidate"] = cid
        self.error = None
        self.current = cid
        self.phase("candidate validated")
        self.data["candidate"] = cid
        self.data.setdefault("recoveries", []).append(
            dict(candidate=cid, source="validated placement", reference=reference)
        )
        attempt["measurements"] = self.stats
        return dict(
            candidate=cid,
            **self.stats,
            next="Inspect planes first. A default normal is not a measured angle."
            if self.stats["geometry"] == "Low"
            else "Review the grid and request render_proof_10s.",
        ), self.diagnostics()

    def diagnostics(self):
        pics = {}
        if hasattr(self, "dest"):
            for file, label in (
                ("surface.png", "Wall proposals"),
                ("depth.jpg", "Relative depth"),
                ("grid.jpg", "Perspective grid"),
                ("quad.jpg", "Projected corners"),
            ):
                if (self.dest / file).is_file():
                    pics[label] = cv.imread(str(self.dest / file))
            if self.current:
                for file, label, i in (
                    (engine.MOVIES[1], "Tracking anchors", self.stats["motion_frame"]),
                    (
                        engine.MOVIES[2],
                        "Peak foreground mask",
                        self.stats["peak_frame"],
                    ),
                ):
                    pics[label] = frames(self.dest / file, [i])[0]
        return pics

    def invoke(self, name, a):
        if name == "inspect_video":
            return self.meta, {}
        if name in ("get_frame", "get_keyframes"):
            ids = sorted(
                set(
                    round(t * (self.n - 1))
                    for t in (
                        [a["time"]]
                        if name == "get_frame"
                        else np.linspace(a["start"], a["end"], 5)
                    )
                )
            )
            return dict(frames=ids), dict(
                zip(
                    [f"Source frame {i}" for i in ids],
                    frames(self.src, ids),
                    strict=True,
                )
            )
        if name == "detect_scene_boundaries":
            cap = cv.VideoCapture(str(self.src))
            prev = None
            scores = []
            try:
                for i in range(self.n):
                    ok, im = cap.read()
                    if not ok:
                        raise ToolError("Incomplete decode.")
                    im = cv.resize(im, (64, 36), interpolation=cv.INTER_AREA)
                    if i:
                        scores.append(float(cv.absdiff(im, prev).mean()))
                    prev = im
            finally:
                cap.release()
            cuts = sorted(
                int(i) + 1
                for i in np.argsort(scores)[-5:]
                if scores[i] > max(25, 5 * np.median(scores))
            )
            return dict(
                possible_cuts=[round(i / self.n, 5) for i in cuts], frames=cuts
            ), {
                f"Possible transition {k}": v
                for k, v in zip(cuts, frames(self.src, cuts))
            }
        if name in ("isolate_region", "exclude_region"):
            return self.setup(name, a)
        if name == "inspect_spatial_map":
            from .spatial_recovery import recover

            self.spatial_rows = {}
            info, views = recover(self.root, self.checkpoint)
            self.spatial_rows = {
                c["id"]: c
                for c in info["anchors"]
                if c["end"] - c["start"] >= round(self.meta["fps"])
            }
            self.data["spatial"] = info
            return info, views
        if name == "try_spatial_anchor":
            from .spatial_recovery import seed

            c = self.spatial_rows.pop(a["anchor"], None)
            if not c:
                raise ToolError("Use a remaining verified map ID.")
            track = seed(self.root / "spatial", c)
            return self.propose(
                dict(
                    start=c["start"] / self.n,
                    end=c["end"] / self.n,
                    position="any",
                    size="smaller",
                    strategy="local",
                ),
                track,
            )
        if name == "initialize_wall_plane":
            from .local_planes import search

            self.checkpoint("Separating physical wall planes")
            best, logs, views = search(self.root, self.box, self.meta, self.checkpoint)
            self.plane_runs.add(self.box)
            self.pending_plane = False
            self.data["plane_trials"] = logs
            self.checkpoint("Independent checks complete")
            save(self.root / "plane-trials.json", logs)
            if best is None:
                self.error = "Independent wall tracking found no safe seed."
                return dict(
                    status=self.error, trials=len(logs), evidence=logs[:10]
                ), views
            _, (start, end), track, row = best
            result, pics = self.propose(
                dict(
                    start=start / self.n,
                    end=end / self.n,
                    position="any",
                    size="smaller",
                    strategy="local",
                ),
                track,
            )
            result["independent"] = row
            result["next"] = (
                "Inspect the seed, use relocalize_wall outside the verified interval and verify any recovered views."
            )
            return result, pics
        if name == "inspect_motion":
            return world.motion(self.src, self.box, self.n), {"Camera": self.overview()}
        if name == "select_reference":
            return self.propose(a)
        if name == "inspect_readability":
            return world.readability(self.dest)
        if name == "inspect_persistent_anchor":
            return self.stats["anchor"], {
                "Anchor plane": cv.imread(str(self.dest / "anchor-wall.png"))
            }
        if name == "relocalize_wall":
            (self.dest / "world-attempt").touch()
            s = world.extend(
                self.root, self.dest, self.box, self.span, self.meta, self.checkpoint
            )
            self.stats["anchor"] = s
            if not s["recovered"]:
                raise ToolError("No verified return. Keep seed only.")
            self.extended = self.current
            self.reviewed = False
            return s, {}
        if name == "verify_recovery":
            ids = [v["frame"] for v in self.stats["anchor"]["recovered"][:5]]
            return self.stats["anchor"], {
                f"Return {i}": im
                for i, im in zip(ids, frames(self.dest / "world" / engine.RESULT, ids))
            }
        if name == "inspect_anchors":
            from .agent_anchors import inspect

            return inspect(self.src, self.box, self.last_span or (0, self.n))
        if name in ("detect_walls", "inspect_segmentation", "inspect_surfaces"):
            return self.segment()
        if name == "inspect_depth":
            from adfusion.geometry import infer

            x, y, r, t = self.box
            depth, _ = infer(
                frames(self.src, [self.span[0] if self.current else 0])[0][y:t, x:r]
            )
            color = cv.applyColorMap(
                cv.normalize(depth.mean(0), None, 0, 255, cv.NORM_MINMAX, cv.CV_8U),
                cv.COLORMAP_VIRIDIS,
            )
            return dict(units="relative inverse depth only"), {"Regional depth": color}
        if name in ("propose_placement", "refine_placement"):
            return self.propose(a)
        if name in ("solve_geometry", "track_surface", "inspect_occlusion"):
            if not self.current:
                return self.propose(
                    dict(start=0, end=1, position="any", size="natural")
                )
            out = {
                "solve_geometry": ("geometry", "projection", "adjusted", "first_quad"),
                "track_surface": ("tracking", "rms_px", "corners_p95_px"),
                "inspect_occlusion": ("mean_occlusion", "peak_occlusion", "peak_frame"),
            }[name]
            return {k: self.stats[k] for k in out}, self.diagnostics()
        if name == "inspect_failure":
            return dict(
                error=self.error,
                attempts=len(self.attempts),
                remedy="Inspect anchors, expand within the true camera or change reference for registration. Change wall position or size for placement.",
            ), self.diagnostics() or {"Layout": self.overview()}
        if name == "inspect_planes":
            info, views = quality.references(self)
            if self.stats.get("geometry") == "Low" and not info.get("adjusted"):
                result = surface_evidence.investigate_front(self)
                info["frontal_investigation"] = result
                self.stats["front_support"] = result
                self.data.setdefault("recoveries", []).append(
                    dict(
                        candidate=self.current,
                        defect="geometry",
                        source="independent boundary and depth samples",
                        result=result,
                    )
                )
            return info, views
        if name == "inspect_temporal":
            t = self.stats["temporal"]
            focus = {
                "appearance": t["peak_change_frame"],
                "motion": t["peak_accel_frame"],
                "occlusion": self.stats["peak_frame"],
            }[a["focus"]]
            return dict(
                metrics=t, focus_frame=focus, units="local frames, px, luma 0–255"
            ), physical_review.sheet(self.dest, focus)
        if name in (
            "refine_wall_geometry",
            "adjust_ad_placement",
            "tune_appearance",
            "switch_candidate",
        ):
            old = self.proofs[self.current][1]["plan"]
            if name in ("refine_wall_geometry", "switch_candidate") and all(
                a[k] == old.get(k, "first")
                for k in ("position", "reference", "start", "end", "size")
            ):
                raise ToolError(
                    "Change wall, reference or interval to re-solve geometry."
                )
            return self.propose({k: v for k, v in a.items() if k != "defect"})
        if name in ("render_preview", "render_proof_10s"):
            path = self.root / (self.current + ".mp4")
            m = proof.movie(self, path)
            self.data.setdefault("recoveries", []).append(
                dict(
                    candidate=self.current,
                    defect="drift",
                    source="independent masked direct baselines",
                    result=m.get("baselines"),
                )
            )
            self.phase("proof rendered")
            self.phase("local inspection completed", dimensions=m.get("dimensions", {}))
            pics = proof.sheets(self, path, m)
            snapshot = {
                k: getattr(self, k)
                for k in (
                    "current",
                    "dest",
                    "span",
                    "box",
                    "stats",
                    "extended",
                    "verified",
                    "plane_review",
                    "receipt",
                    "region",
                    "holes",
                )
            }
            row = dict(
                candidate=self.current,
                metrics=m,
                readability=self.stats.get("readability"),
                tracking=self.stats.get("tracking"),
                confidence=self.receipt.get("confidence"),
                plan=self.data["attempts"][-1]["plan"],
                api_calls=len(self.data["calls"]),
                usd=self.data.get("usd"),
            )
            self.proofs[self.current] = (snapshot, row, pics)
            self.data["proofs"].append(row)
            self.compared = False
            self.reviewed = False
            return dict(
                **quality.brief(m),
                candidate=self.current,
                readability=self.stats.get("readability"),
                prior={
                    k: r["metrics"]["passed"] for k, (_, r, _) in self.proofs.items()
                },
            ), pics
        if name == "compare_attempts":
            key = a["candidate"]
            if key not in self.proofs:
                raise ToolError("Select a candidate with an existing proof.")
            snap, row, pics = self.proofs[key]
            if self.holes != snap["holes"] or self.region != snap["region"]:
                raise ToolError("Cannot restore across changed camera constraints.")
            if not row.get("images"):
                raise ToolError("Missing proof evidence.")
            self.__dict__.update(snap)
            self.data.update(candidate=key, camera=self.box)
            self.reviewed = False
            self.compared = True
            self.pending_plane = False
            views = {}
            for k, (_, record, images) in self.proofs.items():
                for label, img in list(images.items())[:1] + [
                    (l, v) for l, v in images.items() if "Consecutive" in l
                ]:
                    views[k + " " + label] = img
            return dict(
                selected=key,
                comparison={
                    k: dict(
                        **{
                            key: r["metrics"].get(key)
                            for key in (
                                "dimensions",
                                "wall_error_p95_px",
                                "drift_p95_px",
                                "peak_brightness",
                                "event_count",
                                "passed",
                            )
                        },
                        poster=(r["readability"] or {}).get("poster"),
                    )
                    for k, (_, r, _) in self.proofs.items()
                },
            ), views
        if name == "inspect_registration":
            m = next(
                (
                    r["metrics"]
                    for r in reversed(self.data.get("full_checks", []))
                    if r["candidate"] == self.current
                ),
                self.proofs[self.current][1]["metrics"],
            )
            return dict(
                source=m["baselines"],
                adjacent=m["wall_pairs"],
                direct=m["drift_samples"],
                drift=m["drift_p95_px"],
                geometry=m["geometry_path"],
            ), {"Physical camera": self.overview()}
        if name == "inspect_flicker":
            m = next(
                (
                    c["metrics"]
                    for c in reversed(self.data.get("full_checks", []))
                    if c["candidate"] == self.current
                ),
                self.proofs[self.current][1]["metrics"],
            )
            views = {
                e["kind"] + " " + str(e["frame"]): cv.imread(
                    str(self.root / e["sheet"])
                )
                for e in m.get("anomalies", [])[:3]
            }
            return quality.brief(m), views or {
                k: v
                for k, v in self.proofs[self.current][2].items()
                if "Consecutive" in k
            }
        if name in (
            "inspect_proof",
            "check_wall_alignment",
            "inspect_temporal_defects",
        ):
            _, row, pics = self.proofs[self.current]
            if name == "check_wall_alignment":
                info, views = quality.references(self)
                if self.stats.get("geometry") == "Low":
                    # Use a separate time and the connected semantic component at the print.
                    from adfusion.surfaces import segment

                    with np.load(self.dest / "motion.npz") as z:
                        q = z["quads"]
                        k = len(q) // 4
                        center = np.int32(q[k].mean(0))
                    frame = frames(self.dest / SOURCE, [k])[0]
                    wall = (
                        cv.resize(
                            segment([frame])[0, 1],
                            frame.shape[1::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        == 0
                    )
                    _, labels = cv.connectedComponents(wall.astype("uint8"))
                    x, y = center
                    if (
                        0 <= y < len(labels)
                        and 0 <= x < labels.shape[1]
                        and labels[y, x]
                    ):
                        observation, overlay = surface_evidence.context(
                            frame, labels == labels[y, x]
                        )
                        observation["source_frame"] = self.span[0] + k
                        info["alternate_depth"] = observation
                        views.pop("quad", None)
                        views["Alternate reference depth and nearby lines"] = overlay
                        self.data.setdefault("recoveries", []).append(
                            dict(
                                candidate=self.current,
                                defect="geometry",
                                source="alternate depth reference",
                                result=observation,
                            )
                        )
                return dict(solution=info, proof=quality.brief(row["metrics"])), views
            return quality.brief(row["metrics"]), {
                k: v
                for k, v in pics.items()
                if name == "inspect_proof" or "Consecutive" in k or "Foreground" in k
            }
        if name in ("render_final", "verify_full_render"):
            if (
                not self.current
                or not self.reviewed
                or not self.eligible()
                or self.current != a["candidate"]
                or self.current not in getattr(self, "proofs", {})
            ):
                raise ToolError("Review the current candidate before release.")
            self.phase("proof approved", reason=a.get("reason"))
            folder, start, end, _, _ = proof.timeline(self)
            engine.finish(self.root, folder, self.box, (start, end), self.meta)
            self.phase("full video rendered")
            metrics = proof.scan(self, self.root / engine.RESULT, 0, self.n)
            self.data.setdefault("full_checks", []).append(
                dict(candidate=self.current, metrics=metrics)
            )
            if not metrics["passed"]:
                self.reviewed = False

                self.phase("recovery required", stage="full")
                self.error = "Full quality check blocked release. Inspect failed frames or select another interval."
                return dict(blocked=self.error, quality=quality.brief(metrics)), {
                    e["kind"] + str(e["frame"]): cv.imread(str(self.root / e["sheet"]))
                    for e in metrics.get("anomalies", [])[:3]
                }
            self.phase("full video validated")
            proof.comparison(self)
            self.phase("released")
            self.data.update(state="done", published=self.current)
            return dict(candidate=self.current, verified=metrics), {}
        if name == "reject_unsuitable":
            i = round(a["frame"] * (self.n - 1))
            observed = {
                i
                for step in self.data["steps"]
                if step["tool"]
                in (
                    "get_keyframes",
                    "get_frame",
                    "detect_walls",
                    "inspect_segmentation",
                    "inspect_surfaces",
                )
                for i in step.get("result", {}).get("frames", [])
            }
            if i not in observed:
                raise ToolError("Cite a supplied frame or request get_frame first.")
            evidence = dict(
                source_frame=i,
                observation=a["evidence"],
                basis="Director visual assessment, not a measured plane",
            )
            self.data.update(
                state="rejected",
                reason=a["evidence"],
                category="unsuitable surface",
                rejection=evidence,
            )
            return evidence, {"Director rejection frame": frames(self.src, [i])[0]}
        if name == "decline":
            self.data["rejection"] = dict(
                reason=a["reason"],
                candidate=self.current,
                failures=[
                    r.get("failure") for r in self.data["attempts"] if r.get("failure")
                ],
                review_steps=len(self.data["steps"]),
            )
            category = {
                "no physical wall": "no suitable physical surface",
                "slides or graphics": "no suitable physical surface",
                "unstable tracking": "tracking failure",
                "uncertain perspective": "insufficient geometric evidence",
            }.get(a["reason"], "insufficient evidence")
            if self.current in self.proofs:
                m = next(
                    (
                        c["metrics"]
                        for c in reversed(self.data.get("full_checks", []))
                        if c["candidate"] == self.current
                    ),
                    self.proofs[self.current][1]["metrics"],
                )
                if "FAIL" in m.get("dimensions", {}).values():
                    category = "confirmed local defect"
                elif m.get("missing"):
                    category = "insufficient evidence: " + ", ".join(m["missing"])
            self.data.update(
                state="rejected",
                reason=a["reason"],
                category=category,
                attempts_exhausted=len(self.attempts) >= 3,
            )
            return dict(reason=a["reason"]), {}
        raise ToolError("Unavailable action.")

    def step(self, name, args):
        check(name, args)
        if name not in self.options():
            raise ToolError("Inspect and select a physical region or preview first.")
        if name == "isolate_region" and self.region == rectangle(args, self.w, self.h):
            raise ToolError(
                "Camera already active. Use a new region or propose a placement."
            )
        sig = json.dumps(
            [
                name,
                args,
                self.data.get("region"),
                self.holes,
                self.current,
                self.extended,
                len(self.proofs) if name == "compare_attempts" else None,
                self.last_span
                if name in ("inspect_anchors", "inspect_failure")
                else None,
            ],
            sort_keys=True,
        )
        if sig in self.seen:
            raise ToolError("Repeated action blocked. Try another region or tool.")
        self.seen.add(sig)
        self.checkpoint(name)
        result, pics = self.invoke(name, args)
        refs = self.pictures(pics)
        if name == "verify_recovery" and refs:
            self.verified = self.current
        if name == "inspect_planes":
            if len(refs) < 5:
                raise ToolError("Missing geometry evidence.")
            self.plane_review = self.current
        if name in ("render_preview", "render_proof_10s"):
            if not refs:
                self.reviewed = False
                raise ToolError("Missing proof evidence.")
            self.data["proofs"][-1]["images"] = refs
            self.reviewed = False
        return dict(tool=name, args=args, result=result, images=refs)

    def loop(self):
        self.checkpoint()
        seed = self.step("get_keyframes", dict(start=0, end=1))
        seed["scene_scan"] = self.invoke("detect_scene_boundaries", {})[0]
        seed["origin"] = "automatic observation"
        self.data["steps"].append(seed)
        stalls = 0
        for turn in range(self.data["limit"]):
            if self.data["state"] != "running":
                break
            if stalls >= 3:
                raise Unavailable(
                    "Three unsuccessful actions in a row. Inspect the trace."
                )
            self.checkpoint(self.data["model"] + " · choosing action " + str(turn + 1))
            last = self.data["steps"][-1]
            state = dict(
                metadata=self.meta,
                independent_recovery_required=self.pending_plane,
                remaining=self.data["limit"] - turn,
                region=self.data.get("region"),
                camera_pixels=self.data.get("camera"),
                excluded=self.data["excluded"],
                candidate=self.current,
                reviewed=self.reviewed,
                attempts=len(self.attempts),
                history=[r["tool"] for r in self.data["steps"]],
                tried=[
                    {
                        "region": r["region"],
                        "camera": r["camera"],
                        "plan": r["plan"],
                        "stage": r.get("stage"),
                        "frames": r["frames"],
                        "failure": r.get("failure", "")[:130],
                    }
                    for r in self.data["attempts"]
                ],
                last=last,
                latest_failure=self.error,
            )
            if getattr(self, "spatial_rows", None):
                state["untried_spatial_intervals"] = {
                    k: [v["start"], v["end"]] for k, v in self.spatial_rows.items()
                }
            if self.current:
                state["validated"] = {
                    k: v
                    for k, v in self.stats.items()
                    if k not in ("wall_selection", "temporal")
                }
                state["extended"] = self.current == self.extended
                state["recovery_seen"] = self.current == self.verified
                state["planes_inspected"] = self.plane_review == self.current
            name = "invalid_action"
            args = {}
            try:
                allowed = self.options()
                remaining = state["remaining"]
                if self.proofs:
                    state["proof_candidates"] = {
                        key: dict(
                            passed=row["metrics"]["passed"],
                            poster=(row.get("readability") or {}).get("poster"),
                            wall_px=row["metrics"].get("wall_error_p95_px"),
                            flicker=row["metrics"].get("clear_rgb_mae_p95"),
                        )
                        for key, (_, row, _) in self.proofs.items()
                    }
                # Keep the final action for approval and reserve a comparison on retries.
                if self.current in self.proofs and not self.eligible():
                    state["required_recovery"] = (
                        "Check missing measurements. Try a different validated reference, interval or candidate when possible. Do not guess."
                    )
                    state["missing"] = self.proofs[self.current][1]["metrics"].get(
                        "missing", []
                    )
                if (
                    self.current
                    and self.current not in self.proofs
                    and remaining >= 3
                    and "inspect_planes" in allowed
                    and self.stats.get("geometry") == "Low"
                    and self.plane_review != self.current
                ):
                    allowed = ["inspect_planes"]
                if self.region and not self.attempts and not self.current:
                    key = (self.box, 0, self.n)
                    if key not in self.masks and remaining >= 3:
                        allowed = [
                            "inspect_surfaces",
                            "detect_walls",
                            "inspect_segmentation",
                            "exclude_region",
                            "isolate_region",
                            "reject_unsuitable",
                        ]
                    elif key in self.masks:
                        if last["tool"] not in (
                            "inspect_surfaces",
                            "detect_walls",
                            "inspect_segmentation",
                        ):
                            state["surface_probe"] = self.masks[key][0]
                        allowed = [
                            v
                            for v in allowed
                            if v
                            not in (
                                "inspect_surfaces",
                                "detect_walls",
                                "inspect_segmentation",
                            )
                        ]
                if remaining < 4 and self.proofs:
                    allowed = [
                        k
                        for k in allowed
                        if k
                        not in (
                            "tune_appearance",
                            "switch_candidate",
                            "adjust_ad_placement",
                            "refine_wall_geometry",
                            "propose_placement",
                            "refine_placement",
                            "select_reference",
                            "try_spatial_anchor",
                        )
                    ]
                if remaining <= 2 or (
                    remaining == 3 and len(self.proofs) > 0 and not self.eligible()
                ):
                    critical = {
                        "render_proof_10s",
                        "inspect_planes",
                        "verify_recovery",
                        "compare_attempts",
                        "verify_full_render",
                        "decline",
                    }
                    allowed = [k for k in allowed if k in critical] or ["decline"]
                elif remaining <= 5 and self.reviewed:
                    allowed = [
                        k
                        for k in allowed
                        if k
                        not in (
                            "get_frame",
                            "get_keyframes",
                            "detect_scene_boundaries",
                            "inspect_video",
                        )
                    ]
                if (
                    remaining == 2
                    and self.eligible()
                    and "verify_full_render" in allowed
                ):
                    allowed = ["verify_full_render", "decline"]
                if remaining == 1:
                    allowed = [
                        k for k in allowed if k in ("verify_full_render", "decline")
                    ] or ["decline"]
                if (
                    self.current not in self.proofs
                    and self.current
                    and remaining >= 2
                    and "decline" in allowed
                    and "render_proof_10s" in allowed
                ):
                    allowed.remove("decline")
                if not self.current and not self.attempts and remaining <= 2:
                    allowed = ["reject_unsuitable"]
                    if remaining == 1:
                        raise Unavailable(
                            "Insufficient actions for validated placement. No physical rejection inferred."
                        )
                if "render_preview" in allowed:
                    allowed.remove("render_preview")
                if "render_final" in allowed:
                    allowed.remove("render_final")
                photos = self.images
                if "verify_full_render" in allowed and (
                    last.get("error")
                    or last["tool"]
                    not in (
                        "render_proof_10s",
                        "compare_attempts",
                        "inspect_proof",
                    )
                ):
                    _, row, pics = self.proofs[self.current]
                    photos = list(pics.values())
                    state["approval_evidence"] = quality.brief(row["metrics"])
                    state["last"] = {k: v for k, v in last.items() if k != "images"}
                    state["photo_labels"] = list(pics)

                if not photos:
                    photos = [self.overview()]
                    state["extra_image"] = (
                        "Original layout with the current region marked when selected"
                    )
                name, raw = self.api.decide(state, photos, allowed, self.checkpoint)
                check(name, raw)
                args = raw
                if name not in allowed:
                    raise ToolError("Action unavailable within remaining budget.")
                self.reviewed = False
                if self.current in self.proofs:
                    if "verify_full_render" in allowed or last["tool"] in (
                        "render_proof_10s",
                        "inspect_proof",
                        "inspect_flicker",
                        "compare_attempts",
                    ):
                        self.phase(
                            "visual evidence delivered",
                            via="provider" if self.data["calls"] else "local replay",
                        )
                        self.phase(
                            "director reviewed"
                            if name
                            in (
                                "verify_full_render",
                                "decline",
                                "refine_wall_geometry",
                                "adjust_ad_placement",
                                "tune_appearance",
                                "switch_candidate",
                                "compare_attempts",
                            )
                            else "investigating",
                            action=name,
                        )
                        self.reviewed = (
                            name == "verify_full_render"
                            and self.eligible()
                            and args["candidate"] == self.current
                        )
                    if name not in ("verify_full_render", "decline"):
                        self.phase("recovery required", action=name)
                    self.data.setdefault("reviews", []).append(
                        dict(
                            candidate=self.current,
                            action=name,
                            decision=args,
                            call=len(self.data["calls"]),
                            usd=self.data.get("usd"),
                            evidence=last.get("images", [])
                            if photos is self.images
                            else self.proofs[self.current][1]["images"],
                        )
                    )
                if name == "decline" and remaining >= 4 and self.current:
                    m = self.proofs.get(self.current, (None, {"metrics": {}}, None))[1][
                        "metrics"
                    ]
                    options = []
                    if "drift" in m.get("missing", []) and m.get("baselines"):
                        options.append("inspect_registration")
                    if (
                        "geometry" in m.get("missing", [])
                        and self.stats.get("geometry") == "Low"
                    ):
                        options.append("check_wall_alignment")
                    if m.get("event_count"):
                        options.append("inspect_flicker")
                    options += (
                        ["check_wall_alignment"]
                        if m
                        else ["inspect_planes", "inspect_anchors"]
                    )
                    for tool in options:
                        key = (self.current, str(m.get("missing", [])), tool)
                        if key in self.recovery_keys:
                            continue
                        if tool not in allowed:
                            continue
                        if any(
                            step["tool"] == tool
                            and step.get("candidate") == self.current
                            for step in self.data["steps"]
                        ):
                            continue
                        self.recovery_keys.add(key)
                        self.data.setdefault("recoveries", []).append(
                            dict(candidate=self.current, defect=key[1], source=tool)
                        )
                        self.phase(
                            "recovery required", reason=args["reason"], action=tool
                        )
                        name, args = tool, {}
                        break
                self.data["pending"] = dict(tool=name, args=args)
                t = time.monotonic()
                record = self.step(name, args)
                record["candidate"] = self.current
                record["seconds"] = round(time.monotonic() - t, 3)
                stalls = 0
            except (ValueError, sp.SubprocessError, cv.error) as exc:
                stalls += 1
                self.error = (
                    str(exc)[:460]
                    if isinstance(exc, ValueError)
                    else "Video tool failed. Try another camera or interval."
                )
                record = dict(
                    tool=name,
                    args=args,
                    error=self.error,
                    images=self.pictures(self.diagnostics() if self.region else {}),
                )
            self.data.pop("pending", None)
            self.data["steps"].append(record)
            self.checkpoint()
        if self.data["state"] == "running":
            raise Unavailable(
                "Action budget exhausted without approval. No video released."
            )


def run(root):
    config = read(root / "agent-config.json")
    if config.get("authorized") is not True:
        raise PermissionError("Cloud consent required.")
    director = Director(
        root,
        config["limit"],
        config.get("paid", False),
        config.get("cap", 0),
    )
    try:
        director.spatial = config.get("spatial") is True
        director.loop()
    except Unavailable as exc:
        director.data.update(
            state="failed", reason=str(exc), category="API or action limit"
        )
    except Exception as exc:
        director.data.update(
            state="failed",
            reason="Director stopped safely during "
            + director.data["current"]
            + " ("
            + type(exc).__name__
            + ").",
        )
    director.checkpoint("Finished")
    result = dict(director.receipt) if director.data["state"] == "done" else {}
    result.update(
        state=director.data["state"],
        reason=director.data.get("reason"),
        seconds=director.data["seconds"],
    )
    save(root / "agent-result.json", result)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    if folder.parent != (HERE / ".runs").resolve() or len(folder.name) != 32:
        raise ValueError("Invalid job")
    run(folder)
