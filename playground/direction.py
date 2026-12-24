"""Optional post-pass on a verified wall render. The release worker has no dependency on this module."""

import json
import shutil
import subprocess as sp
import sys
import time
import cv2 as cv
import numpy as np
from .media import FF, metadata, audio_hash
from .luna_api import Session, MODEL, Unavailable

SOURCE = "motion_original.mp4"
RESULT = "motion_adfusion_output.mp4"


def read(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}


def evidence(folder):
    g = read(folder / "geometry.json")
    surface = read(folder / "surface.json")
    metrics = read(folder / "metrics.json")
    result = dict(
        planes=surface.get("planes"),
        proposals=len(surface.get("candidates", [])),
        geometry=g.get("confidence"),
        projection=g.get("method"),
        adjusted=g.get("adjusted"),
        wall_selection=metrics.get("ranking"),
        tracking=metrics.get("method"),
        rms_px=metrics.get("inlier_rmse_median_px"),
        peak_occlusion=metrics.get("peak_occlusion"),
    )
    if (folder / "motion.npz").exists():
        with np.load(folder / "motion.npz") as z:
            q = z["quads"].astype(float)
            delta = q - z["raw_quads"].astype(float)
            result.update(
                mean_occlusion=float(z["coverage"].mean()),
                visible=float(((1 - z["coverage"]) * z["in_frame"]).mean()),
                corners_p95_px=float(
                    np.percentile(np.linalg.norm(np.diff(q, n=2, axis=0), axis=2), 95)
                ),
                correction_p95_px=float(
                    np.percentile(np.linalg.norm(np.diff(delta, axis=0), axis=2), 95)
                ),
                peak_frame=metrics["peak_frame"],
                motion_frame=int(
                    np.argmax(np.linalg.norm(np.diff(q, axis=0), axis=2).mean(1))
                )
                + 1,
            )
    return result


def frames(path, ids):
    cap = cv.VideoCapture(str(path))
    try:
        out = []
        for i in ids:
            cap.set(1, int(i))
            ok, f = cap.read()
            if not ok:
                raise Unavailable("Preview decoding failed.")
            out.append(f)
        return out
    finally:
        cap.release()


def card(folder):
    s = read(folder / "surface.json")
    g = read(folder / "geometry.json")
    candidates = s.get("candidates", [])
    prior = g.get("prior_quad", s.get("selected"))
    selected = None
    if prior is not None:
        if prior not in candidates:
            candidates = [prior, *candidates]
        selected = "W" + str(candidates.index(prior) + 1)
    img = (
        cv.imread(str(folder / "surface.png"))
        if (folder / "surface.png").exists()
        else None
    )
    if img is None:
        return {}, None, None
    ids = {}
    for n, q in enumerate(candidates, 1):
        key = f"W{n}"
        ids[key] = q
        x, y = np.int32(np.mean(q, axis=0))
        for thickness, color in [(5, (0, 0, 0)), (2, (255, 255, 255))]:
            cv.putText(
                img,
                key,
                (int(x) - 17, int(y) + 7),
                0,
                0.7,
                color,
                thickness,
                cv.LINE_AA,
            )
    cv.imwrite(str(folder / "ranked.jpg"), img)
    return ids, selected, img


def intervals(n, fps):
    mid = n // 2
    return {
        "FULL": [0, n],
        **(
            {"FIRST": [0, mid], "LAST": [mid, n]}
            if mid >= max(3, round(1.5 * fps))
            else {}
        ),
    }


def preview(folder, diag):
    meta = read(folder / "source.json")
    n = meta["frames"]
    ids = sorted({0, n // 2, n - 1, diag["peak_frame"], diag["motion_frame"]})
    src = frames(folder / SOURCE, ids)
    rendered = frames(folder / RESULT, ids)
    combined = []
    for i, (a, b) in enumerate(zip(src, rendered, strict=True)):
        im = np.hstack([a, b]) if a.shape[0] >= a.shape[1] else np.vstack([a, b])
        combined.append(im)
        cv.imwrite(
            str(folder / f"review-{i}.jpg"),
            cv.resize(im, None, fx=512 / max(im.shape[:2]), fy=512 / max(im.shape[:2])),
        )
    return ids, combined


def run_interval(folder, span, meta, progress):
    dest = folder / "interval"
    dest.mkdir()
    a, b = span
    sp.run(
        [
            FF,
            "-v",
            "error",
            "-i",
            folder / SOURCE,
            "-an",
            "-vf",
            f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-preset",
            "ultrafast",
            dest / SOURCE,
        ],
        check=True,
        timeout=90,
    )
    sub = metadata(dest / SOURCE)
    if sub["frames"] != b - a or any(
        meta[k] != sub[k] for k in ("width", "height", "rate")
    ):
        raise Unavailable("Interval timing mismatch.")
    (dest / "source.json").write_text(json.dumps(sub))
    if (folder / "art.png").exists():
        shutil.copyfile(folder / "art.png", dest / "art.png")
    progress("Validating a shorter interval with V0.3.5")
    with (dest / "worker.log").open("w") as log:
        child = sp.run(
            [sys.executable, "-m", "playground.worker", str(dest)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        log.write(child.stdout + child.stderr)
    events = [
        json.loads(line[6:])
        for line in child.stdout.splitlines()
        if line.startswith("EVENT ")
    ]
    if child.returncode or not events:
        raise Unavailable("Interval worker failed.")
    if events[-1].get("state") != "done":
        raise Unavailable(
            "Stable interval rejected. "
            + events[-1].get("reason", "Validation incomplete.")
        )
    return dest


def join(folder, span, meta):
    a, b = span
    other = f"trim=start_frame={b}" if not a else f"trim=end_frame={a}"
    order = "[ad][plain]" if not a else "[plain][ad]"
    graph = f"[0:v]{other},setpts=PTS-STARTPTS[plain];[1:v]setpts=PTS-STARTPTS[ad];{order}concat=n=2:v=1:a=0[v]"
    dst = folder / "directed.mp4"
    sp.run(
        [
            FF,
            "-v",
            "error",
            "-i",
            folder / SOURCE,
            "-i",
            folder / "interval" / RESULT,
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-c:a",
            "copy",
            "-r",
            meta["rate"],
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "4",
            "-crf",
            "9",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            dst,
        ],
        timeout=120,
        check=True,
    )
    check = metadata(dst)
    if any(
        meta[k] != check[k] for k in ("frames", "width", "height", "rate", "audio")
    ) or (meta["audio"] and audio_hash(dst) != audio_hash(folder / SOURCE)):
        raise Unavailable("Directed stream verification failed.")


def review(api, folder, diag, context, retry):
    ids, images = preview(folder, diag)
    landscape = images[0].shape[0] == 2 * read(folder / "source.json")["height"]
    actions = ["APPROVE", "REJECT"] + (["REFINE"] if retry else [])
    reasons = [
        "Convincing wall placement",
        "Unclear physical support",
        "Perspective looks inconsistent",
        "Possible drift",
        "Foreground overlap",
        "Artwork hard to read",
        "Insufficient evidence",
    ]
    result = api.ask(
        "Refinement review" if folder.name == "interval" else "Preview review",
        "Judge the actual V0.3.5 wall poster across ordered paired frames. Original is "
        + ("above" if landscape else "left")
        + ". Assess physical support, perspective, visibility, foreground, lighting and motion. Camera acceleration alone is not drift. APPROVE only a convincing placement. REFINE only if a shorter interval could help. Give one visual reason.",
        dict(frame_ids=ids, measurements=diag, plan=context),
        images,
        dict(decision=actions, reason=reasons),
    )
    if (result["decision"] == "APPROVE") != (result["reason"] == reasons[0]):
        raise Unavailable("Inconsistent preview verdict.")
    return result


def direct(folder, stable, report, progress):
    api = Session(report["calls"], report.get("paid", False), report.get("cap", 0))
    meta = read(folder / "source.json")
    n = meta["frames"]
    spans = intervals(n, meta["fps"])
    ids, selected, img = card(folder)
    report.update(selected=selected, candidates=ids, intervals=spans)
    samples = sorted({0, n // 4, n // 2, 3 * n // 4, n - 1})
    images = frames(folder / SOURCE, samples)
    if img is not None:
        images.append(img)
    fields = dict(
        wall=["physical wall", "no clear wall", "uncertain"],
        interval=list(spans),
        suggestion=[
            "retain",
            "prefer smaller proposal",
            "prefer clearer proposal",
            "shorten exposure",
            "avoid placement",
        ],
        reason=[
            "clear wall support",
            "foreground interference",
            "possible digital background",
            "limited visible area",
            "uncertain surface",
            "movement across the shot",
        ],
    )
    for k in ids:
        fields[k] = ["preferred", "acceptable", "avoid", "uncertain"]
    progress("Luna · Reading the scene and ranking wall proposals")
    plan = api.ask(
        "Scene and ranking",
        "Assess real physical wall space using ordered frames and the final labeled wall map when provided. Green suggests wall, red excluded, yellow possible proposals, blue engine selection. Grade each supplied W ID independently to rank it. Other proposals are unvalidated. Suggest a conservative interval and adjustment. Never invent geometry. If the engine failed, describe opportunity only.",
        dict(
            frames=samples,
            intervals=spans,
            selected=selected,
            diagnostics=report["stable"],
            engine_rejection=stable.get("reason", "")[:250],
        ),
        images,
        fields,
    )
    report["plan"] = plan
    if stable["state"] != "done":
        report.update(
            status="Stable rejected",
            reason=stable.get("reason", "No validated wall placement."),
        )
        return
    progress("Luna · Reviewing the stable preview")
    verdict = review(api, folder, report["stable"], plan, len(spans) > 1)
    if verdict["decision"] == "REFINE":
        interval = plan["interval"]
        if interval == "FULL":
            interval = "LAST" if report["stable"]["peak_frame"] < n // 2 else "FIRST"
        span = spans[interval]
        report["attempted"] = span
        sub = run_interval(folder, span, meta, progress)
        report["alternate"] = evidence(sub)
        progress("Luna · Reviewing the shorter interval")
        verdict = review(api, sub, report["alternate"], dict(interval=interval), False)
        if verdict["decision"] == "APPROVE":
            if plan["wall"] != "physical wall":
                raise Unavailable(
                    "The scene assessment did not confirm a physical wall."
                )
            join(folder, span, meta)
            report.update(
                status="Interval approved",
                output="directed",
                active=span,
                reason=verdict["reason"],
            )
            return
    if verdict["decision"] == "REJECT":
        report.update(
            status="Luna rejected", output="original", reason=verdict["reason"]
        )
    elif (
        plan["wall"] != "physical wall"
        or plan.get(selected) == "avoid"
        or plan["suggestion"] == "avoid placement"
    ):
        raise Unavailable(
            "Scene and preview decisions conflict. Stable output retained."
        )
    else:
        report.update(
            status="Approved unchanged", active=spans["FULL"], reason=verdict["reason"]
        )


def evaluate(folder, stable, enabled, progress, paid=False, cap=0):
    started = time.monotonic()
    report = dict(
        enabled=enabled,
        paid=paid,
        cap=cap,
        model=(MODEL.removesuffix(":free") if paid else MODEL) if enabled else None,
        status="Stable only",
        output="result" if stable["state"] == "done" else None,
        calls=[],
        engine_seconds=stable.get("seconds"),
    )
    try:
        report["stable"] = evidence(folder)
        report["engine_stage"] = stable.get("engine_stage")
        report["stable_reason"] = stable.get("reason")
        if enabled:
            direct(folder, stable, report, progress)
    except Unavailable as exc:
        report.update(status="Stable fallback", reason=str(exc))
    except Exception as exc:
        report.update(
            status="Stable fallback",
            reason="Optional review did not complete (" + type(exc).__name__ + ").",
        )
    report["seconds"] = time.monotonic() - started
    report["usd"] = (
        sum(x["usd"] for x in report["calls"])
        if all(x["usd"] is not None for x in report["calls"])
        else None
    )
    return report
