"""Region adapter around the unmodified release worker. No model arguments become filenames."""

import json, shutil, subprocess as sp, sys
import numpy as np
from .media import FF, metadata, audio_hash
from .direction import SOURCE, RESULT, read, frames, evidence
from .agent_tools import ToolError

MOVIES = (RESULT, "motion_tracking_preview.mp4", "motion_segmentation_preview.mp4")


def normalized(q, box, w, h):
    return ((np.asarray(q) + box[:2]) / [w, h]).round(6).tolist()


def crop_input(root, dest, box, span, meta):
    x, y, r, t = box
    a, b = span
    if box == (0, 0, meta["width"], meta["height"]) and span == (0, meta["frames"]):
        shutil.copyfile(root / SOURCE, dest / SOURCE)
    else:
        filt = f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,crop={r - x}:{t - y}:{x}:{y}"
        sp.run(
            [
                FF,
                "-v",
                "error",
                "-i",
                root / SOURCE,
                "-an",
                "-vf",
                filt,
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
    local = metadata(dest / SOURCE)
    if (local["frames"], local["width"], local["height"], local["rate"]) != (
        b - a,
        r - x,
        t - y,
        meta["rate"],
    ):
        raise ToolError("Local timing mismatch. Try a full shot.")
    (dest / "source.json").write_text(json.dumps(local))
    if (root / "art.png").exists():
        shutil.copyfile(root / "art.png", dest / "art.png")


def draft(root, dest, box, span, meta, notify, direction=None):
    dest.mkdir()
    if direction and direction.get("independent"):
        np.savez_compressed(dest / "local-track.npz", **direction.pop("local_track"))
    crop_input(root, dest, box, span, meta)
    extra = []
    if direction:
        (dest / "direction.json").write_text(json.dumps(direction))
        extra = ["directed"]
    result = None
    last = None
    with (
        (dest / "engine.log").open("w") as log,
        sp.Popen(
            [sys.executable, "-u", "-m", "playground.worker", str(dest), *extra],
            stdout=sp.PIPE,
            stderr=log,
            text=True,
        ) as p,
    ):
        for line in p.stdout:
            if line.startswith("EVENT "):
                event = json.loads(line[6:])
                if "state" in event:
                    result = event
                elif last != event["stage"]:
                    last = event["stage"]
                    notify(last)
            else:
                log.write(line)
        if p.wait() != 0 or not result:
            raise ToolError(
                "Release worker failed during "
                + str(last)
                + ". Check local models or try another region."
            )
    if result["state"] != "done":
        error = ToolError(
            str(last)
            + " · "
            + result["reason"][:360]
            + ". Try another camera window or time interval."
        )
        error.registration = last in (
            "Searching for stationary fixtures",
            "Validating background anchors",
            "Tracking the camera",
        )
        raise error
    record = read(dest / "metrics.json")
    if record["outside_changed_channels"] or record["opaque_changed_channels"]:
        raise ToolError("Protected pixels changed. Choose another region.")
    with np.load(dest / "motion.npz") as z:
        q = z["quads"]
        if len(q) != span[1] - span[0] or not np.isfinite(q).all():
            raise ToolError("Invalid trajectory.")
        # An internal camera cutout must not truncate the poster at an artificial edge.
        x, y, r, t = box
        if (
            (x and q[:, :, 0].min() < 0)
            or (y and q[:, :, 1].min() < 0)
            or (r < meta["width"] and q[:, :, 0].max() > r - x)
            or (t < meta["height"] and q[:, :, 1].max() > t - y)
        ):
            raise ToolError(
                "Poster crosses an internal camera boundary. Widen the camera or change interval."
            )
        if direction:
            window = np.array(direction["window"]) * [r - x, t - y, r - x, t - y]
            if (q[0] < window[:2]).any() or (q[0] > window[2:]).any():
                raise ToolError(
                    "Adjusted geometry exceeds requested wall window. Change position."
                )
        origin = normalized(q[0], box, meta["width"], meta["height"])
        np.save(dest / "full-corners.npy", q + np.array([x, y]))
    return result, dict(evidence(dest), first_quad=origin, local_frames=len(q))


def overlay(im, patch, box):
    x, y, r, t = box
    if im[y:t, x:r].shape != patch.shape:
        raise ToolError("Camera dimensions changed.")
    output = im.copy()
    output[y:t, x:r] = patch
    return output


def preview(root, dest, box, span, stats):
    start, end = span
    ids = sorted(
        list(
            dict.fromkeys([0, stats["peak_frame"], end - start - 1, (end - start) // 2])
        )[:3]
    )
    originals = frames(root / SOURCE, [start + i for i in ids])
    edits = frames(dest / RESULT, ids)
    return {
        f"Frame {start + i} · original then preview": (
            np.vstack if a.shape[1] > a.shape[0] else np.hstack
        )([a, overlay(a, b, box)])
        for i, a, b in zip(ids, originals, edits, strict=True)
    }


def finish(root, dest, box, span, meta):
    x, y, r, t = box
    a, b = span
    for file in MOVIES:
        target = root / file
        if box == (0, 0, meta["width"], meta["height"]) and span == (0, meta["frames"]):
            shutil.copyfile(dest / file, target)
        else:
            graph = f"[1:v]tpad=start={a}:start_mode=clone[roi];[0:v][roi]overlay=x={x}:y={y}:enable='between(n,{a},{b - 1})':eof_action=pass:repeatlast=0[v]"
            sp.run(
                [
                    FF,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    root / SOURCE,
                    "-i",
                    dest / file,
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
                    "9" if file == RESULT else "15",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    target,
                ],
                timeout=150,
                check=True,
            )
        check = metadata(target)
        if any(
            meta[k] != check[k] for k in ("frames", "width", "height", "rate", "audio")
        ) or (meta["audio"] and audio_hash(target) != audio_hash(root / SOURCE)):
            raise ToolError("Export timing or audio mismatch. Delivery blocked.")
    sp.run(
        [FF, "-v", "error", "-xerror", "-i", root / RESULT, "-f", "null", "-"],
        check=True,
        timeout=90,
    )
