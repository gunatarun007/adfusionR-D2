"""One isolated engine run. Stdout carries frame events for the local UI."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from adfusion.motion import process

from .media import ALTO, MODEL, audio_hash, metadata


def event(**values):
    print("EVENT " + json.dumps(values), flush=True)


def run(folder, direction=None):
    started = time.perf_counter()

    def progress(stage, n=0, total=0):
        event(stage=stage, current=n, total=total)

    def stats():
        return {
            "seconds": time.perf_counter() - started,
            "memory": psutil.Process().memory_info().peak_wset / 1e6,
        }

    src = folder / "motion_original.mp4"
    art = folder / "art.png"
    meta = json.loads((folder / "source.json").read_text())
    try:
        process(
            src,
            art if art.exists() else ALTO,
            folder,
            "robust",
            MODEL,
            playground=True,
            progress=progress,
            source_rate=meta["rate"],
            **({"direction": direction} if direction else {}),
        )
    except ValueError as exc:
        event(state="rejected", reason=str(exc), **stats())
        return
    progress("Verifying audio and frame timing")
    output = folder / "motion_adfusion_output.mp4"
    test = metadata(output)
    if any(
        meta[k] != test[k] for k in ("rate", "width", "height", "frames", "audio")
    ) or (meta["audio"] and audio_hash(src) != audio_hash(output)):
        raise RuntimeError("Stream verification failed")
    data = json.loads((folder / "metrics.json").read_text())
    with np.load(folder / "motion.npz") as d:
        visibility = float(((1 - d["coverage"]) * d["in_frame"]).mean())
        occlusion = float(d["coverage"].mean())
        confidence = float(np.median(d["quality"][:, 1])) * visibility
    summary = stats()
    event(
        state="done",
        **summary,
        fps=meta["frames"] / summary["seconds"],
        confidence=confidence,
        error=data["inlier_rmse_median_px"],
        visibility=visibility,
        occlusion=occlusion,
        peak=data["peak_occlusion"],
        method=data["method"],
        calls=data["person_calls"],
        frames=meta["frames"],
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    run(
        folder,
        json.loads((folder / "direction.json").read_bytes())
        if sys.argv[2:] == ["directed"]
        else None,
    )
