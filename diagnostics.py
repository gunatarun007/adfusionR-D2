"""Diagnostics for rejected clips. Never feed these masks into the renderer."""

import json
import subprocess as sp
import sys
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

from benchmark import FF, probe


def rejected(path):
    source = path / "motion_original.mp4"
    v = cv.VideoCapture(str(source))
    rate = str(Fraction(v.get(5)).limit_denominator(100000))
    writers = []
    for name, size in [
        ("tracking_preview", "480x270"),
        ("segmentation_preview", "480x270"),
        ("comparison", "960x270"),
    ]:
        writers.append(
            sp.Popen(
                [
                    FF,
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    size,
                    "-r",
                    rate,
                    "-i",
                    "-",
                    "-i",
                    str(source),
                    "-map",
                    "0:v",
                    "-map",
                    "1:a?",
                    "-c:a",
                    "copy",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "25",
                    "-pix_fmt",
                    "yuv420p",
                    str(path / f"motion_{name}.mp4"),
                ],
                stdin=sp.PIPE,
            )
        )
    prev = None
    try:
        while True:
            ok, b = v.read()
            if not ok:
                break
            b = cv.resize(b, (480, 270), interpolation=cv.INTER_AREA)
            gray = cv.cvtColor(b, cv.COLOR_BGR2GRAY)
            flow = b.copy()
            if prev is not None:
                p = cv.goodFeaturesToTrack(prev, 70, 0.012, 12)
                if p is not None:
                    end, status, _err = cv.calcOpticalFlowPyrLK(prev, gray, p, None)
                    for a, z in zip(
                        p[status[:, 0] == 1, 0], end[status[:, 0] == 1, 0], strict=True
                    ):
                        cv.arrowedLine(
                            flow, np.int32(a), np.int32(z), (10, 215, 255), 1
                        )
            prev = gray
            heat = b.copy()
            flat = (
                (cv.dilate(cv.Canny(gray, 18, 42), None, iterations=2) == 0)
                & (gray > 35)
                & (gray < 245)
            )
            flat[151:] = False
            heat[flat] = heat[flat] * 0.65 + np.array([53, 155, 230]) * 0.35
            for frame, label in [
                (flow, "REJECTED   |   diagnostic flow"),
                (heat, "REJECTED   |   smooth areas only"),
            ]:
                cv.rectangle(frame, (0, 242), (480, 270), (29, 24, 24), -1)
                cv.putText(
                    frame, label, (12, 261), 0, 0.48, (255, 255, 255), 1, cv.LINE_AA
                )
            for w, frame in zip(
                writers, (flow, heat, np.hstack([b, heat])), strict=True
            ):
                w.stdin.write(frame.tobytes())
    finally:
        v.release()
        for w in writers:
            w.stdin.close()
        codes = [w.wait() for w in writers]
        if any(codes):
            raise RuntimeError(path)


def check(path, original, full=True):
    data = json.loads((path / "metrics.json").read_text())
    if full and not data["rendered"] and not (path / "motion_comparison.mp4").exists():
        rejected(path)
    current = {f.name: probe(f) for f in path.glob("*.mp4")}
    expected = probe(original)
    data["decoded"] = True
    data["stream_checks"] = current
    data["audio_preserved"] = (
        all(item[2] == expected[2] for item in current.values())
        if expected[2]
        else None
    )
    data["frame_match"] = all(item[:2] == expected[:2] for item in current.values())
    (path / "metrics.json").write_text(json.dumps(data, indent=2))
    if data["audio_preserved"] is False or not data["frame_match"]:
        raise ValueError(str(path))


if __name__ == "__main__":
    cv.setNumThreads(2)
    root = Path(sys.argv[1])
    edition = sys.argv[2]
    for path in sorted((root / edition).iterdir()):
        if not (path / "finished").exists():
            continue
        if json.loads((path / "metrics.json").read_text()).get("decoded"):
            continue
        print(path.name, flush=True)
        check(path, root / "originals" / (path.name + ".mp4"), edition == "v03")
