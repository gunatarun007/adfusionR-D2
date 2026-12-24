"""Paired outputs, using identical crop centers for both editions."""

import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.render import encoder
from benchmark import FF, probe


def make(p):
    cv.setNumThreads(2)
    src = p / "before.mp4"
    old, new = [
        cv.VideoCapture(str(f)) for f in (src, p / "motion_adfusion_output.mp4")
    ]
    q = np.load(p / "motion.npz")["raw_quads"]
    paths = [p / "side_by_side.mp4", p / "magnified.mp4"]
    writers = [
        encoder(f, size, "25", src, crf=12)
        for f, size in zip(paths, [(1920, 596), (1280, 704)], strict=True)
    ]
    for i, quad in enumerate(q):
        frames = [v.read()[1] for v in [old, new]]
        center = tuple(quad.mean(0).tolist())
        for j, w in enumerate(writers):
            pair = (
                frames
                if j == 0
                else [
                    cv.resize(
                        cv.getRectSubPix(im, (160, 160), center),
                        (640, 640),
                        interpolation=cv.INTER_CUBIC,
                    )
                    for im in frames
                ]
            )
            width = pair[0].shape[1]
            bar = np.full((64 if j else 56, width * 2, 3), (27, 22, 18), np.uint8)
            for k, (color, name) in enumerate(
                [
                    ((160, 196, 255), "V0.3    /    Original render"),
                    ((175, 235, 155), "V0.3.1    /    Stabilized"),
                ]
            ):
                cv.putText(
                    bar, name, (width * k + 24, 37), 0, 0.78, color, 2, cv.LINE_AA
                )
            cv.putText(
                bar,
                f"{i:03}   /   249",
                (width * 2 - 169, 36),
                0,
                0.65,
                (227, 227, 227),
                1,
                cv.LINE_AA,
            )
            panel = np.vstack([bar, np.hstack(pair)])
            cv.line(panel, (width, 0), (width, len(panel)), (35, 32, 30), 2)
            w.stdin.write(panel.tobytes())
    for v in [old, new]:
        v.release()
    for w in writers:
        w.stdin.close()
        if w.wait():
            raise RuntimeError("encode failed")
    slow = p / "quarter_speed.mp4"
    sp.run(
        [
            FF,
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(paths[1]),
            "-filter_complex",
            "[0:v]setpts=4*PTS,fps=25:round=near,tpad=stop_mode=clone:stop_duration=0.16,trim=end_frame=1000[v];[0:a]atempo=0.5,atempo=0.5,apad,atrim=end=40[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "12",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(slow),
        ],
        check=True,
    )
    original = probe(src)
    for f in paths:
        assert probe(f) == original
    count, fps, audio = probe(slow)
    assert count == 1000 and fps == 25 and audio


if __name__ == "__main__":
    make(Path(sys.argv[1]))
