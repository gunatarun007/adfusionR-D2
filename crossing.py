"""K03 magnified comparisons. Replay audit after rendering first."""

import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.render import encoder
from benchmark import FF, probe


def panel(images, names, i):
    bar = np.full((60, 1200, 3), (27, 23, 20), np.uint8)
    for j, name in enumerate(names):
        cv.putText(
            bar,
            name,
            (j * 400 + 16, 38),
            0,
            0.74,
            (150, 237, 202) if j == 2 else (228, 232, 236),
            2,
            cv.LINE_AA,
        )
    cv.putText(bar, f"{i:03}", (1120, 38), 0, 0.69, (248, 248, 248), 1, cv.LINE_AA)
    return np.vstack(
        [
            bar,
            np.hstack(
                [
                    cv.resize(im, (400, 480), interpolation=cv.INTER_CUBIC)
                    for im in images
                ]
            ),
        ]
    )


def build(root, old):
    path = root / "K03"
    src = path / "motion_original.mp4"
    data = np.load(root / "audit.npz")
    v = [
        cv.VideoCapture(str(f))
        for f in (
            src,
            old / "motion_adfusion_output.mp4",
            path / "motion_adfusion_output.mp4",
        )
    ]
    files = [root / f"{s}.mp4" for s in ("magnified", "masks")]
    writers = [encoder(p, (1200, 540), "19001/317", src, crf=13) for p in files]
    for i in range(600):
        frames = [r.read()[1][109:205, 710:790] for r in v]
        writers[0].stdin.write(
            panel(frames, ["Source", "V0.3.1", "V0.3.2"], i).tobytes()
        )
        mask = [
            cv.cvtColor(np.uint8(255 * data[k][i]), cv.COLOR_GRAY2BGR)
            for k in ("old", "hybrid")
        ]
        writers[1].stdin.write(
            panel(
                [
                    cv.copyMakeBorder(a, 0, 3, 4, 4, cv.BORDER_CONSTANT)
                    for a in [data["src"][i], *mask]
                ],
                ["Poster area", "Old foreground", "New foreground"],
                i,
            ).tobytes()
        )
    for r in v:
        r.release()
    for w in writers:
        w.stdin.close()
        if w.wait():
            raise ValueError("Encoding error")
    for f in files:
        assert probe(f) == probe(src)
    slow = root / "crossing_slow.mp4"
    sp.run(
        [
            FF,
            "-v",
            "error",
            "-y",
            "-i",
            str(files[0]),
            "-vf",
            "trim=start_frame=420,setpts=4*(PTS-STARTPTS),fps=30,tpad=stop_mode=clone:stop_duration=0.1,trim=end_frame=360",
            "-af",
            "atrim=start=7.007,asetpts=PTS-STARTPTS,atempo=0.5,atempo=0.5,apad,atrim=end=12",
            "-c:a",
            "aac",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "13",
            "-movflags",
            "+faststart",
            str(slow),
        ],
        check=True,
    )
    count, fps, h = probe(slow)
    assert count == 360 and fps == 30 and h


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
