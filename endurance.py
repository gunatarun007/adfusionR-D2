"""One minute of repeated S01 motion for a closed-loop drift check."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.motion import process
from benchmark import FF, probe


def run(root):
    cv.setNumThreads(3)
    out = root / "endurance"
    out.mkdir(exist_ok=True)
    src = out / "motion_original.mp4"
    sp.run(
        [
            FF,
            "-v",
            "error",
            "-y",
            "-i",
            str(root / "v03/S01/motion_original.mp4"),
            "-filter_complex",
            "[0:v]split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0,loop=loop=2:size=500:start=0,setpts=N/(25*TB)[v]",
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            str(src),
        ],
        check=True,
    )
    process(src, Path("alto.png"), out, "robust")
    q = np.load(out / "motion.npz")["quads"].reshape(3, 500, 4, 2)
    info = json.loads((out / "metrics.json").read_text())
    info["max_cycle_difference_px"] = float(np.linalg.norm(q - q[0], axis=-1).max())
    info["last_first_max_px"] = float(
        np.linalg.norm(q[-1, -1] - q[0, 0], axis=-1).max()
    )
    info["streams"] = {p.name: probe(p) for p in out.glob("*.mp4")}
    assert all(v[:2] == (1500, 25) for v in info["streams"].values())
    (out / "metrics.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
