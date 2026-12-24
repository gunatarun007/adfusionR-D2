"""Rebuild from delivered source excerpts. Pass the excerpt directory as the sole argument."""

import shutil
import subprocess as sp
import sys
from pathlib import Path

import imageio_ffmpeg as ff

from adfusion.evaluate import check

root = Path("output/regression")
root.mkdir(parents=True, exist_ok=True)
for s in ["original", "secondary_original"]:
    shutil.copyfile(Path(sys.argv[1]) / (s + ".mp4"), root / (s + ".mp4"))
second = root / "test2"
for name, out, flags in [
    ("original", root, []),
    ("secondary_original", second, ["--stress"]),
]:
    sp.run(
        [
            sys.executable,
            "-m",
            "adfusion",
            str(root / (name + ".mp4")),
            "alto.png",
            str(out),
            *flags,
        ],
        check=True,
    )
shutil.copyfile(second / "adfusion_output.mp4", root / "secondary.mp4")
sp.run(
    [
        ff.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(root / "original.mp4"),
        "-i",
        str(root / "adfusion_output.mp4"),
        "-filter_complex",
        "[0:v][1:v]hstack,scale=2560:720[v]",
        "-map",
        "[v]",
        "-map",
        "0:a",
        "-c:a",
        "copy",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(root / "comparison.mp4"),
    ],
    check=True,
)
check(root, second / "metrics.json")
shutil.copyfile(root / "evaluation.json", root / "metrics.json")
