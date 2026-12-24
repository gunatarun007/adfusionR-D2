"""Create browser-test inputs from the existing local licensed benchmark."""

import subprocess as sp

from .media import ALTO, FF, HERE

root = HERE.parent.parent
work = root / "work"
work.mkdir(exist_ok=True)


def encode(target, *args):
    sp.run(
        [FF, "-v", "error", "-y", *args, "-threads", "3", str(work / target)],
        check=True,
    )


if __name__ == "__main__":
    for name, shape, duration in [("long", "320x180", 20), ("big", "1920x1080", 1)]:
        encode(
            name + "33.mp4",
            "-f",
            "lavfi",
            "-i",
            f"color=black:size={shape}:duration={duration}",
        )
    encode(
        "extended33.mp4",
        "-stream_loop",
        "2",
        "-i",
        str(root / "outputs/v03/v03/P04/motion_original.mp4"),
        "-t",
        "23",
        "-vf",
        "fps=30",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-c:a",
        "aac",
    )
    for name, key, transform in [
        ("portrait", "P03", "crop=320:540:640:0"),
        ("vertical", "P04", "crop=304:540:0:0"),
        ("small", "P04", "scale=640:360"),
    ]:
        audio = ["-an"] if name == "small" else ["-c:a", "copy"]
        encode(
            name + "33.mp4",
            "-i",
            str(root / "outputs/v03/v03" / key / "motion_original.mp4"),
            "-t",
            "4",
            "-vf",
            transform,
            "-c:v",
            "libx264",
            "-crf",
            "16",
            *audio,
        )
    encode("adtest.jpg", "-i", str(ALTO), "-vf", "scale=360:480", "-frames:v", "1")
