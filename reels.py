"""Make silent review reels from the accepted outputs and failure diagnostics."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from benchmark import FF, probe


def make(root, name, selection, manifest):
    out = root / f"adfusion_v03_{name}.mp4"
    proc = sp.Popen(
        [
            FF,
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "1280x800",
            "-pix_fmt",
            "bgr24",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "veryfast",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=sp.PIPE,
    )
    count = 0
    credits = []
    for clip in selection:
        edition, key, label, begin, length = clip
        meta = manifest[key]
        path = root / edition / key
        data = json.loads((path / "metrics.json").read_text())
        if name == "showcase" and not data["success"]:
            raise ValueError(key)
        prefix = (
            "motion_adfusion_output" if data["rendered"] else "motion_tracking_preview"
        )
        v = cv.VideoCapture(str(path / (prefix + ".mp4")))
        fps = v.get(5)
        start = round(begin * fps)
        v.set(1, start)
        author = (
            meta["author"].encode("ascii", "ignore").decode().strip()
            or "See credits.md"
        )
        credits.append(
            f"- {edition} {key} · {label} · [{meta['title']}]({meta['page']}) by {meta['author']} · [{meta['license']}]({meta['terms']})"
        )
        index = -1
        for j in range(round(length * 25)):
            goal = round(j / 25 * fps)
            while index < goal:
                ok, b = v.read()
                index += 1
                if not ok:
                    break
            if not ok:
                break
            canvas = np.full((800, 1280, 3), (23, 20, 16), np.uint8)
            canvas[:720] = cv.resize(b, (1280, 720), interpolation=cv.INTER_CUBIC)
            cv.putText(
                canvas,
                edition.upper() + "   /   " + key,
                (22, 756),
                0,
                0.75,
                (125, 234, 187),
                2,
                cv.LINE_AA,
            )
            cv.putText(
                canvas, label, (220, 756), 0, 0.78, (247, 245, 242), 2, cv.LINE_AA
            )
            cv.putText(
                canvas,
                "Adapted footage   /   "
                + author[:55]
                + "   /   "
                + meta["license"]
                + "   /   See accompanying credits.md",
                (23, 784),
                0,
                0.49,
                (191, 191, 191),
                1,
                cv.LINE_AA,
            )
            proc.stdin.write(canvas.tobytes())
            count += 1
        v.release()
    proc.stdin.close()
    if proc.wait() or probe(out)[0] != count:
        raise RuntimeError("Incomplete reel")
    out.with_suffix(".md").write_text(
        "# "
        + name.replace("_", " ").title()
        + "\n\nTrimmed, muted and adapted with fictional advertising or diagnostics. Credits appear in screen order. Adaptations of ShareAlike material are offered under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No endorsement implied.\n\n"
        + "\n".join(credits),
        encoding="utf8",
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    manifest = {
        a["id"]: a
        for a in json.loads(
            (root / "benchmark_manifest.json").read_text(encoding="utf8")
        )
    }
    for name, clips in json.loads(
        (root / "selections.json").read_text(encoding="utf-8-sig")
    ).items():
        make(root, name, clips, manifest)
