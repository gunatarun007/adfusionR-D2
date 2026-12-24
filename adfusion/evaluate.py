import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np


def check(root, second):
    data = {}
    for key, f, g, m in [
        ("primary", "original", "adfusion_output", root / "metrics.json"),
        ("secondary", "secondary_original", "secondary", second),
    ]:
        metrics = json.loads(m.read_text())
        x, y, u, z = metrics["roi"]
        values = []
        brightness = []
        a, b = [cv.VideoCapture(str(root / (p + ".mp4"))) for p in (f, g)]
        for i in range(metrics["frames"]):
            left = a.read()[1]
            right = b.read()[1]
            diff = cv.absdiff(left, right)
            diff[y:z, x:u] = 0
            values.append(
                diff.sum() / ((left.shape[0] * left.shape[1] - (z - y) * (u - x)) * 3)
            )
            brightness.append(
                cv.cvtColor(
                    right[y + 25 : z - 25, x + 25 : u - 25], cv.COLOR_BGR2GRAY
                ).mean()
            )
        assert not a.read()[0] and not b.read()[0]
        a.release()
        b.release()
        metrics.update(
            encoded_outside_mae=float(np.mean(values)),
            poster_gray_mean_sd=float(np.std(brightness)),
        )
        data[key] = metrics
    for f in root.glob("*.mp4"):
        cmd = [ff.get_ffmpeg_exe(), "-v", "error", "-xerror", "-i", str(f)]
        sp.run(cmd + ["-f", "null", "-"], check=True)
        h = sp.check_output(cmd + ["-map", "0:a", "-c", "copy", "-f", "hash", "-"])
        v = cv.VideoCapture(str(f))
        data.setdefault("files", {})[f.name] = {
            "audio": h.decode().strip(),
            "frames": int(v.get(7)),
            "fps": v.get(5),
            "width": v.get(3),
            "height": v.get(4),
        }
        v.release()
    for name, info in data["files"].items():
        base = (
            "secondary_original.mp4" if name.startswith("secondary") else "original.mp4"
        )
        for k in ["audio", "frames", "fps"]:
            assert info[k] == data["files"][base][k], name
    (root / "evaluation.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
