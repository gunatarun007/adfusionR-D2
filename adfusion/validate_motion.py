"""Full-stream checks and a wall-relative stability measurement."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np


def validate(root):
    metrics = json.loads((root / "metrics.json").read_text())
    with np.load(root / "motion.npz") as d:
        quads = d["quads"]
        coverage = d["coverage"]
    n = metrics["frames"]
    files = {}
    for name in (
        "original",
        "adfusion_output",
        "comparison",
        "tracking_preview",
        "segmentation_preview",
    ):
        f = root / f"motion_{name}.mp4"
        command = [ff.get_ffmpeg_exe(), "-v", "error", "-xerror", "-i", str(f)]
        sp.run(command + ["-f", "null", "-"], check=True)
        audio = (
            sp.check_output(
                command + ["-map", "0:a?", "-vn", "-c", "copy", "-f", "hash", "-"]
            )
            if "Audio:"
            in sp.run(
                [ff.get_ffmpeg_exe(), "-hide_banner", "-i", str(f)],
                capture_output=True,
                check=False,
            ).stderr.decode(errors="ignore")
            else b""
        )
        v = cv.VideoCapture(str(f))
        files[name] = {
            "audio": audio.decode().strip(),
            "frames": int(v.get(7)),
            "fps": v.get(5),
        }
        v.release()
        if files[name] != files["original"] or files[name]["frames"] != n:
            raise ValueError(f"Stream mismatch {name}")
    a, b = [
        cv.VideoCapture(str(root / f"motion_{name}.mp4"))
        for name in ("original", "adfusion_output")
    ]
    maes = []
    shifts = []
    means = []
    # Rectify relative to each predicted poster quad. Compare adjacent wall
    # edges above and to the left with their first-frame positions.
    w, h = np.int32(np.round(np.linalg.norm(quads[0, [1, 3]] - quads[0, 0], axis=1)))
    dst = np.float32([[40, 40], [40 + w, 40], [40 + w, 40 + h], [40, 40 + h]])

    def profiles(img):
        return [img[44 : 44 + h // 2, :36].mean(0), img[:36, 48 : 32 + w].mean(1)]

    for i, q in enumerate(quads):
        src = a.read()[1]
        out = b.read()[1]
        diff = cv.absdiff(src, out)
        x, y = np.int32(q.min(0)) - 12
        u, z = np.int32(q.max(0)) + 13
        diff[y:z, x:u] = 0
        maes.append(diff.sum() / (diff.size - diff[y:z, x:u].size))
        M = cv.getPerspectiveTransform(q, dst)
        gray = cv.cvtColor(
            cv.warpPerspective(src, M, (w + 80, h + 80)), cv.COLOR_BGR2GRAY
        )
        values = profiles(gray)
        if i == 0:
            anchors = values
        shifts.append([offset(r, s) for r, s in zip(anchors, values, strict=True)])
        means.append(
            cv.warpPerspective(out, M, (w + 80, h + 80))[
                45 : 40 + h - 5, 45 : 40 + w - 5
            ].mean()
        )
    a.release()
    b.release()
    shifts = np.array(shifts)
    metrics.update(
        files=files,
        outside_encoded_mae=float(np.mean(maes)),
        clear_brightness_sd=float(np.std(np.array(means)[coverage < 0.001])),
        seam_shift_p95_px=np.percentile(abs(shifts), 95, axis=0).tolist(),
        seam_step_median_px=np.median(abs(np.diff(shifts, axis=0)), axis=0).tolist(),
    )
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))


def offset(reference, line):
    template = np.float32(reference[6:-6])
    response = cv.matchTemplate(np.float32(line), template, cv.TM_CCOEFF_NORMED).ravel()
    i = int(response.argmax())
    if i == 0 or i == len(response) - 1:
        return i - 6
    l, m, r = response[i - 1 : i + 2]
    return float(i - 6 + 0.5 * (l - r) / (l - 2 * m + r + 1e-8))


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
