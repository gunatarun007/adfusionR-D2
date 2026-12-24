"""Replay K03 only. No annotations are used by motion.process."""

import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import psutil

from adfusion.motion import matte
from adfusion.temporal import Print
from adfusion.wall import mosaic


def score(m, t):
    a = m >= 0.5
    return {
        k: round(float(v) * 100, 4)
        for k, v in {
            "IoU": (a & t).sum() / (a | t).sum(),
            "accuracy": (a == t).mean(),
            "miss": (~a)[t].mean(),
            "hole": a[~t].mean(),
            "leak": (1 - m[t]).mean(),
            "cut": m[~t].mean(),
        }.items()
    }


def run(src, out, weights=None):
    cv.setNumThreads(3)
    d = np.load(src / "motion.npz")
    Q = d["quads"]
    video = src / "motion_original.mp4"
    base = mosaic(video, d["matrices"])[0]
    art = cv.imread("alto.png")
    legacy, clean = [Print(art, Q) for _ in range(2)]
    v = cv.VideoCapture(str(video))
    records = {}

    def add(name, m):
        records.setdefault(name, []).append(m.copy())

    times = []
    if weights:
        from adfusion.human import Hybrid

        hybrid = Hybrid(weights)
    for i, (q, M) in enumerate(zip(Q, d["matrices"], strict=True)):
        frame = v.read()[1]
        x, y = np.int32(q.min(0)) - 12
        u, z = np.int32(q.max(0)) + 13
        a = frame[y:z, x:u]
        H = np.array([[960 / 944, 0, -x], [0, 960 / 944, -y], [0, 0, 1]]) @ M
        b = cv.warpPerspective(base, H, (u - x, z - y), borderMode=cv.BORDER_REPLICATE)
        l = q - np.float32([x, y])
        wall, m = legacy.foreground(a, b, l, matte)
        if i == 0:
            plate = frame
        cleanmask = clean.foreground(a, plate[y:z, x:u], l, matte)[1]
        reg = np.s_[126 - y : 183 - y, 741 - x : 783 - x]
        bg = np.uint8(np.clip(np.rint(wall), 0, 255))
        add("old", m[reg])
        add("hard", np.float32(m[reg] >= 0.5))
        add("no_history", matte(a, bg)[reg])
        add("first_plate", cleanmask[reg])
        diff = cv.absdiff(cv.GaussianBlur(a, (5, 5), 1), bg).max(2)
        add("raw", np.float32(diff[reg] > 12))
        add("diff", diff[reg])
        add("src", a[reg])
        add("base", b[reg])
        if weights and i >= 420:
            tic = time.perf_counter()

            (tx, ty), pr = hybrid.detect(frame, q)
            prob = pr[126 - ty : 183 - ty, 741 - tx : 783 - tx]
            times.append(time.perf_counter() - tic)
            add("person", prob)
        if weights:
            prev = hybrid.previous
            hybrid.previous = None
            add("no_flow", hybrid.apply(frame, (x, y), q, wall, m)[reg])
            hybrid.previous = prev
            add("hybrid", hybrid.apply(frame, (x, y), q, wall, m)[reg])
    v.release()
    polygons = json.loads(
        Path("research/v032/polygons.json").read_text(encoding="utf-8-sig")
    )
    ids = np.array(list(map(int, polygons)))
    truth = []
    (out / "manual").mkdir(exist_ok=True)
    for key, shape in polygons.items():
        mask = cv.fillPoly(np.zeros((80, 64), np.uint8), [np.int32(shape)], 255)
        cv.imwrite(str(out / "manual" / f"{key}.png"), mask)
        truth.append(mask[10:67, 13:55] > 0)
    t = np.array(truth)
    rows = {k: np.array(m) for k, m in records.items()}
    if weights:
        rows["person"] = np.pad(rows["person"], ((420, 0), (0, 0), (0, 0)))
        rows["union"] = np.maximum(rows["person"], rows["old"])
        print(
            "CPU ms",
            np.mean(times) * 1000,
            "MB",
            psutil.Process().memory_info().peak_wset / 1e6,
        )
    stats = {
        name: score(m[ids], t)
        for name, m in rows.items()
        if name not in ["diff", "src", "base"]
    }
    stats["oracle_mask"] = score(t.astype("float32"), t)
    print(stats)
    (out / "ablation.json").write_text(json.dumps(stats, indent=2))
    np.savez_compressed(out / "audit.npz", truth=t, ids=ids, **rows)
    if weights:
        frames = []
        for i, gt in zip(ids, t, strict=True):
            cells = [rows["src"][i]] + [
                cv.cvtColor(np.uint8(x * 255), cv.COLOR_GRAY2BGR)
                for x in (gt, rows["old"][i], rows["person"][i], rows["hybrid"][i])
            ]
            frames.append(np.hstack(cells))
        cv.imwrite(
            str(out / "audit.png"),
            cv.resize(
                np.vstack(
                    [np.hstack(frames[i : i + 3]) for i in range(0, len(frames), 3)]
                ),
                None,
                fx=2,
                fy=2,
                interpolation=0,
            ),
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
