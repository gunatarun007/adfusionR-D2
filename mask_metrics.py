"""Post-render metrics for K03 and a separate complete-cover control."""

import csv
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.human import Hybrid
from adfusion.motion import matte
from adfusion.temporal import Print
from occlusion_check import score


def control(root, net):
    v = cv.VideoCapture(str(root / "K03/motion_original.mp4"))
    bg = v.read()[1]
    v.set(1, 510)
    jacket = v.read()[1][207:252, 747:773]
    v.release()
    q = np.float32([[740, 126], [783, 126], [783, 183], [740, 183]])
    roi = np.s_[114:196, 728:796]
    renderer = Print(cv.imread("alto.png"), q[None])
    hybrid = Hybrid(net)
    result = []
    for phase in ["clear", "cover", "cover", "cover", "clear", "clear"]:
        src = bg.copy()
        if phase == "cover":
            src[roi] = cv.resize(jacket, (68, 82))
        f, m, _ = renderer.render(
            src[roi],
            bg[roi],
            q - np.float32([728, 114]),
            np.zeros(2),
            matte,
            partial(hybrid.apply, src, (728, 114), q),
        )
        if not result:
            first = f
        result.append(
            {
                "phase": phase,
                "coverage": float(m.mean()),
                "changed_values": int(
                    np.count_nonzero(f != (first if phase == "clear" else src[roi]))
                ),
            }
        )
    return result


def main(root, net):
    d = np.load(root / "audit.npz")
    polys = {}
    for k in ["polygons", "additional"]:
        shapes = json.loads(
            Path(f"research/v032/{k}.json").read_text(encoding="utf-8-sig")
        )
        polys.update(shapes)
        (root / f"{k}.json").write_text(json.dumps(shapes))
    masks = []
    for key, shape in polys.items():
        mask = cv.fillPoly(np.zeros((80, 64), np.uint8), [np.int32(shape)], 255)
        cv.imwrite(str(root / "manual" / f"{key}.png"), mask)
        masks.append(mask[10:67, 13:55] > 0)
    t = np.array(masks)
    ids = np.int32(list(polys))
    stats = {}
    rows = []
    for name in ["old", "hybrid", "person", "no_flow"]:
        m = d[name][ids]
        core = np.array(
            [
                cv.erode(a.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0)
                > 0
                for a in t
            ]
        )
        stable = np.abs(np.diff(cv_gray(d["src"][420:]), axis=0)) <= 3
        change = np.diff(d[name][420:], axis=0)
        prior = d[name][420:] >= 0.5
        stats[name] = {
            "all": score(m, t),
            "additional": score(m[18:], t[18:]),
            "interior_leak_pct": float((1 - m[core]).mean() * 100),
            "stable_toggle_pct": float((prior[1:] != prior[:-1])[stable].mean() * 100),
            "stable_alpha_step": float(abs(change)[stable].mean()),
        }
        for i, a, b in zip(ids, m, t, strict=True):
            rows.append(dict(frame=i, method=name, **score(a, b)))
    # Previously obstructed locations that the annotated silhouette has vacated.
    order = np.argsort(ids)
    exposed = t[order][:-1] & ~t[order][1:]
    for name in ["old", "hybrid"]:
        stats[name]["vacated_still_hidden_pct"] = float(
            (d[name][ids[order][1:]][exposed] >= 0.5).mean() * 100
        )
    with (root / "frame_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    stats["cover_control"] = control(root, net)
    for k in ("S01", "K03", "P03", "P04"):
        r = root / k
        v = json.loads((r / "metrics.json").read_text())
        stats[k] = json.loads((r / "temporal.json").read_text())
        stats[k]["audio_frame_match"] = all(
            x == v["files"]["original"] for x in v["files"].values()
        )
        stats[k]["byte_identical"] = (
            hashlib.sha256((r / "before.mp4").read_bytes()).digest()
            == hashlib.sha256((r / "motion_adfusion_output.mp4").read_bytes()).digest()
        )
        print(
            k,
            stats[k]["byte_identical"],
            stats[k]["audio_frame_match"],
            stats[k]["after"]["fps"],
        )
    (root / "metrics.json").write_text(json.dumps(stats, indent=2))
    print(stats["old"], stats["hybrid"], stats["cover_control"])


def cv_gray(a):
    return np.array([cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in a], np.float32)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
