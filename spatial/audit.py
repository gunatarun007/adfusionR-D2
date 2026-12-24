import sys, shutil, json, inspect
from pathlib import Path
import cv2 as cv, numpy as np
from playground import local_planes as l, media

root = Path(sys.argv[2])
src = root / l.SOURCE
if not src.exists():
    shutil.copyfile(sys.argv[1], src)
meta = media.metadata(src, prepare_upload=True)
original = l.checked
rows = []


def check(a, b, ids, shape):
    f = inspect.currentframe().f_back.f_locals
    tr = ids % 4 != 0
    row = dict(
        step=f["i"], count=len(ids), refresh=ids is not f["ids"], train=int(tr.sum())
    )
    rows.append(row)
    try:
        return original(a, b, ids, shape)
    except ValueError as e:
        row.update(error=str(e))
        if tr.sum() > 4 and (~tr).any():
            H, m = cv.findHomography(a[tr], b[tr], cv.RANSAC, 2.0)
            if H is not None:
                err = l.A.norm(l.A.project(a, H), b)
                row.update(
                    consensus=float(m.mean()),
                    held85=float(np.percentile(err[~tr], 85)),
                    median=float(np.median(err)),
                    support=float((err < 2).mean()),
                )
                F, ok = cv.findFundamentalMat(a, b, cv.USAC_MAGSAC, 1.0, 0.999)
                if ok is not None:
                    row["epipolar"] = float(ok.mean())
        raise


l.checked = check
_, logs, views = l.search(root, (0, 0, meta["width"], meta["height"]), meta, print)
(root / "audit.json").write_text(json.dumps([logs, rows], indent=2))
cv.imwrite(
    str(root / "regions.jpg"),
    np.vstack([cv.resize(im, (320, 180)) for im in views.values()]),
)
