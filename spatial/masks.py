from pathlib import Path
from adfusion.surfaces import segment
import numpy as np, cv2 as cv, sys

root = Path(sys.argv[1])
files = sorted((root / "frames").glob("*.png"))[::2]
for i in range(0, len(files), 10):
    batch = files[i : i + 10]
    for f, s in zip(batch, segment([cv.imread(str(q)) for q in batch])):
        cv.imwrite(
            str(f.with_suffix(".mask.jpg").with_name(f.stem + ".mask.jpg")),
            np.uint8(s[1] == 0) * 255,
        )
