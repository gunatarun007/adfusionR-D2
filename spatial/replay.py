from playground.spatial_recovery import recover, seed
import sys, json, time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
t = time.monotonic()
info, pics = recover(root, print)
for c in info["anchors"]:
    try:
        seed(root / "spatial", c)
        c["gate"] = "eligible for engine validation"
    except ValueError as e:
        c["gate"] = str(e)
info["seconds"] = time.monotonic() - t
(root / "verification.json").write_text(json.dumps(info, indent=2))
print(info)
