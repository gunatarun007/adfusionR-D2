import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import pycolmap as p, cv2 as cv, psutil, time, sys
from pathlib import Path

SEED = 42
p.set_random_seed(SEED)
cv.setRNGSeed(SEED)
cv.setNumThreads(1)
start = time.monotonic()
src, root = map(Path, sys.argv[1:3])
imgs = root / "frames"
out = root / "maps"
db = root / "pairs.db"
if db.exists() or imgs.exists() or out.exists():
    raise FileExistsError("Spatial mapping requires a fresh job folder.")
for d in [imgs, out]:
    d.mkdir(exist_ok=True, parents=True)
cap = cv.VideoCapture(str(src))
if int(cap.get(3)) * 9 != int(cap.get(4)) * 16:
    raise ValueError("3D prototype requires 16:9 input")
for i in range(min(int(cap.get(7)), round(20 * cap.get(5)))):
    ok, f = cap.read()
    if i % 6 == 0 and ok:
        cv.imwrite(
            str(imgs / f"{i:06d}.png"),
            cv.resize(f, (960, 540), interpolation=cv.INTER_AREA),
        )
cap.release()
opt = p.FeatureExtractionOptions()
opt.num_threads = 1
opt.sift.max_num_features = 4000
reader = p.ImageReaderOptions()
reader.camera_model = "SIMPLE_PINHOLE"
reader.default_focal_length_factor = 0.85
p.extract_features(
    db,
    imgs,
    reader_options=reader,
    camera_mode=p.CameraMode.SINGLE,
    extraction_options=opt,
    device=p.Device.cpu,
)
match = p.FeatureMatchingOptions()
match.num_threads = 1
pair = p.SequentialPairingOptions()
pair.overlap = 8
pair.quadratic_overlap = False
verify = p.TwoViewGeometryOptions()
verify.ransac.random_seed = SEED
p.match_sequential(
    db,
    verification_options=verify,
    matching_options=match,
    pairing_options=pair,
    device=p.Device.cpu,
)
opts = p.IncrementalPipelineOptions()
opts.num_threads = 1
opts.random_seed = SEED
opts.mapper.random_seed = SEED
opts.mapper.num_threads = 1
print("PyCOLMAP", p.__version__, "seed", SEED, "threads", opts.num_threads, flush=True)
maps = p.incremental_mapping(db, imgs, out, options=opts)
print(
    [(k, m.summary()) for k, m in maps.items()],
    time.monotonic() - start,
    psutil.Process().memory_info().peak_wset,
)
