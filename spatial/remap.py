from pathlib import Path
import pycolmap as pc, sys, time


def recover(db, imgs, out):
    start = time.monotonic()
    for attempt, angle in enumerate([70, 90, 55]):
        import math

        database = pc.Database.open(db)
        cam = database.read_camera(1)
        params = cam.params.copy()
        params[0] = cam.width / (2 * math.tan(math.radians(angle / 2)))
        cam.params = params
        database.update_camera(cam)
        database.close()
        folder = out.parent / f"alternative{attempt}"
        folder.mkdir()
        opt = pc.IncrementalPipelineOptions()
        opt.random_seed = attempt
        opt.num_threads = 4
        maps = pc.incremental_mapping(db, imgs, folder, options=opt)
        print(
            angle,
            [(i, r.num_reg_images(), r.cameras[1].params) for i, r in maps.items()],
            time.monotonic() - start,
            flush=True,
        )
        for i, r in maps.items():
            if r.num_reg_images() >= 10 and abs(r.cameras[1].params[-1]) < 0.3:
                r.write((folder / str(i)))
                (folder / str(i)).rename(out / f"alt{attempt}-{i}")
        if any(
            r.num_reg_images() >= len(list(imgs.glob("*.png"))) * 0.75
            and abs(r.cameras[1].params[-1]) < 0.3
            for r in maps.values()
        ):
            break


if __name__ == "__main__":
    root = Path(sys.argv[1])
    recover(root / "pairs.db", root / "frames", root / "maps")
