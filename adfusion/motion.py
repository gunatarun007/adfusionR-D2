"""Two-pass, zero-network compositing for distant planar walls."""

import argparse
import json
import shutil
import subprocess as sp
import time
from fractions import Fraction
from functools import partial
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np
import psutil

from .motion_tracking import track
from .refinement import blend, layers
from .render import encoder
from .wall import choose, mosaic


def matte(frame, base):
    diff = cv.absdiff(cv.GaussianBlur(frame, (5, 5), 1), base).max(2)
    seed = cv.morphologyEx(
        np.uint8(diff > 12), cv.MORPH_CLOSE, np.ones((9, 9), "uint8")
    )
    blobs, _ = cv.findContours(seed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(seed)
    cv.drawContours(mask, [b for b in blobs if cv.contourArea(b) > 48], -1, 1, -1)
    return cv.GaussianBlur(mask.astype("float32"), (7, 7), 1.25)


def process(
    src,
    artfile,
    out,
    model="projective",
    person_model=None,
    *,
    playground=False,
    progress=None,
    source_rate=None,
    direction=None,
):
    def report(stage, n=0, total=0):
        if progress:
            progress(stage, n, total)

    start = time.perf_counter()
    hybrid = None
    if person_model is not None:
        if model != "robust":
            raise ValueError("Person masking requires robust mode")
        from .human import Hybrid

        hybrid = Hybrid(person_model)
    cv.setNumThreads(4)
    out.mkdir(parents=True, exist_ok=True)
    if src.resolve() in [
        (out / f"motion_{suffix}.mp4").resolve()
        for suffix in (
            "adfusion_output",
            "segmentation_preview",
            "tracking_preview",
            "comparison",
        )
    ]:
        raise ValueError("Output would overwrite source")
    v = cv.VideoCapture(str(src))
    W, H, N = [int(v.get(i)) for i in (3, 4, 7)]
    standard = W * 9 == H * 16 and W >= 944
    if N < 2 or (not standard and not playground) or W % 2 or H % 2 or v.get(5) <= 0:
        raise ValueError("Expected 16:9 CFR clip with even dimensions")
    grid = (944, 531) if standard else (W, H)
    preview_size = (W, H) if playground else (960, 540)
    rate = source_rate or str(Fraction(v.get(5)).limit_denominator(100000))
    art = cv.imread(str(artfile))
    if art is None:
        raise ValueError("Unreadable artwork")
    method = model
    anchor_mask = None
    adaptive = playground and model == "robust"
    if adaptive:
        from .surfaces import diagnostic, discover, sample, segment, visible

        report("Identifying walls and objects")
        ids, frames = sample(src, grid, N)
        pred = segment(frames)
        info = ids, frames, pred
        initial = (
            cv.resize(np.uint8(pred[0, 1] == 0), grid, interpolation=cv.INTER_NEAREST)
            > 0
        )
        diagnostic(out, frames[0], initial, [], None, {"Registration incomplete": 1})

    if model == "robust":
        from .robust import register, screen

        options = {}
        if direction:
            from .anchors import people

            from .directed_plane import aperture
            from .directed_motion import Evidence

            active = aperture(frames)
            observer = Evidence(partial(people, hybrid=hybrid), active)
            options["foreground"] = observer
        independent = bool(direction and direction.get("independent"))
        if independent:
            with np.load(out / "local-track.npz", allow_pickle=False) as local:
                matrices, quality, support = (
                    local["matrices"],
                    local["quality"],
                    local["support"],
                )
                safe, plane = local["safe"], local["plane"]
                mapped = "world_quads" in local
            if (
                len(matrices) != N
                or safe.shape != grid[::-1]
                or not np.isfinite(matrices).all()
            ):
                raise ValueError("Invalid independent seed")
            recovered = []
            options["plane"] = plane
            method = "independent wall plane"
        else:
            try:
                if direction and direction["reference"]:
                    raise ValueError("Alternate reference requires distributed anchors")
                (matrices, quality, support, recovered), method = register(
                    src, grid, progress, **options
                )
                if direction and method == "direct projective":
                    simpler = observer.choose(
                        (matrices, quality, support, recovered), grid
                    )
                    if simpler:
                        (matrices, quality, support, recovered), method = simpler
                needs_check = method == "patch similarity"
                reason = "Patch motion could not be independently confirmed"
            except ValueError as original:
                needs_check = True
                reason = str(original)
            if needs_check:
                from .anchors import recover, supported_wall

                report("Searching for stationary fixtures")
                try:
                    result, kind, scores, anchor_mask = recover(
                        src,
                        grid,
                        hybrid,
                        progress,
                        (
                            cv.resize(
                                np.uint8(pred[direction["reference"], 1] == 0),
                                grid,
                                interpolation=cv.INTER_NEAREST,
                            )
                            > 0
                        )
                        if direction
                        else (initial if adaptive else None),
                        **(
                            {"reference": int(ids[direction["reference"]])}
                            if direction
                            else {}
                        ),
                    )
                except ValueError as exc:
                    if adaptive:
                        diagnostic(out, frames[0], initial, [], None, {str(exc): 1})
                    raise ValueError(f"{reason} / {exc}") from exc
                matrices, quality, support, recovered = result
                method = "background anchors " + kind
    else:
        matrices, quality, support, recovered = track(src, model, size=grid)
    report("Reconstructing the wall")
    base, wall, loss, edges = mosaic(src, matrices, grid, full=adaptive)
    if model == "robust":
        wall = screen(base, wall, loss)
    if anchor_mask is not None:
        wall = supported_wall(wall, base, support[0], anchor_mask)
    report("Finding a clear surface")
    aspect = art.shape[1] / art.shape[0]
    if adaptive:
        # Keep the historical candidate as a proposal, with the same crop and edges.
        top = round(grid[1] * 300 / 531)
        old_base = base[:top]
        gray = cv.cvtColor(old_base, cv.COLOR_BGR2GRAY)
        boundaries = cv.Canny(gray, 18, 42)
        old = screen(
            old_base,
            (cv.dilate(boundaries, None, iterations=2) == 0) & (loss[:top] < 0.25),
            loss[:top],
        )
        zone = None
        if anchor_mask is not None:
            old = supported_wall(old, old_base, support[0], anchor_mask)
            hull = cv.fillConvexPoly(
                np.zeros_like(anchor_mask), np.int32(cv.convexHull(support[0])), 1
            )
            zone = cv.distanceTransform(1 - hull, cv.DIST_L2, 3) < 0.12 * grid[1]
        try:
            legacy = choose(old, loss[:top], boundaries, aspect, matrices, True, grid)
        except ValueError:
            legacy = None
        if independent:
            legacy = None
            loss = loss.copy()
            loss[safe == 0] = 1
        bounds = {}
        if direction and (direction["compact"] or direction["window"] != [0, 0, 1, 1]):
            window = np.array(direction["window"]) * np.tile(grid, 2)
            bounds = dict(window=window, compact=direction["compact"])
        if independent and mapped:
            from .map_geometry import placement

            method = "verified 3D wall"
            with np.load(out / "local-track.npz", allow_pickle=False) as evidence:
                q, quads, rank, wall, geometry = placement(
                    out, info, grid, matrices, aspect, plane, safe, evidence
                )
        else:
            (q, quads, rank), wall = discover(
                out, info, base, loss, matrices, quality, aspect, legacy, zone, **bounds
            )
            from .geometry import apply_geometry
            from .surfaces import maps

            report("Estimating wall orientation")
            stable, _ = maps(info, matrices, grid)
            q, quads, geometry = apply_geometry(
                out,
                frames[0],
                stable,
                q,
                quads,
                aspect,
                matrices,
                **({"active": active} if direction else {}),
            )
        if independent:
            selected = (
                cv.fillConvexPoly(np.zeros_like(safe), np.rint(q).astype(np.int32), 1)
                > 0
            )
            if not safe[selected].all():
                raise ValueError("Unsupported plane after projection")
            cv.imwrite(str(out / "anchor-wall.png"), plane * 255)
        rank["oblique"] = geometry["adjusted"]
        surface = json.loads((out / "surface.json").read_text())
        diagnostic(
            out,
            frames[0],
            wall,
            [np.float32(c) for c in surface["candidates"]],
            q,
            surface["reasons"],
            surface["planes"],
        )
        if rank["legacy"]:
            base = old_base
            wall = old
    else:
        q, quads, rank = choose(
            wall, loss, edges, aspect, matrices, model == "robust", grid
        )
    if anchor_mask is not None:
        rank["validation_p85_px"] = scores
    scale = W / grid[0]
    quads *= scale
    raw_quads = quads.copy()
    temporal = model == "robust"
    if temporal:
        from .temporal import Print, refine

        quads = refine(
            src, quads, matrices, quality, scale, grid, **(options if direction else {})
        )
        if (
            method == "verified 3D wall"
            and np.linalg.norm(quads - raw_quads, axis=2).max() > 2 * scale
        ):
            raise ValueError("Temporal correction disagrees with world anchor")
        printer = Print(
            art,
            quads,
            directed=bool(direction),
            lift=bool(direction and direction.get("lift")),
        )
    # Preserve genuine acceleration. Reject trajectories with implausible impulses.
    if N < 3 or src.suffix.lower() != ".mp4":
        raise ValueError("Expected MP4 with at least three frames")
    mid = (quads[2:] + quads[:-2]) * 0.5
    deviation = np.linalg.norm(quads[1:-1] - mid, axis=2).mean(1)
    if np.max(np.linalg.norm(np.diff(quads, axis=0), axis=2)) > W * 0.1:
        raise ValueError("Large jump")
    if deviation.max() > 35:
        raise ValueError("Unstable reference fit")
    print("Selected", q.tolist(), rank, flush=True)
    file = out / "motion_original.mp4"
    if src.resolve() != file.resolve():
        shutil.copyfile(src, file)
    writers = {}
    coverage = []
    if direction:
        from .directed_motion import Measurements

        measurements = Measurements(
            observer.rows
            if method
            in ("direct projective", "validated similarity", "verified stationary")
            else [],
            scale,
        )
    outside = protected = 0
    try:
        for name in ("adfusion_output", "tracking_preview", "segmentation_preview"):
            size = (W, H) if name == "adfusion_output" else preview_size
            writers[name] = encoder(
                out / ("motion_" + name + ".mp4"),
                size,
                rate,
                src,
                crf=9 if temporal and name == "adfusion_output" else 15,
            )
        for i, (M, quad) in enumerate(zip(matrices, quads, strict=True)):
            if i % 3 == 0:
                report("Rendering frames", i, N)
            ok, orig = v.read()
            if not ok:
                raise ValueError("Video decode failed")
            x, y = np.int32(quad.min(0)) - 12
            u, z = np.int32(quad.max(0)) + 13
            x, y = max(0, x), max(0, y)
            u, z = min(W, u), min(H, z)
            if x >= u or y >= z:
                raise ValueError("Placement left the supported field")
            roi = np.s_[y:z, x:u]
            frame = orig.copy()
            patch = frame[roi]
            warp = np.array([[scale, 0, -x], [0, scale, -y], [0, 0, 1]]) @ M
            b = cv.warpPerspective(
                base, warp, (u - x, z - y), borderMode=cv.BORDER_REPLICATE
            )
            if temporal:
                left, right = max(i - 1, 0), min(i + 1, N - 1)
                velocity = (quads[right] - quads[left]).mean(0) / (right - left)

                refine_mask = (
                    partial(hybrid.apply, orig, (x, y), quad) if hybrid else None
                )
                if method == "verified 3D wall" and i == 0:
                    from .map_geometry import initial_exposure

                    printer.offset += initial_exposure(
                        patch, b, quad - np.float32([x, y])
                    )
                patch[:], alpha, opacity = printer.render(
                    patch, b, quad - np.float32([x, y]), velocity, matte, refine_mask
                )
            else:
                alpha = matte(patch, b)
                paper = np.clip(b.astype("float32") * 1.36, 0, 242)
                layer = layers(art, quad - np.float32([x, y]), paper)
                # Match finite exposure during faster pans, without filtering positions.
                delta = (quads[min(i + 1, N - 1)] - quads[max(0, i - 1)]).mean(0) / 2
                if np.linalg.norm(delta) > 2:
                    kernel = np.zeros((9, 9), np.float32)
                    dx, dy = np.rint(delta * 0.21).astype(int)
                    dx, dy = np.clip([dx, dy], -4, 4)
                    cv.line(kernel, (4 - dx, 4 - dy), (4 + dx, 4 + dy), 1, 1)
                    layer = tuple(
                        cv.filter2D(part, -1, kernel / kernel.sum()) for part in layer
                    )
                opacity = layer[1]
                patch[:] = blend(patch, b, layer, alpha, False)
            if direction:
                measurements.record(i, M, quad, alpha, opacity, (x, y), printer.gain)
            coverage.append(
                float(np.sum(alpha * opacity) / max(float(opacity.sum()), 1e-6))
            )
            d = cv.absdiff(frame, orig)
            protected += np.count_nonzero(d[roi][alpha == 1])
            d[roi] = 0
            outside += np.count_nonzero(d)
            writers["adfusion_output"].stdin.write(frame.tobytes())
            if i == N // 4:
                cv.imwrite(
                    str(out / "motion_before_after.png"), np.vstack([orig, frame])
                )
            preview = cv.resize(frame, preview_size, interpolation=cv.INTER_AREA)
            cv.polylines(
                preview, [np.int32(quad * preview_size[0] / W)], True, (40, 235, 255), 2
            )
            for point in support[i][::4]:
                cv.circle(
                    preview,
                    tuple(np.int32(point * preview_size[0] / grid[0])),
                    2,
                    (90, 245, 110),
                    -1,
                )
            cv.putText(
                preview,
                f"{i:03}   {quality[i, 0]:.0f} inliers    RMS {quality[i, 2] * scale:.2f} px",
                (12, preview_size[1] - 22) if playground else (22, 514),
                0,
                0.65,
                (255, 255, 255),
                2,
            )
            writers["tracking_preview"].stdin.write(preview.tobytes())
            preview = cv.resize(orig, grid)
            valid = (
                cv.warpPerspective(
                    wall.astype("uint8"), M, grid, flags=cv.INTER_NEAREST
                )
                > 0
            )
            preview[valid] = preview[valid] * 0.64 + np.array([80, 222, 80]) * 0.36
            marked = np.zeros(orig.shape[:2], dtype=np.uint8)
            marked[roi][alpha > 0.5] = 255
            marked = cv.resize(marked, grid, interpolation=cv.INTER_NEAREST)
            preview[marked > 0] = (40, 60, 255)
            cv.polylines(preview, [np.int32(quad / scale)], True, (50, 215, 255), 1)
            cv.putText(
                preview,
                "Green: likely wall    Red: foreground in edit area",
                (12, grid[1] - 22) if playground else (24, 506),
                0,
                0.65,
                (255, 255, 255),
                2,
            )
            writers["segmentation_preview"].stdin.write(
                cv.resize(preview, preview_size).tobytes()
            )
    finally:
        v.release()
        for p in writers.values():
            p.stdin.close()
        codes = [p.wait() for p in writers.values()]
        if any(codes):
            raise RuntimeError(codes)
    report("Finalizing video", N, N)
    elapsed = time.perf_counter() - start
    if not playground:
        sp.run(
            [
                ff.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(file),
                "-i",
                str(out / "motion_adfusion_output.mp4"),
                "-filter_complex",
                "[0:v][1:v]hstack,scale=2560:720[v]",
                "-map",
                "[v]",
                "-map",
                "0:a?",
                "-c:a",
                "copy",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "veryfast",
                "-movflags",
                "+faststart",
                str(out / "motion_comparison.mp4"),
            ],
            check=True,
        )
    if direction:
        measurements.save(out)
    np.savez_compressed(
        out / "motion.npz",
        quads=quads,
        raw_quads=raw_quads,
        quality=quality,
        coverage=coverage,
        in_frame=visible(quads, (W, H)) if adaptive else np.ones(N),
        matrices=matrices,
    )
    data = {
        "model": model,
        "method": method,
        "person_calls": hybrid.calls if hybrid else 0,
        "person_active": hybrid.active if hybrid else 0,
        "frames": N,
        "rate": rate,
        "dimensions": [W, H],
        "ranking": rank,
        "reference_quad": quads[0].tolist(),
        "range_xy_px": np.ptp(quads.mean(1), axis=0).tolist(),
        "recovery_frames": recovered,
        "min_inliers": int(quality[:, 0].min()),
        "min_consensus": float(quality[:, 1].min()),
        "inlier_rmse_median_px": float(np.median(quality[:, 2]) * scale),
        "inlier_rmse_max_px": float(quality[:, 2].max() * scale),
        "peak_occlusion": max(coverage),
        "peak_frame": int(np.argmax(coverage)),
        "frames_above_1pct": sum(c > 0.01 for c in coverage),
        "outside_changed_channels": int(outside),
        "opaque_changed_channels": int(protected),
        "render_s": elapsed,
        "total_s": time.perf_counter() - start,
        "peak_python_MB": psutil.Process().memory_info().peak_wset / 1e6,
        "api_usd": 0,
    }
    (out / "metrics.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("src", "art", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--model", choices=["projective", "similarity", "robust"], default="projective"
    )
    parser.add_argument("--person-model", type=Path)
    args = parser.parse_args()
    process(args.src, args.art, args.out, args.model, args.person_model)
