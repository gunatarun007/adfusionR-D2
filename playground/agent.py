"""A single autonomous run. State is published atomically after each local or remote action."""

import json, sys, time, subprocess as sp
from pathlib import Path
import cv2 as cv
import numpy as np
from .agent_api import DirectorSession, MODEL, Unavailable
from .agent_tools import check, rectangle, safe_area, ToolError
from . import agent_cv as engine, physical_review, world
from .direction import frames, read, SOURCE
from .media import HERE


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=True), encoding="utf8"
    )
    for retry in range(5):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if retry == 4:
                raise
            time.sleep(0.025)


def down(im):
    ratio = min(1, 960 / max(im.shape[:2]))
    return cv.resize(im, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)


class Director:
    def __init__(self, root, limit, paid=False, cap=0):
        if not 5 <= limit <= 16:
            raise ValueError("Invalid tool limit")
        self.root = root
        self.meta = read(root / "source.json")
        self.w, self.h, self.n = [self.meta[k] for k in ("width", "height", "frames")]
        self.src = root / SOURCE
        self.t0 = time.monotonic()
        self.data = dict(
            model=MODEL.removesuffix(":free") if paid else MODEL,
            cap=cap,
            limit=limit,
            steps=[],
            calls=[],
            regions={},
            excluded=[],
            attempts=[],
            current="Inspecting keyframes",
            state="running",
        )
        self.api = DirectorSession(self.data["calls"], paid, cap)
        self.region = None
        self.holes = []
        self.seen = set()
        self.attempts = set()
        self.failed_tracks = set()
        self.plane_runs = set()
        self.pending_plane = False
        self.last_span = None
        self.error = None
        self.current = None
        self.reviewed = False
        self.images = []
        self.extended = None
        self.verified = None
        self.plane_review = None
        self.receipt = {}
        self.masks = {}

    def checkpoint(self, label=None):
        if label:
            self.data["current"] = label
        self.data["seconds"] = round(time.monotonic() - self.t0, 2)
        calls = self.data["calls"]
        self.data["usd"] = (
            sum(c["usd"] for c in calls)
            if all(c["usd"] is not None for c in calls)
            else None
        )
        save(self.root / "agent.json", self.data)

    def pictures(self, pics):
        self.images = []
        refs = []
        for i, (label, im) in enumerate(pics.items()):
            if im is None:
                continue
            name = f"view-{len(self.data['steps'])}-{i}.jpg"
            if not cv.imwrite(str(self.root / name), down(im)):
                raise ToolError("Cannot save visual evidence.")
            refs.append(dict(label=label, file=name))
            self.images.append(im)
        return refs

    def options(self):
        choices = [
            "inspect_video",
            "get_keyframes",
            "get_frame",
            "detect_scene_boundaries",
            "isolate_region",
            "exclude_region",
            "decline",
        ]
        if self.region:
            choices += [
                "inspect_motion",
                "select_reference",
                "inspect_anchors",
                "detect_walls",
                "inspect_segmentation",
                "inspect_depth",
                "propose_placement",
                "solve_geometry",
                "track_surface",
            ]
            if self.attempts:
                choices += ["refine_placement"]
        if (
            not self.current
            and self.region
            and getattr(self, "box", self.region) not in self.plane_runs
            and len(self.attempts) < 3
        ):
            choices.append("initialize_wall_plane")
            if self.pending_plane:
                return ["initialize_wall_plane"]
        if self.current:
            choices += ["inspect_persistent_anchor", "inspect_readability"]
            if self.extended == self.current:
                choices.append("verify_recovery")
            elif hasattr(self, "span") and self.span != (0, self.n):
                choices.append("relocalize_wall")
            choices += ["inspect_occlusion", "inspect_planes", "inspect_temporal"]
            if (
                getattr(self, "stats", {}).get("geometry") != "Low"
                or self.plane_review == self.current
            ):
                choices.append("render_preview")
            if (
                self.reviewed
                and not (
                    self.data.get("independent_candidate") == self.current
                    and "relocalize_wall" in choices
                    and not (self.dest / "world-attempt").exists()
                )
                and "render_preview" in choices
                and (self.extended != self.current or self.verified == self.current)
            ):
                choices += ["render_final"]
        if self.error:
            choices.append("inspect_failure")
        if (
            getattr(self, "spatial", False)
            and not self.current
            and self.region
            and self.box == (0, 0, self.w, self.h)
            and self.box in self.plane_runs
            and self.attempts
            and self.w * 9 == self.h * 16
            and self.w >= 960
        ):
            if not hasattr(self, "spatial_rows"):
                if (
                    len(self.data["calls"]) - int("pending" in self.data) + 1
                    < self.data["limit"]
                ):
                    return ["inspect_spatial_map"]
            elif self.spatial_rows and len(self.attempts) < 3:
                choices.append("try_spatial_anchor")
                if (
                    len(self.data["calls"]) + 1 < self.data["limit"]
                    and "decline" in choices
                ):
                    choices.remove("decline")
        return choices

    def overview(self):
        im = frames(self.src, [self.span[0] if self.current else 0])[0]
        for x, y, r, t in self.holes:
            im[y:t, x:r] = cv.addWeighted(
                im[y:t, x:r], 0.4, np.full_like(im[y:t, x:r], (40, 40, 220)), 0.6, 0
            )
        if self.region:
            cv.rectangle(im, self.box[:2], self.box[2:], (30, 230, 90), 3)
        return im

    def setup(self, name, a):
        box = rectangle(a, self.w, self.h, name == "exclude_region")
        if name == "exclude_region":
            if len(self.holes) >= 6:
                raise ToolError("Exclusion limit. Select a smaller physical camera.")
            holes = self.holes + [box]
            if self.region:
                self.box = safe_area(self.region, holes)
            self.holes = holes
            self.data["excluded"].append(
                dict(id="X" + str(len(holes)), kind=a["kind"], pixels=box)
            )
        else:
            self.box = safe_area(box, self.holes)
            self.region = box
            self.data["region"] = "R" + str(len(self.data["regions"]) + 1)
            self.data["regions"][self.data["region"]] = dict(
                pixels=box, layout=a["layout"], foreground=a["foreground"]
            )
        self.last_span = None
        self.current = None
        self.reviewed = False
        self.data.pop("candidate", None)
        if hasattr(self, "dest"):
            del self.dest
        if self.region:
            self.box = safe_area(self.region, self.holes)
            self.data["camera"] = self.box
        return dict(
            region=self.data.get("region"),
            camera_pixels=self.data.get("camera"),
            excluded=list(self.data["excluded"]),
        ), {"Camera in green · exclusions in red": self.overview()}

    def segment(self):
        from adfusion.surfaces import segment

        x, y, r, t = self.box
        a, b = self.span if self.current else (0, self.n)
        key = (self.box, a, b)
        if key not in self.masks:
            ids = sorted({a, (a + b) // 2, b - 1})
            ims = [im[y:t, x:r] for im in frames(self.src, ids)]
            maps = segment(ims)
            fractions = []
            pics = {}
            for i, im, pred in zip(ids, ims, maps, strict=True):
                wall = (
                    cv.resize(pred[1], (r - x, t - y), interpolation=cv.INTER_NEAREST)
                    == 0
                )
                fractions.append(round(float(wall.mean()), 4))
                layer = np.where(wall[:, :, None], [55, 214, 80], [40, 40, 200]).astype(
                    "uint8"
                )
                pics[f"Wall mask · frame {i}"] = cv.addWeighted(
                    im, 0.65, layer, 0.35, 0
                )
            self.masks[key] = (
                dict(
                    frames=ids,
                    wall_fractions=fractions,
                    note="Semantic evidence only. Validate with propose_placement.",
                ),
                pics,
            )
        return self.masks[key]

    def propose(self, a, local=None):
        span = (round(a["start"] * self.n), round(a["end"] * self.n))
        if span[1] - span[0] < min(self.n, max(3, round(self.meta["fps"]))):
            raise ToolError(
                "Use an interval of at least one second or the entire short clip."
            )
        box = safe_area(self.region, self.holes)
        target = (
            box
            if a["position"] == "any"
            else safe_area(box, [], a["position"], a["size"])
        )
        x, y, r, t = box
        reference = {"first": 0, "middle": 3, "last": -1}[a.get("reference", "first")]
        if reference == 3 and span[1] - span[0] < 7:
            raise ToolError(
                "Use first or last on an interval shorter than seven frames."
            )
        config = dict(
            reference=reference,
            lift=a.get("lighting") == "lift",
            compact=a["size"] == "smaller",
            window=(
                (np.array(target) - [x, y, x, y]) / [r - x, t - y, r - x, t - y]
            ).tolist(),
        )
        if local is not None:
            config.update(independent=True, local_track=local)
            reference = "local"
        track_key = (span, box, reference)
        # Small coordinate rounding differences do not constitute a new recovery plan.
        if any(
            ref == reference
            and max(abs(i - j) for i, j in zip(tried_box, box)) <= 2
            and max(abs(i - j) for i, j in zip(tried_span, span)) <= 1
            for tried_span, tried_box, ref in self.failed_tracks
        ):
            raise ToolError(
                "Registration already failed here. Changing poster size or position cannot help. Change reference, physical camera or interval."
            )
        key = (track_key, target, config["compact"], config["lift"])
        if key in self.attempts:
            raise ToolError(
                "This camera and time window was already tried. Change the framing or interval."
            )
        if len(self.attempts) >= 3:
            raise ToolError(
                "Three draft attempts exhausted. Decline if no safe preview remains."
            )
        self.attempts.add(key)
        self.last_span = span
        cid = f"C{len(self.attempts)}"
        self.dest = self.root / cid
        self.span, self.box = span, box
        self.current = None
        self.reviewed = False
        self.data.pop("candidate", None)
        self.data["camera"] = box
        attempt = dict(
            id=cid,
            region=self.data["region"],
            camera=box,
            placement=target,
            frames=span,
            plan=a,
        )
        self.data["attempts"].append(attempt)
        self.checkpoint("Validating " + cid)
        try:
            self.receipt, self.stats = engine.draft(
                self.root, self.dest, box, span, self.meta, self.checkpoint, config
            )
        except (ValueError, sp.SubprocessError) as exc:
            attempt["failure"] = (
                str(exc)[:440]
                if isinstance(exc, ValueError)
                else "Local video preparation failed."
            )
            if getattr(exc, "registration", False):
                self.failed_tracks.add(track_key)
                self.pending_plane = box not in self.plane_runs
                attempt["stage"] = "registration"
                attempt["failure"] += (
                    " Inspect anchors. Independent plane validation is required before declining if available."
                )
            raise ToolError(attempt["failure"]) from exc
        self.pending_plane = False
        self.checkpoint("Measuring temporal stability")
        self.stats["temporal"] = physical_review.measure(self.dest)
        self.stats["readability"] = world.readability(self.dest)[0]
        self.stats["anchor"] = world.seed(self.dest, span[0])
        if local is not None:
            self.data["independent_candidate"] = cid
        self.error = None
        self.current = cid
        self.data["candidate"] = cid
        attempt["measurements"] = self.stats
        return dict(
            candidate=cid,
            **self.stats,
            next="Inspect planes first. A default normal is not a measured angle."
            if self.stats["geometry"] == "Low"
            else "Review the grid and request render_preview.",
        ), self.diagnostics()

    def diagnostics(self):
        pics = {}
        if hasattr(self, "dest"):
            for file, label in (
                ("surface.png", "Wall proposals"),
                ("depth.jpg", "Relative depth"),
                ("grid.jpg", "Perspective grid"),
                ("quad.jpg", "Projected corners"),
            ):
                if (self.dest / file).is_file():
                    pics[label] = cv.imread(str(self.dest / file))
            if self.current:
                for file, label, i in (
                    (engine.MOVIES[1], "Tracking anchors", self.stats["motion_frame"]),
                    (
                        engine.MOVIES[2],
                        "Peak foreground mask",
                        self.stats["peak_frame"],
                    ),
                ):
                    pics[label] = frames(self.dest / file, [i])[0]
        return pics

    def invoke(self, name, a):
        if name == "inspect_video":
            return self.meta, {}
        if name in ("get_frame", "get_keyframes"):
            ids = sorted(
                set(
                    round(t * (self.n - 1))
                    for t in (
                        [a["time"]]
                        if name == "get_frame"
                        else np.linspace(a["start"], a["end"], 5)
                    )
                )
            )
            return dict(frames=ids), dict(
                zip(
                    [f"Source frame {i}" for i in ids],
                    frames(self.src, ids),
                    strict=True,
                )
            )
        if name == "detect_scene_boundaries":
            cap = cv.VideoCapture(str(self.src))
            prev = None
            scores = []
            try:
                for i in range(self.n):
                    ok, im = cap.read()
                    if not ok:
                        raise ToolError("Incomplete decode.")
                    im = cv.resize(im, (64, 36), interpolation=cv.INTER_AREA)
                    if i:
                        scores.append(float(cv.absdiff(im, prev).mean()))
                    prev = im
            finally:
                cap.release()
            cuts = sorted(
                int(i) + 1
                for i in np.argsort(scores)[-5:]
                if scores[i] > max(25, 5 * np.median(scores))
            )
            return dict(
                possible_cuts=[round(i / self.n, 5) for i in cuts], frames=cuts
            ), {
                f"Possible transition {k}": v
                for k, v in zip(cuts, frames(self.src, cuts))
            }
        if name in ("isolate_region", "exclude_region"):
            return self.setup(name, a)
        if name == "inspect_spatial_map":
            from .spatial_recovery import recover

            self.spatial_rows = {}
            info, views = recover(self.root, self.checkpoint)
            self.spatial_rows = {
                c["id"]: c
                for c in info["anchors"]
                if c["end"] - c["start"] >= round(self.meta["fps"])
            }
            self.data["spatial"] = info
            return info, views
        if name == "try_spatial_anchor":
            from .spatial_recovery import seed

            c = self.spatial_rows.pop(a["anchor"], None)
            if not c:
                raise ToolError("Use a remaining verified map ID.")
            track = seed(self.root / "spatial", c)
            return self.propose(
                dict(
                    start=c["start"] / self.n,
                    end=c["end"] / self.n,
                    position="any",
                    size="smaller",
                    strategy="local",
                ),
                track,
            )
        if name == "initialize_wall_plane":
            from .local_planes import search

            self.checkpoint("Separating physical wall planes")
            best, logs, views = search(self.root, self.box, self.meta, self.checkpoint)
            self.plane_runs.add(self.box)
            self.pending_plane = False
            self.data["plane_trials"] = logs
            self.checkpoint("Independent checks complete")
            save(self.root / "plane-trials.json", logs)
            if best is None:
                self.error = "Independent wall tracking found no safe seed."
                return dict(
                    status=self.error, trials=len(logs), evidence=logs[:10]
                ), views
            _, (start, end), track, row = best
            result, pics = self.propose(
                dict(
                    start=start / self.n,
                    end=end / self.n,
                    position="any",
                    size="smaller",
                    strategy="local",
                ),
                track,
            )
            result["independent"] = row
            result["next"] = (
                "Inspect the seed, use relocalize_wall outside the verified interval and verify any recovered views."
            )
            return result, pics
        if name == "inspect_motion":
            return world.motion(self.src, self.box, self.n), {"Camera": self.overview()}
        if name == "select_reference":
            return self.propose(a)
        if name == "inspect_readability":
            return world.readability(self.dest)
        if name == "inspect_persistent_anchor":
            return self.stats["anchor"], {
                "Anchor plane": cv.imread(str(self.dest / "anchor-wall.png"))
            }
        if name == "relocalize_wall":
            (self.dest / "world-attempt").touch()
            s = world.extend(
                self.root, self.dest, self.box, self.span, self.meta, self.checkpoint
            )
            self.stats["anchor"] = s
            if not s["recovered"]:
                raise ToolError("No verified return. Keep seed only.")
            self.extended = self.current
            self.reviewed = False
            return s, {}
        if name == "verify_recovery":
            ids = [v["frame"] for v in self.stats["anchor"]["recovered"][:5]]
            return self.stats["anchor"], {
                f"Return {i}": im
                for i, im in zip(ids, frames(self.dest / "world" / engine.RESULT, ids))
            }
        if name == "inspect_anchors":
            from .agent_anchors import inspect

            return inspect(self.src, self.box, self.last_span or (0, self.n))
        if name in ("detect_walls", "inspect_segmentation"):
            return self.segment()
        if name == "inspect_depth":
            from adfusion.geometry import infer

            x, y, r, t = self.box
            depth, _ = infer(
                frames(self.src, [self.span[0] if self.current else 0])[0][y:t, x:r]
            )
            color = cv.applyColorMap(
                cv.normalize(depth.mean(0), None, 0, 255, cv.NORM_MINMAX, cv.CV_8U),
                cv.COLORMAP_VIRIDIS,
            )
            return dict(units="relative inverse depth only"), {"Regional depth": color}
        if name in ("propose_placement", "refine_placement"):
            return self.propose(a)
        if name in ("solve_geometry", "track_surface", "inspect_occlusion"):
            if not self.current:
                return self.propose(
                    dict(start=0, end=1, position="any", size="natural")
                )
            out = {
                "solve_geometry": ("geometry", "projection", "adjusted", "first_quad"),
                "track_surface": ("tracking", "rms_px", "corners_p95_px"),
                "inspect_occlusion": ("mean_occlusion", "peak_occlusion", "peak_frame"),
            }[name]
            return {k: self.stats[k] for k in out}, self.diagnostics()
        if name == "inspect_failure":
            return dict(
                error=self.error,
                attempts=len(self.attempts),
                remedy="Inspect anchors, expand within the true camera or change reference for registration. Change wall position or size for placement.",
            ), self.diagnostics() or {"Layout": self.overview()}
        if name == "inspect_planes":
            return physical_review.planes(self.dest)
        if name == "inspect_temporal":
            t = self.stats["temporal"]
            focus = {
                "appearance": t["peak_change_frame"],
                "motion": t["peak_accel_frame"],
                "occlusion": self.stats["peak_frame"],
            }[a["focus"]]
            return dict(
                metrics=t, focus_frame=focus, units="local frames, px, luma 0–255"
            ), physical_review.sheet(self.dest, focus)
        if name == "render_preview":
            pics = engine.preview(self.root, self.dest, self.box, self.span, self.stats)
            t = self.stats["temporal"]
            pics = dict(list(pics.items())[:3])
            pics.update(physical_review.sheet(self.dest, t["peak_accel_frame"]))
            return dict(
                candidate=self.current,
                frames=self.span,
                sheets="Last three images: same fixed window original then edit, then rectified edit, consecutive local frames.",
                metrics=t,
                order="Original top or left, proposed edit below or right",
                verify="Check placement before final.",
            ), pics
        if name == "render_final":
            if not self.current or not self.reviewed or self.current != a["candidate"]:
                raise ToolError("Review the current candidate before release.")
            if self.extended == self.current:
                engine.finish(
                    self.root, self.dest / "world", self.box, (0, self.n), self.meta
                )
            else:
                engine.finish(self.root, self.dest, self.box, self.span, self.meta)
            self.data.update(state="done", published=self.current)
            return dict(
                candidate=self.current,
                verified="Full layout, frame count, timing and audio checked.",
            ), {}
        if name == "decline":
            self.data.update(state="rejected", reason=a["reason"])
            return dict(reason=a["reason"]), {}
        raise ToolError("Unavailable action.")

    def step(self, name, args):
        check(name, args)
        if name not in self.options():
            raise ToolError("Inspect and select a physical region or preview first.")
        if name == "isolate_region" and self.region == rectangle(args, self.w, self.h):
            raise ToolError(
                "Camera already active. Use a new region or propose a placement."
            )
        sig = json.dumps(
            [
                name,
                args,
                self.data.get("region"),
                self.holes,
                self.current,
                self.extended,
                self.last_span
                if name in ("inspect_anchors", "inspect_failure")
                else None,
            ],
            sort_keys=True,
        )
        if sig in self.seen:
            raise ToolError("Repeated action blocked. Try another region or tool.")
        self.seen.add(sig)
        self.checkpoint(name)
        result, pics = self.invoke(name, args)
        refs = self.pictures(pics)
        if name == "verify_recovery" and refs:
            self.verified = self.current
        if name == "inspect_planes":
            if len(refs) < 5:
                raise ToolError("Missing geometry evidence.")
            self.plane_review = self.current
        if name == "render_preview":
            if len(refs) != 6 and self.n >= 8:
                raise ToolError("Incomplete stability evidence.")
            if not refs:
                raise ToolError("Missing preview evidence.")
            self.reviewed = True
        return dict(tool=name, args=args, result=result, images=refs)

    def loop(self):
        self.checkpoint()
        seed = self.step("get_keyframes", dict(start=0, end=1))
        seed["origin"] = "automatic observation"
        self.data["steps"].append(seed)
        stalls = 0
        for turn in range(self.data["limit"]):
            if self.data["state"] != "running":
                break
            if stalls >= 3:
                raise Unavailable(
                    "Three unsuccessful actions in a row. Inspect the trace."
                )
            self.checkpoint(self.data["model"] + " · choosing action " + str(turn + 1))
            last = self.data["steps"][-1]
            state = dict(
                metadata=self.meta,
                independent_recovery_required=self.pending_plane,
                remaining=self.data["limit"] - turn,
                region=self.data.get("region"),
                camera_pixels=self.data.get("camera"),
                excluded=self.data["excluded"],
                candidate=self.current,
                reviewed=self.reviewed,
                attempts=len(self.attempts),
                history=[r["tool"] for r in self.data["steps"]],
                tried=[
                    {
                        "region": r["region"],
                        "camera": r["camera"],
                        "plan": r["plan"],
                        "stage": r.get("stage"),
                        "frames": r["frames"],
                        "failure": r.get("failure", "")[:130],
                    }
                    for r in self.data["attempts"]
                ],
                last=last,
                latest_failure=self.error,
            )
            if getattr(self, "spatial_rows", None):
                state["untried_spatial_intervals"] = {
                    k: [v["start"], v["end"]] for k, v in self.spatial_rows.items()
                }
            if self.current:
                state["validated"] = {
                    k: v
                    for k, v in self.stats.items()
                    if k not in ("wall_selection", "temporal")
                }
                state["extended"] = self.current == self.extended
                state["recovery_seen"] = self.current == self.verified
                state["planes_inspected"] = self.plane_review == self.current
            name = "invalid_action"
            args = {}
            try:
                allowed = self.options()
                photos = self.images
                if not photos:
                    photos = [self.overview()]
                    state["extra_image"] = (
                        "Original layout with the current region marked when selected"
                    )
                name, raw = self.api.decide(state, photos, allowed, self.checkpoint)
                check(name, raw)
                args = raw
                self.data["pending"] = dict(tool=name, args=args)
                t = time.monotonic()
                record = self.step(name, args)
                record["seconds"] = round(time.monotonic() - t, 3)
                stalls = 0
            except (ValueError, sp.SubprocessError, cv.error) as exc:
                stalls += 1
                self.error = (
                    str(exc)[:460]
                    if isinstance(exc, ValueError)
                    else "Video tool failed. Try another camera or interval."
                )
                record = dict(
                    tool=name,
                    args=args,
                    error=self.error,
                    images=self.pictures(self.diagnostics() if self.region else {}),
                )
            self.data.pop("pending", None)
            self.data["steps"].append(record)
            self.checkpoint()
        if self.data["state"] == "running":
            raise Unavailable(
                "Action budget exhausted without approval. No video released."
            )


def run(root):
    config = read(root / "agent-config.json")
    if config.get("authorized") is not True:
        raise PermissionError("Cloud consent required.")
    director = Director(
        root,
        config["limit"],
        config.get("paid", False),
        config.get("cap", 0),
    )
    try:
        director.spatial = config.get("spatial") is True
        director.loop()
    except Unavailable as exc:
        director.data.update(state="failed", reason=str(exc))
    except Exception as exc:
        director.data.update(
            state="failed",
            reason="Director stopped safely during "
            + director.data["current"]
            + " ("
            + type(exc).__name__
            + ").",
        )
    director.checkpoint("Finished")
    result = dict(director.receipt) if director.data["state"] == "done" else {}
    result.update(
        state=director.data["state"],
        reason=director.data.get("reason"),
        seconds=director.data["seconds"],
    )
    save(root / "agent-result.json", result)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    if folder.parent != (HERE / ".runs").resolve() or len(folder.name) != 32:
        raise ValueError("Invalid job")
    run(folder)
