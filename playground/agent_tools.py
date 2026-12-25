"""Bounded action vocabulary. Model arguments never include paths or code."""

import math


def choice(*values):
    return {"type": "string", "enum": list(values)}


UNIT = {"type": "number", "minimum": 0, "maximum": 1}
BOX = dict(x0=UNIT, y0=UNIT, x1=UNIT, y1=UNIT)
TIME = dict(start=UNIT, end=UNIT)
PLAN = dict(
    **TIME,
    position=choice("any", "left", "center", "right", "upper", "lower"),
    size=choice("natural", "smaller"),
)
SPECS = {
    "inspect_spatial_map": (
        "After 2D failure, inspect 3D poses, point cloud, candidate wall normals, reprojection errors and provisional previews. Investigate supported surfaces and intervals before declining.",
        {},
    ),
    "try_spatial_anchor": (
        "Request strict independent wall validation for one returned spatial ID. Try alternative viable IDs on failure before declining. No changes to physical location.",
        dict(anchor=choice("S1", "S2", "S3")),
    ),
    "inspect_video": ("Inspect verified stream metadata and duration.", {}),
    "get_frame": ("View a frame at a normalized time.", dict(time=UNIT)),
    "get_keyframes": ("Sample keyframes over a normalized time interval.", TIME),
    "detect_scene_boundaries": (
        "Find likely transitions by visual differences. Returns normalized times.",
        {},
    ),
    "isolate_region": (
        "Select a physical camera rectangle in full-frame coordinates before tracking. Use full frame for one continuous camera.",
        dict(
            **BOX,
            layout=choice("camera", "split screen", "inset", "letterboxed", "overlay"),
            foreground=choice("person", "objects", "both", "clear", "uncertain"),
        ),
    ),
    "exclude_region": (
        "Exclude a fixed full-frame rectangle from detection, tracking and rendering.",
        dict(
            **BOX,
            kind=choice(
                "slides", "overlay", "letterbox", "inset", "foreground", "other"
            ),
        ),
    ),
    "inspect_anchors": (
        "Inspect camera-wide feature distribution, people masks and sampled static-motion evidence before or after a failure.",
        {},
    ),
    "detect_walls": ("Run the release semantic wall model in the selected camera.", {}),
    "inspect_segmentation": ("Inspect regional wall and object labels.", {}),
    "inspect_depth": ("Estimate local relative depth on the current reference.", {}),
    "solve_geometry": (
        "Solve release geometry on the current region or inspect the existing solution.",
        {},
    ),
    "propose_placement": (
        "Request a validated draft for a normalized interval. Position and size constrain only poster search. Tracking always spans the isolated physical camera. Prefer smaller for tight spaces.",
        PLAN,
    ),
    "track_surface": (
        "Run or inspect the release tracker and its supporting landmarks.",
        {},
    ),
    "inspect_occlusion": (
        "Inspect the peak foreground mask and coverage of a validated draft.",
        {},
    ),
    "initialize_wall_plane": (
        "Independently separate wall planes and test adjacent motion, held-out points and drift. Validate the strongest local seed without global registration.",
        {},
    ),
    "inspect_motion": (
        "Sample adjacent and distant motion, blur proxy and planar consensus.",
        {},
    ),
    "select_reference": (
        "Validate a short stable seed starting at a chosen reference time. Use relocalize_wall next to search outside this interval.",
        PLAN,
    ),
    "inspect_persistent_anchor": (
        "Inspect surface identity, keyframes, confidence and returns.",
        {},
    ),
    "inspect_readability": ("Compare print to artwork and wall at native scale.", {}),
    "relocalize_wall": (
        "Extend seed using wall-only descriptor matches and sequential tracking. Hidden on loss. Verify before approval.",
        {},
    ),
    "verify_recovery": ("Check recovered views and match error before approval.", {}),
    "inspect_planes": (
        "Inspect depth fits, alternative wall normals, calibration assumptions, projection and grid. Required on low confidence before preview.",
        {},
    ),
    "inspect_temporal": (
        "Inspect eight consecutive stills at the worst motion, clear pixel change or peak foreground. Includes fixed and stabilized views, not video.",
        dict(focus=choice("motion", "appearance", "occlusion")),
    ),
    "render_preview": (
        "Inspect original versus edited layout and a consecutive-frame contact sheet. Required before approval.",
        {},
    ),
    "inspect_failure": ("Examine the last failed check and diagnostic evidence.", {}),
    "refine_placement": (
        "Change the search window, framing or time interval for another validated attempt.",
        dict(
            **PLAN,
            reference=choice("first", "middle", "last"),
            lighting=choice("natural", "lift"),
        ),
    ),
    "render_final": (
        "Approve the reviewed candidate only after checking support, perspective, motion and occlusion.",
        dict(
            candidate={"type": "string", "enum": ["C1", "C2", "C3"]},
            verified=choice("physical wall and stable preview"),
        ),
    ),
    "decline": (
        "Finish without placement if there is no safe opportunity.",
        dict(
            reason=choice(
                "no physical wall",
                "slides or graphics",
                "foreground interference",
                "unstable tracking",
                "uncertain perspective",
                "insufficient evidence",
                "preview mismatch",
            )
        ),
    ),
}


DEFECT = choice(
    "wall alignment",
    "drift or flicker",
    "foreground leakage",
    "readability",
    "placement or size",
    "uncertain evidence",
)
for name, description in {
    "refine_wall_geometry": "Re-solve geometry using a different reference or wall. Never set angles.",
    "adjust_ad_placement": "Revalidate a new wall window, size or interval.",
    "tune_appearance": "Revalidate lighting natural or lift. Change reference or interval for temporal or mask defects.",
    "switch_candidate": "Try another wall or interval via validated search.",
}.items():
    SPECS[name] = (description, dict(**SPECS["refine_placement"][1], defect=DEFECT))
for name, description in {
    "render_proof_10s": "Render mandatory representative proof and inspect its decoded frames, masks and grid.",
    "inspect_proof": "Reopen the active proof evidence.",
    "check_wall_alignment": "Inspect wall normals, grid, alternative fits and exterior motion residuals.",
    "inspect_temporal_defects": "Inspect consecutive proof frames at peak defect.",
}.items():
    SPECS[name] = (description, {})
SPECS["compare_attempts"] = (
    "Compare active proof with another recorded proof. Select the stronger candidate to restore and review.",
    dict(candidate=choice("C1", "C2", "C3")),
)
SPECS["verify_full_render"] = (
    "Approve proof based on supplied stills and metrics, then export and verify every frame locally.",
    dict(
        candidate=choice("C1", "C2", "C3"),
        reason=choice(
            "grid and surrounding motion agree",
            "stable crops and consistent wall perspective",
            "reviewed occlusion and verified return",
        ),
    ),
)
SPECS["render_preview"] = SPECS["render_proof_10s"]


SPECS["inspect_flicker"] = (
    "Inspect decoded brightness, edge, chroma, opacity, mask and drift anomalies. Sheet columns: source, edit, stabilized edit, tracking, mask.",
    {},
)


SPECS["inspect_surfaces"] = (
    "Inspect source context, persistent planar surface hypotheses, supported boundaries and mirrored relative-depth fits. Segmentation does not establish physical identity.",
    {},
)
SPECS["reject_unsuitable"] = (
    "Reject only with a concrete visible disqualifier covering all possible surfaces, citing a supplied source frame. Color or absent texture is never evidence.",
    dict(
        evidence=choice(
            "only slide or digital interface",
            "visible virtual background artifacts",
            "curved or folding fabric",
            "only displays or horizontal objects",
            "permanent obstructions across all surfaces",
            "no visible background behind foreground",
        ),
        frame=UNIT,
    ),
)
SPECS["inspect_registration"] = (
    "Read direct source pairs, failure counts, independent stationary agreement and longest observed span for this proof.",
    {},
)


class ToolError(ValueError):
    pass


def schema(name):
    desc, props = SPECS[name]
    return dict(
        type="function",
        function=dict(
            name=name,
            description=desc,
            strict=True,
            parameters=dict(
                type="object",
                properties=props,
                required=list(props),
                additionalProperties=False,
            ),
        ),
    )


def check(name, args):
    if type(name) != str or name not in SPECS or type(args) != dict:
        raise ToolError("Unknown tool or argument format.")
    props = SPECS[name][1]
    if args.keys() != props.keys():
        raise ToolError("Use exactly the listed fields.")
    for k, v in args.items():
        spec = props[k]
        if spec["type"] == "number":
            if type(v) not in (int, float) or not 0 <= v <= 1 or not math.isfinite(v):
                raise ToolError(k + " must be a fraction from 0 to 1.")
        elif type(v) != str or v not in spec["enum"]:
            raise ToolError("Invalid " + k + " option.")
    for a, b in (("start", "end"), ("x0", "x1"), ("y0", "y1")):
        if a in args and args[a] >= args[b]:
            raise ToolError("Provide increasing bounds.")


def rectangle(a, w, h, exclude=False):
    # Include touched chroma cells in exclusions, omit incomplete cells from camera regions.
    lo, hi = (math.floor, math.ceil) if exclude else (math.ceil, math.floor)
    return (
        2 * lo(w * a["x0"] / 2),
        2 * lo(h * a["y0"] / 2),
        2 * hi(w * a["x1"] / 2),
        2 * hi(h * a["y1"] / 2),
    )


def safe_area(region, holes, position="any", size="natural"):
    """Conservative rectangular camera support. Never introduce artificial mask edges."""
    rects = [region]
    for a, b, c, d in holes:
        nxt = set()
        for x, y, r, t in rects:
            if a >= r or b >= t or c <= x or d <= y:
                nxt.add((x, y, r, t))
                continue
            for box in ((x, y, a, t), (c, y, r, t), (x, y, r, b), (x, d, r, t)):
                if box[2] - box[0] >= 160 and box[3] - box[1] >= 160:
                    nxt.add(box)
        rects = sorted(nxt)
    if not rects:
        raise ToolError("Exclusions leave no camera rectangle. Select another region.")
    x, y, r, t = region
    fx, fy = {
        "left": (0.2, 0.5),
        "right": (0.8, 0.5),
        "upper": (0.5, 0.2),
        "lower": (0.5, 0.8),
    }.get(position, (0.5, 0.5))
    cx, cy = x + (r - x) * fx, y + (t - y) * fy

    def rank(q):
        l, u, v, b = q
        return (position != "any" and l <= cx < v and u <= cy < b, (v - l) * (b - u))

    x, y, r, t = max(rects, key=rank)
    if min(r - x, t - y) < 160:
        raise ToolError("Widen the camera to at least 160 pixels per dimension.")

    def focus(a, b, f, narrow):
        frac = 0.65 if size == "smaller" else (0.8 if narrow else 1)
        n = max(160, 2 * round((b - a) * frac / 2))
        start = a + 2 * round((b - a - n) * f / 2)
        return start, start + n

    x, r = focus(
        x,
        r,
        0 if fx < 0.5 else 1 if fx > 0.5 else 0.5,
        position in ("left", "center", "right"),
    )
    y, t = focus(
        y,
        t,
        0 if fy < 0.5 else 1 if fy > 0.5 else 0.5,
        position in ("upper", "center", "lower"),
    )
    return x, y, r, t
