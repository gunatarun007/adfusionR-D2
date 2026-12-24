"""Combine review annotations with machine results only after rendering."""

import csv
import json
import sys
from pathlib import Path


def calc(rows):
    def group(r):
        eligible = [a for a in r if a["eligible"]]
        positive = sum(a["success"] for a in eligible)
        negative = sum(not a["eligible"] and not a["rendered"] for a in r)
        return {
            "clips": len(r),
            "eligible": len(eligible),
            "success": positive,
            "rendered": sum(a["rendered"] for a in r),
            "rejected": sum(not a["rendered"] for a in r),
            "correct_rejections": negative,
            "correct": positive + negative,
            "eligible_success_rate": positive / len(eligible) if eligible else None,
            "seconds": round(sum(a["engine_seconds"] for a in r), 3),
            "peak_python_MB": max((a["peak_python_MB"] for a in r), default=None),
        }

    result = {
        k: group([a for a in rows if a["split"] == k])
        for k in ("development", "heldout")
    }
    result["all"] = group(rows)
    result["categories"] = {
        k: group([a for a in rows if a["category"] == k])
        for k in sorted({a["category"] for a in rows})
    }
    return result


def main(root):
    items = json.loads((root / "benchmark_manifest.json").read_text(encoding="utf8"))
    reviews = json.loads((root / "reviews.json").read_text(encoding="utf-8-sig"))
    scores = json.loads((root / "point_scores.json").read_text())
    combined = []
    summary = {}
    credits = []
    links = []
    for version in ("v02", "v03"):
        rows = []
        for item in items:
            key = item["id"]
            path = root / version / key
            data = json.loads((path / "metrics.json").read_text())
            note = reviews[version].get(key)
            if data["rendered"] and not note:
                raise ValueError("Missing review " + version + " " + key)
            success = bool(
                item["eligible"]
                and data["rendered"]
                and note[0]
                and data["frame_match"]
                and data["audio_preserved"] is not False
            )
            data.update(
                success=success,
                eligible=item["eligible"],
                split=item["split"],
                category=item["category"],
                id=key,
                surface_review=note[1]
                if note
                else "miss"
                if item["eligible"]
                else "correct rejection",
                realism_10=note[2] if note else None,
                occlusion_review=note[3] if note else None,
                sparse_point_agreement=scores[key]["correct"] / scores[key]["N"]
                if version == "v03" and key in scores
                else None,
                occlusion_sample_n=scores[key]["N"]
                if version == "v03" and key in scores
                else None,
                review=note[4] if note else data["reason"],
                manual_intervention="source selection and trim only",
            )
            if not success:
                (path / "failure.md").write_text(
                    f"# {key} · {version}\n\n{item['assessment']}\n\n{data['review']}\n",
                    encoding="utf8",
                )
            (path / "metrics.json").write_text(
                json.dumps(data, indent=2), encoding="utf8"
            )
            rows.append(data)
            if version == "v03":
                if key == "P02":
                    item["terms"] = item["page"]
                credits.append(
                    f"- **{key}** [{item['title']}]({item['page']}) by {item['author']} · [{item['license']}]({item['terms']}) · from {item['start']} s"
                )
                files = [
                    root / "originals" / (key + ".mp4"),
                    *sorted(path.glob("*.mp4")),
                    path / "metrics.json",
                    *path.glob("failure.md"),
                    *sorted((root / "v02" / key).glob("*.mp4")),
                    root / "v02" / key / "metrics.json",
                    *(root / "v02" / key).glob("failure.md"),
                ]
                links.append(
                    " | ".join(
                        [key]
                        + [
                            f"[{f.parent.name if f.parent.name == 'originals' else f.parent.parent.name} {f.stem}]({f.relative_to(root).as_posix()})"
                            for f in files
                        ]
                    )
                )
        combined += rows
        summary[version] = calc(rows)
    fields = [
        "edition",
        "id",
        "split",
        "category",
        "eligible",
        "rendered",
        "success",
        "reason",
        "surface_review",
        "median_reproj_px",
        "p95_reproj_px",
        "median_inliers",
        "median_consensus",
        "max_local_drift_px",
        "local_p95_px",
        "jitter_px",
        "local_measurement_frames",
        "visibility_pct",
        "peak_occlusion_pct",
        "sparse_point_agreement",
        "occlusion_sample_n",
        "occlusion_review",
        "engine_seconds",
        "processing_fps",
        "peak_python_MB",
        "audio_preserved",
        "decoded",
        "frame_match",
        "api_usd",
        "realism_10",
        "manual_intervention",
        "review",
    ]
    with (root / "benchmark_results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)
    (root / "baseline_vs_v03.json").write_text(json.dumps(summary, indent=2))
    (root / "credits.md").write_text(
        "# Footage credits\n\nAll sources were trimmed and transcoded. Modified versions add a fictional poster and/or diagnostic graphics and comparisons. Retain the linked attribution, license and change notice. Adapted clips use the corresponding source license, with public domain material identified separately. No endorsement is implied.\n\n"
        + "\n".join(credits),
        encoding="utf8",
    )
    (root / "index.md").write_text(
        "# V0.3 video index\n\n[Credits and reuse](credits.md) · [Report](stress_test_report.md) · [CSV](benchmark_results.csv)\n\n[Showcase](adfusion_v03_showcase.mp4) · [Failure reel](adfusion_v03_failure_reel.mp4)\n\nFor V0.3 rejections the comparison shows input and a diagnostic smooth-area mask. No ad is inserted.\n\n"
        + "\n\n".join(links)
        + "\n\n## Separate controls\n\nS01 by Splash tv, CC BY-SA 4.0. Reversed, repeated, muted and composited. [Attribution](credits.md)\n\n"
        + " | ".join(
            f"[{f.stem}](endurance/{f.name})"
            for f in sorted((root / "endurance").glob("*.mp4"))
        )
        + (
            "\n\n[V0.1 motion control](transform.mp4) · Added zoom, rotation and shake. [Attribution](control_credits.md)"
            if (root / "transform.mp4").exists()
            else ""
        ),
        encoding="utf8",
    )
    print(summary["v03"]["all"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
