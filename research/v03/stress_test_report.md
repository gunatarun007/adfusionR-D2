# AdFusion R&D V0.3 | Stress test

**Keep this branch local.** All four net improvements came from development data. V0.3 still missed two of the three eligible held-out shots. Subpixel tracking on the accepted subset says little about how often the system will find a wall.

[Sources and terms](credits.md) · [Manifest](benchmark_manifest.json) · [60 run records](benchmark_results.csv) · [Comparison](baseline_vs_v03.json) · [Review notes](reviews.json)

## Decision quality

| Split | Eligible success V0.2 → V0.3 | Correct declines V0.2 → V0.3 | Correct decisions V0.2 → V0.3 |
|---|---|---|---|
| Development | 2/4 → 3/4 | 11/14 → 14/14 | 13/18 → 17/18 |
| Held out | 1/3 → 1/3 | 9/9 → 9/9 | 10/12 → 10/12 |
| Combined | 3/7 → 4/7 | 20/23 → 23/23 | 23/30 → 27/30 |

The 80% target requires at least 6 of these 7. Observed eligible success rose from 42.9% to 57.1%. V0.2 rendered six clips of which three were valid. All four V0.3 renders passed review. Correct declines rose from 87.0% to 100% on this sample. A reject-everything policy would already score 23/30 correct. The sample is too small and too heavily weighted toward unsuitable clips for a deployment estimate.

| Category · five each | Eligible success V0.2 → V0.3 | All rejected V0.2 → V0.3 | Correctly rejected among unsuitable V0.2 → V0.3 |
|---|---|---|---|
| Talking heads | 2/4 → 2/4 | 40% → 60% | 0/1 → 1/1 |
| Fitness | 0/1 → 0/1 | 100% → 100% | 4/4 → 4/4 |
| Vlogs | no eligible clips | 80% → 100% | 4/5 → 5/5 |
| Sports | 1/1 → 1/1 | 80% → 80% | 4/4 → 4/4 |
| Kitchen | 0/1 → 1/1 | 100% → 80% | 4/4 → 4/4 |
| Street | no eligible clips | 80% → 100% | 4/5 → 5/5 |

## Protocol and limits

I reviewed original samples for an exposed physical wall large enough for a small portrait print, persisting through the shot with temporary occlusion allowed. Eligibility is a single reviewer's judgment at scene level. No annotated locations, masks or thresholds entered placement. P04 was judged eligible for the available wall space and the renderer chose the left side. The manifest records the pre-run assessment. The accuracy measure is scene-level decision agreement. There are no dense surface labels.

Thirty separate real Commons files, five per group, were trimmed to about ten seconds each. Source heights include 19 at 1080 and one at 2160. Both runs use the same 960 × 540 inputs at excerpt cadence. Results do not establish 1080p performance. Travel and POV tours supplement selfie vlogs. Some excerpts include intentional cuts as rejection tests. Commons file metadata provided the authors and reuse terms. Retain credits and the applicable license with derivatives. No personal releases, trademark clearance or endorsements were obtained.

IDs 01–03 per group were development, 04–05 held out. The untouched baseline 1b575e9747a488bd1cf52d750f53e82756f134c7 ran on all 30 first. Held-out source review was needed for selection and labeling. Held-out results were reserved until the engine freeze at 8403744bb1762dfcde070cd966f5754c66197896. This is a clip split. Related creators and venues recur, including S01 in the earlier demo's gym. No tuning followed evaluation. Use fresh creators and locations before another generalization claim.

## Accepted V0.3 shots

Pixel units at benchmark resolution. Inliers and consensus are medians. Visibility is mean unmasked print area. The last column gives subjective visual plausibility out of ten, considering geometry, light, sharpness and foreground.

| Clip | Reprojection median / P95 | Inliers / consensus | Local P95 / max | Jitter | Visibility / peak hidden | FPS | Rating |
|---|---|---|---|---|---|---|---|
| P03 signing | 0.195 / 0.415 | 318 / 93.5% | unavailable | — | 100% / 0% | 23.51 | 8 |
| P04 mural | 0.041 / 0.053 | 550 / 100% | 0.042 / 0.044 | 0.00035 | 100% / 0% | 37.71 | 7 |
| S01 pan | 0.293 / 0.393 | 274 / 98.8% | 0.356 / 1.183 | 0.127 | 99.84% / 11.01% | 30.90 | 8 |
| K03 kitchen | 0.215 / 0.434 | 325 / 81.0% | 0.157 / 0.348 | 0.012 | 89.71% / 78.71% | 36.75 | 7 |

All four took the direct projective path. On the three shared successes, reprojection was unchanged. S01 local P95 improved slightly from 0.365 while maximum residual increased from 1.143. The median reprojection target below 1.5 passed on 4/4. Local P95 below 2 passed on 3/3 measurable shots. These are proxies. Reprojection summarizes per-frame RMS among accepted feature matches. Local deviation is the length of the median residual of reference-to-frame optical flow near the poster, initialized from the predicted geometry. This shares assumptions with the tracker. Require five points, 60% agreement and 70% frame coverage. P03 had only 77/250 supported frames. Jitter measures median adjacent change in that residual. Absolute physical drift remains unknown.

Sampled frames and temporal crops showed no persistent slip, obvious flicker, major foreground overwrite or unexpected disappearance in accepted V0.3 footage. The S01 poster traveled 488 px horizontally and 83 px vertically. Motion softens ball and finger edges around 8 s. K03 retains warm wall color and shows hair and clothing crossing near the end. P03 and P04 have no overlap and the small text limits readability. Review cannot exclude brief boundary artifacts. No independent photometric ground truth was available.

[Manual points](occlusion_points.csv) matched the red mask preview at 16/16 S01 and 18/18 K03 locations, including 17 foreground points total. This was a non-blind post-render check across six frames, biased toward clear interiors. Dense occlusion accuracy, fine hair recall and per-pixel IoU remain unknown. The renderer also reported zero changes to fully protected channels before encoding. That tests compositing against its own mask.

## What failed and what changed

- V0.2 mistook flags (P02) and sky (V02 and O02) for walls. O02 had just 0.167 px median reprojection error. Geometry alone cannot identify a surface. V0.3 excludes blue, saturated or extreme-brightness regions, expands Lab color boundaries and screens fragmented candidates. All three now decline. Legitimate painted walls can also be lost.
- K03 passed with a smaller supported print on a rear panel. The additional size range requires structural line evidence. Requiring visibility through the shot still rejects F04's narrow angled strip near blinds. Relaxing that requirement risks stamping the blinds.
- P01 and P05 have ample wall but little stationary detail. Both lost spatial consensus and failed patch verification. A moving speaker can dominate apparent camera motion. Stronger texture-free camera-lock evidence is needed before permitting a static fallback.
- The existing direct reference flow, forward/backward filtering, RANSAC and SIFT recovery avoid chaining transforms. V0.3 bounds shear and projective scale, retries full-frame similarity for unstable perspective and tests normalized patch correlation when registration fails. Strong translation and multiple depths still violate that model. More keyframes might extend coverage but need explicit cross-checks against drift.
- Bounded, temporally smoothed color residuals adapt the background and print gain. Existing motion blur and foreground differencing remain. Heavy temporal matte smoothing risks trailing fingers. Dark scenes, moving shadows and reflective materials remain unresolved.

## Coverage and controls

Static and mild motion are represented by P03/P04 and K03. S01 tests a gym pan. F03 and O01 tilt, V03/V04 have oblique surfaces, translation, strong parallax and sudden turns, S02/S04 lose walls, and S05 includes partial masonry. V02 and K01/K05 include reflections. V05 and K04 have low light or exposure changes. O03 has moving shadows. F01–F05, S02–S05 and street groups cover stretching, dance, jumping, running and crowds. Those declined scenes exercise rejection only. Accepted results do not validate brick placement, extreme perspective, clipped posters, dense multi-person crossings or severe illumination changes.

- [Known motion](control_metrics.json) on separate V0.1 footage uses programmed roll, zoom in/out and two-axis shake. Five probe positions gave V0.2 median/P95/max errors of 1.238/16.080/58.968 px and robust 0.254/0.460/3.086 px with six recovery frames. This isolates registration under imposed motion. It cannot simulate genuine depth change.
- [One-minute control](endurance_metrics.json) repeats S01 forward and reversed three times, muted and re-encoded. Full-frame similarity gave 0.618 px median fit RMS. Worst corresponding corner difference between cycles was 2.255 px despite just 0.009 px final-to-first difference. This tests recurrence over 1,500 frames. A continuous minute of unique footage remains untested.
- Forced flow loss recovered through SIFT in a unit test. Complete temporary cover and reappearance passed a controlled test. Real accepted shots only establish partial obstruction.

## Runtime and reproducibility

Windows CPU, OpenCV with three worker threads for benchmark runs. V0.2 took 126.51 engine seconds and peaked at 266.34 MB. V0.3 took 127.00 seconds and peaked at 269.41 MB. The four V0.3 renders processed 1,400 frames in 43.01 s, or 32.55 FPS combined. Times include engine exports, exclude preparation, diagnostic generation for rejects and offline checks. Peak Python working set excludes FFmpeg subprocesses. Early stops have a decision time and no full-render FPS. Blank CSV entries indicate missing or inapplicable measurements. External API spend was $0.

All 60 records passed FFmpeg decoding and frame-count/rate checks. AAC packet hashes matched the prepared excerpts in all 54 runs with audio. Three sources lacked audio. Excerpt preparation may transcode the source audio. Both review reels are intentionally silent. Rejection previews show separate flow and smooth-area diagnostics, without a fitted poster or foreground matte.

All 11 tests passed and [12 previous demo videos](regression.json) matched their original hashes. Ruff lint and formatting passed. The README gives replay commands. Source and excerpt hashes pin the inputs. A fresh online rebuild of the entire dataset was not repeated.

## Next experiment

Collect fresh long takes with trackable and feature-poor walls, full crossings and measured plane corners. Keep entire locations and creators disjoint. Compare a verified static-camera route and local plane tracking separately. For semantic rejection, [SegFormer B0 ADE](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/tree/main) is a candidate for sparse 512 × 512 keyframe inference. Budget roughly 15 MB for FP32 weights plus runtime, features and logits (a full-resolution 150-class float score map alone is about 150 MiB). Measure CPU latency and memory and check model licensing before use. No model was downloaded or benchmarked. Semantics alone cannot recover missing motion evidence.
