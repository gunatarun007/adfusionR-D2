# AdFusion Stable + Luna

[Autonomous Luna director and verification](AUTONOMOUS_LUNA.md)

Local Windows research software for inserting one opaque poster into a short, continuous shot of a wall. The Research Playground combines automatic placement, camera tracking, foreground occlusion and perspective estimation. Review every render. This is experimental software.

**Research use only.** The wall model carries [NVIDIA restrictions](licenses/SegFormer.txt). Review [model licenses and third-party credits](THIRD_PARTY.md) before setup. Stable mode keeps media and inference local. [Optional Luna review](WALL_LUNA.md) sends authorized stills and measurements to Experiential Labs. It requires a local API key for review or autonomous direction. Check Allow Paid Inference and the per-video spending cap before authorizing uploads. Disable paid inference for the free route.

## Install and launch

Use Windows x64, PowerShell, Python 3.11+, uv and Node.js 22.12+ with npm. The isolated ONNX environment uses Python 3.13. Allow internet access for the initial package and model downloads. Run these commands from a fresh terminal.

~~~powershell
git clone https://github.com/gunatarun007/adfusionR-D2.git
cd adfusionR-D2
~~~

~~~powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe ".[playground]" requests httpx
npm.cmd --prefix playground ci --ignore-scripts
npm.cmd --prefix playground run build
New-Item -ItemType Directory -Force models
uv venv --python 3.13 models/runtime
uv pip install --target models/dml --python models/runtime/Scripts/python.exe --no-deps onnxruntime-directml==1.22.0
curl.exe -fL https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx -o models/depth.onnx
uv pip install --python models/runtime/Scripts/python.exe onnxruntime==1.22.1 numpy==2.2.6
curl.exe -fL https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/main/onnx/model.onnx -o models/wall.onnx
curl.exe -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx -o models/person.onnx
curl.exe -fL https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/human_segmentation_pphumanseg/LICENSE -o models/LICENSE
.\start.cmd
~~~

After setup, double-click **start.cmd** or run `.\start.cmd`. Keep the console open and go to [localhost](http://127.0.0.1:17334/). The UI is a Vite production build served by FastAPI. Rebuild it after frontend edits. The server is designed for one local user and has no authentication. Keep it on loopback.

## Optional Luna and experimental 3D recovery

Use API settings in the Playground to save and test your Experiential Labs key on Windows. Alternatively set `EXPERIENTIAL_API_KEY` before startup. The example file lists variable names only. The launcher does not load .env automatically.

~~~powershell
$env:EXPERIENTIAL_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Experiential Labs key" -AsSecureString)).Password
.\start.cmd
~~~

Select Stable for offline processing, Luna reviewer for feedback or Autonomous Luna for tool-directed placement. Only authorize cloud processing for permitted footage. For experimental full-camera recovery install the separate CPU runtime in the sibling directory expected by the worker, then enable Experimental 3D Recovery. Use a fresh parent folder to avoid sharing environments.

~~~powershell
uv venv --python 3.13 ../work/spatial-env
uv pip install --python ../work/spatial-env/Scripts/python.exe pycolmap==4.2.1 numpy==2.5.5 opencv-python-headless==5.1.0.95 psutil==7.2.2 imageio-ffmpeg==0.8.2
.venv/Scripts/python.exe -m unittest discover
../work/spatial-env/Scripts/python.exe -m unittest discover -s spatial
~~~

See [world anchors](WORLD_ANCHOR.md), [independent tracking](INDEPENDENT_PLANES.md) and [physical review](PHYSICAL_REVIEW.md). Recovery can reject a shot or yield only a short placement. Historical research results below refer to the stable release.

## Test a shot

1. Drop an upright H.264 MP4. Use constant frame rate, square pixels, even dimensions, 8-bit 4:2:0 and optional AAC audio. Both dimensions must be at least 160 pixels. The longer side can be up to 1366 and the shorter up to 720. FFprobe checks the streams. Longer uploads use the first 20 seconds. Native portrait and landscape retain their aspect and resolution.
2. Keep ALTO or upload an opaque PNG or JPEG. Choose **Generate**. A rejection means the engine could not establish a safe placement.
3. Compare the synchronized players. Inspect tracking, segmentation, **Surface Discovery**, **Wall geometry** and **Technical diagnostics**. Review crossings, cuts and wall alignment at full size.
4. Download before **Reset**. Reset removes that job. Abandoned runs can remain in `playground/.runs`. See the [Playground guide](playground/README.md) for storage, formats, verification and test commands.

## How placement works

| Stage | Implementation |
|---|---|
| Ingest | React and Tailwind send local files to FastAPI. FFprobe and FFmpeg inspect and trim the clip. A worker reports actual processing stages. |
| Registration | Reference-frame matching and robust patch checks recover motion. Persistent full-frame anchors validate static, translation, similarity, affine and projective alternatives on low-texture scenes. |
| Discovery | SegFormer wall evidence across sampled frames, tracked background reconstruction and obstacle boundaries guide the full-frame search. Ranking considers geometry, tracking, size, cropping and foreground interference. |
| Perspective | Depth Anything V2 Small gives relative inverse depth. Robust plane fits, structural lines, vanishing directions and supported corners constrain the orientation. Project the physical artwork ratio once and transport that quadrilateral with the camera track. Low confidence retains the earlier proposal. |
| Render | Motion-compensated masks, local PPHumanSeg refinement, stable lighting, antialiased projection and continuous shutter integration preserve foreground and temporal continuity. |
| Verify | Compare output dimensions, decoded frame count, rate and AAC packet digest against the prepared clip. |

The Playground enables the adaptive path. Earlier command-line experiments below use their original placement rules for reproducibility.

## V0.3.5 evidence and limits

| Release check | Observed |
|---|---|
| Automated suite | 47 passed using python -m unittest discover -v |
| Windows Chrome | 11 inputs including oversize rejection, portrait, low resolution, exact limit and longer upload. Playback, diagnostics, downloads and reset passed. |
| Legacy locked and motion tests | 12 video files matched stored hashes |
| [30 normalized clips](research/v035/regression.csv) | 5 of 7 eligible rendered. P01 and P05 declined. All 23 unsuitable clips rejected. All decisions and five render hashes matched the preceding adaptive build. |
| [Analytic](research/v035/controls.json) and [RGB](research/v035/learned.json) geometry | 21 analytic configurations and 7 depth-model cases via python geometry_check.py output/geometry |

The 30-clip replay used the manifest-verified originals normalized by benchmark.py. For each saved v03/<id>/motion_original.mp4 call adfusion.motion.process with ALTO, a fresh output directory, model robust, models/person.onnx and playground=True. Compare against the CSV on the same environment. Encoder or library changes can change hashes. The historical CLI benchmark below exercises a different path.

The podcast and workspace both completed 500 frames at 25 fps in Chrome. The podcast changed with moderate geometry confidence. The workspace stayed byte-identical to the previous renderer. Depth inference on an RTX 4050 Laptop GPU took 0.99–1.09 seconds per clip with about 413 MB peak depth-helper working set. This excludes the other processes and GPU allocations.

In seven analytic controls with matched focal length, mean physical aspect error fell from 6.32% to 0.018%. In seven synthetic RGB tests with ideal wall masks the mean normal error was 3.75°. A noisy 20° example retained a flat poster. Unknown intrinsics, a level-camera and perpendicular-wall assumption for corner fits, and relative depth limit accuracy. Confidence describes cue agreement. It cannot certify a real-world angle.

A single transform cannot resolve strong parallax or cuts. Blank walls without stationary anchors, severe cropping, prolonged obstruction and clutter can cause rejection. Curtains or decorations can be mistaken for walls. Hair, rapid movement and moving objects can still create mask errors. The five rendered benchmark clips are a small sample. Reused scenes and synthetic controls do not establish generalization or commercial readiness.

## Earlier experiments and reproduction notes


![Original above, fictional ALTO poster on the rear wall below](research/demo.jpg)

Adapted from [Wheelchair basketball 3](https://commons.wikimedia.org/wiki/File:Wheelchair_basketball_3.webm) by Splash tv, 2014. Trimmed, transcoded and composited with fictional ALTO artwork. This still and adapted footage are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No endorsement is implied. See the [motion report](research/report.md) and [measured results](research/metrics.json).

## V0.3.2 | Optional foreground refinement

Use the unchanged [March 2023 PPHumanSeg ONNX](https://huggingface.co/opencv/human_segmentation_pphumanseg) with its Apache 2.0 license. The renderer verifies the model SHA-256. Omit --person-model to keep V0.3.1 behavior. This mode uses OpenCV DNN locally. It suppresses shadow-shaped gaps during large human crossings. Very small overlaps retain the original matte. On 24 traced kitchen frames foreground IoU improved from 80.71% to 93.63%. Binary foreground misses rose from 0.035% to 0.187%. See [measurements](research/v032/metrics.json).

After Windows setup, use the saved V0.3.1 results as input. Audit scripts use the benchmark layout. The annotation files are evaluation only.

~~~powershell
$old = "../outputs/v031"
$new = "../replay032"
$model = "../outputs/v032/model/human_segmentation_pphumanseg_2023mar.onnx"
foreach ($id in "K03","S01","P03","P04") {
    & $py -m adfusion.motion "$old/$id/motion_original.mp4" alto.png "$new/$id" --model robust --person-model $model
}
& $py temporal_check.py $old $new K03 S01 P03 P04
& $py occlusion_check.py "$old/K03" $new $model
& $py mask_metrics.py $new $model
& $py crossing.py $new "$old/K03"
& $py -m unittest
~~~


## V0.3.1 temporal renderer

The experimental robust mode now filters artwork before perspective minification, applies subpixel shutter integration and motion-compensates uncertain foreground edges. The camera transforms remain unchanged. Local, confidence-weighted wall corrections apply only to the print. Standard projective and similarity modes retain the previous renderer. On the four prior successes, average decoded temporal error decreased on all four. Basketball error fell from 1.753 to 0.653 with a larger file and about 7% lower FPS. See [paired metrics](research/v031/before_after.json) and [component ablations](research/v031/ablation.json).

After Windows setup, point $old at the existing V0.3 clip directories containing the frozen renders, original excerpts, metrics and motion.npz files. Recreate any missing V0.3 outputs in a separate checkout of 513e995 before running this comparison. For new placement benchmarks keep historical reviews separate.

~~~powershell
$old = "../outputs/v03/v03"
$new = "../replay031"
& $py ablation.py $old
foreach ($id in "S01","P03","P04","K03") {
    & $py -m adfusion.motion "$old/$id/motion_original.mp4" alto.png "$new/$id" --model robust
}
& $py temporal_check.py $old $new S01 P03 P04 K03
& $py audit_points.py $new .
& $py temporal_reel.py "$new/S01"
& $py -m unittest
~~~

The paired audit and reel scripts use the fixed benchmark dimensions and S01 cadence. The V0.3 section below describes the earlier frozen experiment.


## V0.3 stress test · experimental

The default paths still reproduce the V0.1 and V0.2 demos. To try the opt-in CPU pipeline after setup, run `python -m adfusion.motion input/game.mp4 alto.png output/experimental --model robust`. It can reject a shot. Treat any render as a candidate for review.

On 30 clips the new mode placed correctly on 4 of 7 eligible shots and declined all 23 unsuitable ones. The held-out comparison tied at 1 of 3 eligible and 9 of 9 correct declines. Keep the default unchanged. See the [report](research/v03/stress_test_report.md), [results](research/v03/benchmark_results.csv) and [sources](research/v03/credits.md).

The robust path checks the reference homography for distortion, retries constrained registration, screens the background for chromatic boundaries and sky, and adapts illumination before foreground comparison. Weakly textured walls and narrow panels remain difficult. Scripts below operate offline once the clips are available.

### Replay on Windows

Run from a Git checkout after the quick start. Use a new results directory because the runner skips finished clips. Supply the 30 distributed excerpts under originals or run the optional download step. Download availability and bit-exact encoding depend on the host, source revisions, CPU and FFmpeg build. A mismatch stops the run. The archived baseline needs this repository's Git history.

~~~powershell
$root = "../replay03"
New-Item -ItemType Directory $root
Copy-Item research/v03/benchmark_manifest.json,research/v03/reviews.json,research/v03/selections.json $root
git archive -o ../baseline.zip 1b575e9747a488bd1cf52d750f53e82756f134c7 adfusion alto.png
Expand-Archive ../baseline.zip ../baseline
& $py excerpts.py $root
& $py benchmark.py $root v02 all --source ../baseline
& $py diagnostics.py $root v02
& $py benchmark.py $root v03 development
& $py benchmark.py $root v03 heldout
& $py diagnostics.py $root v03
& $py audit_points.py $root
& $py summarize.py $root
& $py reels.py $root
& $py endurance.py $root
& $py controls.py ../outputs/original.mp4 ../transform.mp4
& $py -m unittest
~~~

Controls use the earlier clean V0.1 primary demo. Review annotations and sparse mask samples apply only to these renders. Recheck them if pixels change. Future tuning needs new held-out sources. All results below this section describe the original demos.


## Historical CLI setup

Use PowerShell from the checkout root. Python 3.11+ is required. Tested with Python 3.15.2, OpenCV headless 4.14.0.94, NumPy 2.5.5, imageio-ffmpeg 0.8.2 and psutil 7.2.2. FFmpeg comes from imageio-ffmpeg.

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e .
& $py -m unittest
~~~

## Reproduce the moving-camera demo

The following commands download the 2014 original from Commons. SHA-256 of the original WebM is 20f06aa61e8cc6dcd290faf9457a75c1e147e71c5da566d99b3abca39740d0c8. Run in a new output directory or expect previously generated names to be replaced.

~~~powershell
New-Item -ItemType Directory -Force input | Out-Null
curl.exe -fL https://upload.wikimedia.org/wikipedia/commons/d/d9/Wheelchair_basketball_3.webm -o input/game.webm
$ff = & $py -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())"
& $ff -ss 0.48 -i input/game.webm -t 10.16 -c:v libx264 -preset veryfast -crf 15 -c:a aac -b:a 192k input/game.mp4
& $py -m adfusion.motion input/game.mp4 alto.png output/motion
& $py -m adfusion.validate_motion output/motion
~~~

Open output/motion/motion_comparison.mp4. The left view is original, the right view contains the poster. Watch the hand at 3.2 s and the referee at 5.16 s. The same directory contains the original excerpt, final MP4, tracking and segmentation previews, before/after PNG, trajectory NPZ and metrics JSON. Keep footage credits with shared media. The seam metric assumes adjacent panel edges like those in this example.

| Benchmark | Observed |
|---|---|
| Moving shot | 254 frames at 1888 × 1062, 25 fps |
| Poster travel | 562 px horizontally and 171 px vertically |
| Median inlier reprojection RMS | 0.655 source px |
| 95th percentile local seam deviation | 0.82 px horizontal, 0.65 px vertical |
| Runtime including comparison | 13.99 s, excluding trim and QA |
| Memory | 326 MB peak Python working set, excludes encoders |
| Cost | Zero external spend |

## Locked shots and regression

~~~powershell
& $py -m adfusion input/original.mp4 alto.png output/locked
& $py regression.py input
~~~

The second command expects original.mp4 and secondary_original.mp4 under input. To rebuild the fixtures download the original WebMs from the linked Commons pages and use the same trim command with these time arguments and destinations.

| Filename | Source and attribution | Start / duration (seconds) |
|---|---|---|
| original.mp4 | [The ultimate hip stretch](https://commons.wikimedia.org/wiki/File:%EB%88%84%EA%B5%AC%EB%82%98_%ED%95%B4%EC%95%BC%ED%95%98%EB%8A%94_%EC%9E%A5%EC%9A%94%EA%B7%BC_%EC%8A%A4%ED%8A%B8%EB%A0%88%EC%B9%AD_I_The_ultimate_hip_stretch,_iliopsoas_stretching.webm), 심으뜸의 마이너스 라이프, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 37.5 / 12.012 |
| secondary_original.mp4 | [Mysore Class – Yoga Workshop](https://commons.wikimedia.org/wiki/File:Mysore_Class_-_Yoga_Workshop.webm), Ty Landrum, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 24.95 / 4.13747 |

These are trims with transcoding, insertion and diagnostic graphics. The regression runner favors intermittent overlap for the second clip via --stress. It checks full decoding, frame counts, rates, audio hashes and pixel differences. All seven regenerated videos matched the archived V0.1 MP4 hashes on the test system. Binary identity may vary across encoders. Media is excluded from Git.

## Pipeline

- preprocess, segmentation, placement and tracking implement sampled motion checks, smooth-wall and face exclusion, ranking and a fixed transform for validated static cameras.
- motion_tracking and wall register the upper background with direct reference LK, RANSAC and optional SIFT recovery, build a registered median and search fully visible rectangular regions. motion projects all four corners each frame and estimates foreground from registered color changes.
- occlusion and refinement handle the locked matte, homographic print warp, lighting, blur, contact shadow and blending. render streams frames into H.264 with copied audio. evaluate and validate_motion perform offline checks.
- Use 16:9 CFR MP4 with even dimensions, AAC audio, zero start timestamps and an opaque portrait print. Motion requires at least 944 px width. Prefer short shots where the upper wall remains visible. A rejection indicates insufficient support or no safe placement. The code does not split scenes or infer metric geometry.

## Boundaries and optional Meta adapter

Smooth-wall heuristics can confuse other flat surfaces. Occlusion assumes a mostly visible background. Complex parallax, wide zooms, handheld translation and repeated obstruction require separate validation. The motion result is one pan with mild perspective change. No generative refinement or live model inference was tested.

Only the locked path accepts --meta. Install the extra with pip install -e ".[meta]" in the environment and supply MODEL_API_KEY through the process environment. See .env.example. No automatic dotenv loading. Default budget is zero. The optional --budget value is a per-run USD estimate ceiling, not provider-side enforcement. Five prompts on 360 frames estimate USD 0.36 at USD 0.20 per thousand frames. Verify account access, current rates and permission to upload before enabling. Incomplete retries may incur new charges. Keep cached streams and masks private. See [Meta's cookbook](https://github.com/meta-models/meta-model-cookbook/tree/main/07_sam/01_api_basics).

## Historical experiments

The original GroundingDINO and SAM2 GPU code and its exact dependencies remain accessible at [9418b19](https://github.com/gunatarun007/adfusionR-D/tree/9418b192fde5eaab600dc4d730d0315bab1a9796). Use git show 9418b19:adfusion/pipeline/detect_objects.py or git show 9418b19:adfusion/pipeline/track_objects.py for the reusable detection and propagation logic. The vendored trees, RunPod setup, synthetic QA and mock depth and reconstruction stages are outside the active build. Historical SAM notes remain in research. The current Playground requires the three ONNX models above.
