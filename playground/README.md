> This isolated checkout also has [optional cloud review](../WALL_LUNA.md). The original instructions and local-only behavior below apply to Stable V0.3.5.

# Local research playground · V0.3.5

From the Windows repository root run `.\start.cmd` or double-click start.cmd. The launcher uses the local Python environment and serves React and FastAPI together on [127.0.0.1:17334](http://127.0.0.1:17334/). Reopening it connects to the same instance. Keep the launch window running. Use Ctrl+C to stop a foreground instance.

## Run a test

1. Drop an MP4 or select Browse files. FFprobe checks the file and browser preview becomes available.
2. Keep ALTO or select an opaque 8-bit PNG or JPEG. The renderer uses the image aspect ratio. Transparent graphics are unsupported.
3. Generate. Only one job runs at a time. Text indicates the current operation. Frame counts come directly from tracking and rendering. Stages without a known frame count have no percentage.
4. Use the shared play, seek, audio and fullscreen controls. The right-hand selector switches among processed footage, tracking and segmentation. The original supplies playback audio to avoid an echo.
5. Download before Reset. Reset removes the current run folder, including the upload and previews. Locally saved downloads remain. Closing or refreshing the page without Reset can leave files in playground/.runs. The app has no history browser. Session state exists only in memory.

## Format and engine limits

H.264 8-bit 4:2:0 MP4, constant timestamps, zero start, square pixels and one AAC stream or no audio. Three or more frames, even dimensions, both sides at least 160 pixels, long side ≤1366 and short side ≤720. Phone files that rely on rotation metadata must first be exported upright. Variable-rate, anamorphic and HEVC sources are rejected. Uploads over 20 seconds are trimmed locally from the beginning for preview and processing. Only complete frames and AAC packets within 20 seconds are retained. The video excerpt is encoded at the original frame rate and resolution. Exactly 20 seconds passes unchanged. The server verifies the processed frame count, frame rate, dimensions and AAC packet digest against the prepared clip.

The original CLI assumes 16:9 at least 944 pixels wide, uses a 944 × 531 tracking grid and a fixed upper-wall search. Those defaults remain. Playground mode uses that grid for eligible 16:9 uploads and otherwise works on native pixels. The analysis grid, local refinement and overlays follow the actual aspect. The Playground searches the full reference frame and checks the older upper-wall proposal for compatibility. The result and previews use the source dimensions. Smaller inputs may lack the detail or space for a stable placement. This remains a single-shot planar poster renderer. Surface rejection means the engine could not establish a sufficiently stable clear placement.

The placement confidence display is a heuristic, median tracking consensus multiplied by mean unmasked poster area. It cannot determine whether a wall is semantically correct. Tracking RMS is the median inlier fit error in pixels. Visibility and occlusion are estimated from the matte. Processing FPS divides input frames by worker seconds including stream verification. Peak memory is the worker Python process only. The entrypoint runs PPHumanSeg on CPU when overlap warrants it and on sampled frames for anchor recovery. All inference, rendering, fonts and storage are local.

## Setup in a fresh Windows checkout only

Install Node.js 22.12+ with npm, Python and uv. Read the [model licenses](../THIRD_PARTY.md) first. For a fresh install the commands below fetch packages and three public models, without sending footage anywhere.

~~~powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe ".[playground]"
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

The Vite build produces static files. No Node server runs during normal use. FFprobe comes from the pinned Windows npm package. FFmpeg comes from imageio-ffmpeg. For code changes, rebuild the UI with the same npm build command and restart the server for Python changes.

## Surface Discovery

Expand Surface Discovery after generation to inspect the reference frame. Green marks likely clear wall, red marks excluded or uncertain areas, yellow outlines a sample of proposals and blue outlines the selection. Click the image for the full grid. Counts combine rejected search windows and region-level exclusions. If tracking fails, the view displays the initial semantic mask and the registration reason. The PNG and JSON are kept in the run directory until Reset.

Seven sampled frames (fewer on very short clips) run locally through [SegFormer B0 ADE20K ONNX](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512). Review the [upstream model card](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) and [SegFormer license](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) before reuse. This setup is for local research. Weights and the separate CPU inference environment are excluded from git. The worker checks SHA-256 3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2. No network connection is needed after setup. Peak Python memory excludes the model subprocess and FFmpeg.

Registration compares motion against the initial frame. If primary tracking fails or only patch matching succeeds, persistent full-frame anchors validate static, translation, similarity, affine and projective motion. Screen space regions separated by perceptual edges are plane hypotheses. With consistent trim lines, intersecting their extensions gives an estimate of perspective. A single global camera transform cannot resolve independent parallax. Partial clipping is supported if at least 12% remains in every frame and average in-frame area is at least 78%. Visibility includes cropping. Occlusion measures foreground within the visible artwork.

The system can reject a blank shot without anchors, heavy texture, cuts, narrow gaps, prolonged obstruction or weak surface evidence. Semantic predictions can confuse hanging fabric, lighting or existing decorations with walls. Review every placement. The prior research CLI remains available with its original placement policy.

## Wall geometry

After Generate, expand Wall geometry and select a reference view. Depth is relative inverse depth. Wall planes are semantic regions with fits. Numbers identify groups. Orientation arrows show the projected direction of outward normals where supported. Perspective grid extends the artwork homography. Final quadrilateral numbers the corners. Geometry confidence shows cue agreement, camera assumptions and sensitivity in analysis-grid pixels.

The renderer estimates a single reference geometry from the first frame and its mirror. Tracked wall evidence from across the shot determines which pixels participate. Robust inverse-depth fits are compared with wall trim, vanishing directions and vertical creases. A two-plane fit assumes a level camera and perpendicular walls. The camera model assumes a centered principal point with square pixels. In the absence of reliable orthogonal vanishing points the focal prior is the longer frame dimension. No metric distance is recovered. Sensitivity holds the normal fixed and tries 0.78× and 1.28× the focal estimate. Poorly constrained scenes retain the earlier placement. The actual print is projected once and then transported using the existing camera track.

[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) and this [ONNX export](https://huggingface.co/onnx-community/depth-anything-v2-small) are listed under Apache 2.0. The verified SHA-256 is afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c. Weights stay local and are excluded from the source archive. DirectML uses the NVIDIA adapter discovered through DXGI. CPU inference is the fallback. Previous model terms, including SegFormer, still apply.

## Browser verification

With the app running, Chrome installed and saved V0.3 source directories under ../outputs/v03/v03, run `python -m playground.fixtures`, then `cd playground` and `node browser-test.mjs S01 P03 K03 P04 P02 portrait vertical small long extended`. The test uses actual media and headless Chrome, writes to ../../work and resets test jobs. The fixture script creates duration and resolution controls, native portrait crops, a smaller silent clip and a JPEG rendition of ALTO. Run `python -m unittest` at the repository root for the engine and FFprobe tests.
