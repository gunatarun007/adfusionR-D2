# Third-party materials

Model weights, runtime binaries and video inputs are downloaded separately. No commercial clearance is implied. Review the terms for each asset and your intended use before installing or sharing outputs.

| Purpose | Source and attribution | License |
|---|---|---|
| Person masks | PaddlePaddle Authors, [OpenCV Zoo PPHumanSeg, March 2023](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) | [Apache 2.0 with upstream notice](licenses/PPHumanSeg-Apache-2.0.txt) |
| Wall classes | NVIDIA [SegFormer B0 ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512), [Xenova ONNX conversion](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512) | [NVIDIA SegFormer terms](licenses/SegFormer.txt), research or evaluation only. The model card lists “other”. Seek separate clearance before commercial use. |
| Relative inverse depth | [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), [ONNX Community export](https://huggingface.co/onnx-community/depth-anything-v2-small) | [Apache 2.0](licenses/Apache-2.0.txt) for this Small model. Check other variants separately. |

[Setup and model verification](playground/README.md) describe the specific exports. SHA-256 checks are enforced in the person, wall and depth helpers.

## Software

Python packages are declared in [pyproject.toml](pyproject.toml). The engine uses [OpenCV](https://opencv.org/license/), [NumPy](https://numpy.org/doc/stable/license.html), [psutil](https://github.com/giampaolo/psutil), [FastAPI](https://github.com/fastapi/fastapi), [Uvicorn](https://github.com/encode/uvicorn), [python-multipart](https://github.com/Kludex/python-multipart) and [ONNX Runtime](https://github.com/microsoft/onnxruntime) with optional Microsoft DirectML. Runtime providers can carry additional terms.

[imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) supplies FFmpeg. The Windows FFprobe npm package uses a [Gyan build](https://www.gyan.dev/ffmpeg/builds/). Review the [FFmpeg licensing guidance](https://ffmpeg.org/legal.html) and the actual build configuration before redistribution. Wrapper licenses do not cover every codec or binary.

The [frontend lockfile](playground/package-lock.json) records React, React DOM, Vite, Tailwind CSS, Playwright Core and transitive packages. Icons come from [Lucide](https://lucide.dev/license). [Inter](https://github.com/rsms/inter/blob/master/LICENSE.txt) is supplied by Fontsource under the SIL Open Font License. Keep the installed notices with redistributed bundles.

## Media

The README credits the adapted basketball still and historical motion and yoga fixtures. See [V0.3 credits](research/v03/credits.md), [temporal test credits](research/v031/credits.md) and the [source manifest](research/v03/benchmark_manifest.json). The geometry checks at 375, 430, 560 and 610 seconds used additional excerpts from the same CC BY 3.0 hip stretch recording credited in the README, trimmed and processed for comparison. Workspace and podcast uploads are user-supplied test inputs and are excluded. ALTO is fictional test artwork.
