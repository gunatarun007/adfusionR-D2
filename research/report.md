# AdFusion motion validation · 0.2

**Result** — Pass for one continuous indoor sports pan with a tilt and foreground crossings. The poster follows the same wall panel and moves 562.48 px horizontally and 171.15 px vertically over the shot. The projected top edge varies in length by only 2.17 px. This tests genuine motion but gives limited evidence for large scale changes, lateral camera travel or strong perspective changes.

## Footage and changes

[Wheelchair basketball 3](https://commons.wikimedia.org/wiki/File:Wheelchair_basketball_3.webm), Splash tv, University of Worcester, 2014. Obtained from the [Commons original](https://upload.wikimedia.org/wikipedia/commons/d/d9/Wheelchair_basketball_3.webm). The Commons API records the source as the author's own work under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The trimmed video, composites, diagnostic videos, stills and comparison are shared under the same license. Retain the credit, license and modification notice. The ALTO poster is fictional. No endorsement or model releases are implied.

I manually selected 0.48 through 10.64 seconds to end before a rapid pan loses the panel. The WebM excerpt was transcoded to H.264/AAC. I screened the Kehlsteinhaus stone gallery walkthrough (oblique stone, people and an exit), Venkatappa Art Gallery 03 (too short, existing art), and Australian Love Stories preview (frequent edits). The sports clip had a continuous shot, independently moving subjects, lit wall panels and visible seams for verification. Lighting appears mainly artificial. Cameras and subjects were not synthesized.

## Experimental record

- Reviewed all nine prior commits and the 668 tracked files by inventory. The old GPU path detected GroundingDINO boxes, segmented with SAM2 and propagated object masks. It handled object replacement through mask inpainting and a box-sized badge. Simulated scores and placeholder depth and mesh stages could not validate wall placement. See README for recovery. No GPU model was run.
- Before adding motion, both V0.1 inputs rebuilt automatically. All seven MP4s matched the previous SHA-256 hashes, including occlusion and audio. Repeated after cleanup with identical results. Seven tests passed, covering the spending gate, rejection, locked compositing, perspective, outliers, loss of coverage and transient obstruction.
- No hand-drawn masks, per-frame corrections or manual corners. The motion path assumes an upper-wall background. The reference feature band spans the upper 39% of the image. Pyramidal forward/backward Lucas–Kanade tracks reference points directly. Each RANSAC fit rejects inconsistent points. Low support, implausible geometry, large jumps or excessive fitting error trigger recovery or rejection. SIFT re-acquisition was implemented but never invoked on the accepted shot. No claim of live recovery validation.
- Compared similarity and projective fits. Worst inlier RMS fell from 1.41 to 0.96 source px. Used projective fitting without smoothing the camera trajectory to avoid lag. Temporal median filtering is applied in registered wall space. A small motion-dependent blur matches faster pans.
- Initial clearance allowed an approaching head too near the lower corner. Tightening the occlusion and wall thresholds reduced the reference poster from 144 × 192 to about 132 × 176 px. The final ranker evaluated 856 locally acceptable candidates and verified shot-wide visibility. The first 0.45 s trim led to a 40 ms start mismatch. Recut at 0.48 s with no initial video offset, rerendered and checked the five streams.
- The background median, local differences, contour filling and soft boundaries preserve transient foreground pixels. In the segmentation preview green marks potential wall, yellow the projected footprint and red the detected foreground near the edit. Tracking points are a subset of fitted inlier projections.
- Inspected the rendered video across the timeline with Video Understanding, reviewed chronological crops of every decoded frame and compared the synchronized output. A raised arm crosses around 3.12–3.28 s. The referee crosses around 4.92–5.80 s, peaking at 5.16 s. No obvious slide, jump or scale pulse. Some boundary softness remains on fingers and hair. Main lettering remains recognizable at full size. The subtitle is too small for comfortable reading.

## Measurements

| Quantity | Result |
|---|---:|
| Source and final | 1888 × 1062, 25 fps, 254 frames |
| Tracking, analysis and renders | 12.10 s |
| Including side-by-side export | 13.99 s |
| Peak Python working set | 326.45 MB |
| Hosted calls and spend | 0 / USD 0 |
| Median / worst per-frame inlier RMS | 0.655 / 0.961 px |
| Minimum inliers / consensus among filtered matches | 264 / 89.09% |
| Wall seam absolute deviation at 95th percentile, x / y | 0.816 / 0.655 px |
| Median absolute seam step, x / y | 0.156 / 0.089 px |
| Matte coverage above 1% / maximum | 42 frames / 26.93% |
| Clear-frame mean intensity standard deviation | 0.421 of 255 |
| Raw changed channel values outside padded edit / fully protected | 0 / 0 |
| Encoded mean absolute channel difference outside edit | 2.267 of 255 |

The timers exclude source acquisition, trimming and validation. Memory excludes FFmpeg child processes. GPU use was not instrumented. Audio was copied from the excerpt. All five MP4s passed full FFmpeg decoding and had identical AAC hashes, rates and counts. H.264 recompression changes pixels beyond the edit.

Reprojection is an in-sample error at source scale. The separate seam check rectifies each original frame using the predicted quad and correlates horizontal and vertical brightness profiles just above and left of the poster against frame zero. This is a local stability proxy on this panel, sensitive to low contrast and occlusion. It is not independent ground truth. Coverage is estimated, with no labeled accuracy score. A trained foreground model, large perspective changes, scene cuts, parallax and long disappearance remain unvalidated. Meta was not used. See metrics.json for exact results.
