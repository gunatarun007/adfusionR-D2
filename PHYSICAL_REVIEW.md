# Autonomous Luna · physical realism review

[Playground](http://127.0.0.1:17334/) · [Full output](output/realism/motion_adfusion_output.mp4) · [Camera comparison, previous on left](output/realism/comparison.mp4) · [Plane grid](output/realism/C1/grid.jpg) · [Geometry](output/realism/C1/geometry.json) · [Measurements](output/realism/measurements.json)

This is a local replay of the saved autonomous proposal, using the same source, artwork, camera and interval. No new cloud decision was requested. Both exports decode to 600 frames at 30 fps. The 720 × 1280 export retained the prepared audio hash. The comparison shows the camera region only.

## Diagnosis

The portrait layout contained a 720 × 574 landscape camera window. Its origin was (0,602). The engine translated coordinates correctly. The default solver rejected the two-plane interpretation and lacked a horizontal vanishing point. The vertical vanishing point alone cannot determine wall yaw. The default normal [0,0,1] denoted missing evidence. The release corner test also skips portrait cameras, which did not explain this run.

The corner test looks for a strong step at a fixed column. The visible seam moves laterally with height, about −0.08 horizontal pixels per row. Removing the borders alone left confidence low. Autonomous analysis now uses the persistent image aperture for local intrinsics and depth, returns the principal point to camera coordinates and tests an inclined seam when the original solution is weak. Both mirrored depth fits must support separate planes and agree with a visible crease. The right plane's estimated normal was [0.626,0.144,0.767]. The top edge now rises toward the right, consistent with the nearby fixture. Uncalibrated focal length, the assumed orthogonal corner and camera cropping still limit accuracy. Focal sensitivity was 3.37 pixels. The result has moderate confidence, without metric ground truth.

A projective fit with low median error still extrapolated badly at frame 416. The poster center moved 17.5 pixels from its reference while a local fixture moved less than one. The V0.3.1 correction was bounded to less than half a pixel and could not repair this. Autonomous mode compares the original motion against similarity using real, masked correspondences away from the layout border. It uses a single simpler family only if every frame supports it. A stationary lock additionally needs distributed support and subpixel motion across the shot. This replay selected similarity, preserving motion without averaging camera positions. Original antialiasing, continuous shutter and foreground propagation remain active.

The final wall darkening exceeded the original ±8-level compensation. With only the new geometry and tracking, the last frame still falsely masked 9.21% of the poster. Exposure estimated from the surround removed that cutout. The first version of this compensation increased brightness jumps. Separating fast mask compensation from slower paper illumination resolved that regression here. There is no evidence that changing mip levels caused the large jumps. Residual pixel differences include sampling and compression.

## Measurements

| Metric | Previous | Revised |
|---|---:|---:|
| Maximum frame step averaged over four corners, px | 17.125 | 0.506 |
| 95th percentile corner step, px | 1.974 | 0.167 |
| 95th percentile deviation from nearby fixture, px | 0.821 | 0.347 |
| Maximum deviation from fixture, px | 16.903 | 0.485 |
| 95th percentile rectified luma pixel error, 0–255 | 1.006 | 0.765 |
| 95th percentile change in mean poster luma, 0–255 | 0.303 | 0.251 |
| False last-frame mask coverage | 11.04% | 0% |

Fixture displacement uses independently measured optical flow at the nearby socket on 522 frames with usable observations. This is a local proxy and can include real differences in motion. The measurement region was used only for analysis. No manual coordinates enter the engine. Luma comparisons use the 570 adjacent pairs with less than 0.5% estimated occlusion in both versions. The JSON also reports each run's individually eligible pairs. The hand remained in front in the reviewed crossing sequence. These checks do not establish accuracy across other videos.

[Jump](output/realism/compare-416.png) · [Hand crossing](output/realism/compare-582.png) · [Dimming](output/realism/compare-599.png). Each sheet shows the previous result above the revised one.

## Verification and use

Select Autonomous Luna after refreshing the Playground. Low confidence now requires plane inspection before preview or a different candidate. The director can request alternative depth fits, grids, normals and consecutive fixed and rectified crops. A preview includes consecutive frames around peak corner acceleration. Additional sequences cover peak foreground and clear pixel changes. Luna receives still images and measurements only. No live provider test of these new actions was performed.

[75 tests](output/realism-tests.log) passed, including synthetic angled portrait geometry, inconsistent mirrored estimates, absent seams, a front-facing wall, static lock, pan, perspective motion and foreground recovery during exposure changes. All 12 [stable replay artifacts](output/realism-parity.json) matched the release checksums. No official benchmarks, paid calls, pushes or merges.
