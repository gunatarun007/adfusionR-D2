# Proof V2.1 · surface investigation and direct drift checks

Local branch experiment/proof-v2.1 from 035f4a5fd3e6dac6c6c44a91587a3bd0a69f92b6. Start locally from wall-luna with the existing dependencies.

    ..\work\py\Scripts\python.exe -m uvicorn playground.server:app --host 127.0.0.1 --port 17337 --no-access-log

## Method

No cloud requests. All decisions in these tests were recorded or scripted. No official data or newly collected footage. No changes to the stable renderer, to the original branch refs, or to model weights, request limits, authorization, quotas or paid routing. Proofs below are local drafts. The manual cases do not meet release criteria.

### A · stationary portrait

The old job folder for 8477d61d was unavailable. Its downloaded report provided exact requested plans. A 628-frame 720 × 1280 60000/1001 fps upload matching the report and the artwork matching the recorded brightness, size and contrast reproduced both drafts. The first replay using another artwork reproduced pair counts but different RGB errors. The matched replay in output/recovery/Abaseline reproduced C1 and C2 wall errors 0.731 and 0.048, RGB p95 1.390 and 0.036, and adjacent counts 342 and 341. Both had zero long pairs. V2.1 rechecked those exact draft frames, including a fresh proof encode, without changing geometry or the image. This is a faithful reproduction, not an independently verified hash of the missing upload.

In the first 599 frames the original mask excluded the poster but not the presenter. On the 49 12-frame comparisons, a median 92% of the 150 feature points landed in the person mask. Median stationary consensus was 49.33%. Every comparison failed the 70% gate. Simply sampling more distant frames amplifies foreground movement. The scanner also advanced its reference even when a fit failed and cleared the reference during occlusion. On this clip the consensus failure alone explains the zero count. Holding the original thresholds constant, masking people on both sides alone recovered 47/49 comparisons. An exploratory difference mask recovered 49/49 but is not used to select apparently stationary pixels, since doing that could bias a moving camera test.

Production checks use PPHumanSeg within the isolated camera, exclude specified holes and the print, and check direct forward/backward flow with the original minimums of 24 features, 20 stable points, 70% consensus, under 0.45 px displacement and at least 18% hull area. The adjacent check reuses sampled masks. Longer comparisons use masks from both endpoints. A rolling reference, the initial reference and bounded alternate starts are compared directly. Default spacing is roughly 250 ms and retries can start halfway between samples. Failed probes preserve the original reference. Only direct measurements enter drift. Several references may land on one endpoint, so its maximum contributes once to p95. Registration failures and every direct trial are retained in the measurement file.

| Draft | Adjacent pairs | Direct endpoints | Direct p95 px | Drift | Orientation |
|---|---:|---:|---:|---|---|
| A C1 | 590 | 38 | 0.479 | FAIL | UNKNOWN |
| A C2 | 589 | 37 | 0.054 | PASS | UNKNOWN |
| Podcast C2 | 249 | 41 | 0.006 | PASS | PASS |
| Corridor seed | 4 | 0 | unavailable | UNKNOWN | multi-view |

C2 had 45 accepted comparisons from 54 trials. The direct 0–552 comparison spanned 9.21 seconds, with 88 stable points out of 121, 74.77% hull coverage and 0.0504 px error. The matched V2 proof scan used 21.53 s and 187.92 MB sampled process RSS growth. V2.1 used 28.53 s and 316.11 MB. These are individual measurements under variable concurrent load, excluding child processes and GPU memory. The new values measure a different population and are not evidence that the rendered video improved.

C2's original normal is the fallback. None of frames 0, 314 or 627 supplied enclosing pairs of structural boundaries in two axes. Alternate frame 157 yielded five nearby vertical lines and zero horizontal lines. The two inverse-depth gradients were [0.0495, −0.0292] and [0.0465, −0.0374]. Relative depth does not calibrate true orientation. The new front-facing route requires a stationary source, repeated orthogonal boundary support and consistent low-gradient depth on connected semantic regions. Existing projected-plane and multi-view routes remain separate. A 3D map does not substitute for direct drift checks. No confidence label was promoted.

### B · studio backdrop

The 359-frame 1280 × 720 50 fps upload matched the downloaded file by SHA-256. No audio stream was present. The original three model actions isolated a camera, inspected segmentation and declined. Segmentation covered 70.26%, 59.63% and 60.14%. V2 offered a generic decline before placement and intercepted uncertain rejections only with a current candidate. A local replay stopped identically. The trace does not establish Luna's private reasoning.

Generic decline is unavailable before an attempt. When there is a camera and budget, segmentation and context precede the ordinary proposal. A visible disqualifier can end the run immediately with a structured observation and an already supplied frame. This is a director judgment, not a deterministic digital-background detector. A semantic region is only a hypothesis. Depth fits and boundaries are shown for inspection, existing CV checks still calculate all physical placements. Recovery keys include candidate, defect and evidence source. See output/recovery/Breviewed/agent.json for the final local trace. The offline action driver proposed a smaller poster when the recorded generic rejection was unavailable.

The proof used the whole 7.18 s. The original geometry fit lacked a horizontal vanishing point. Independent registration could not verify long-term support. A moving foreground camera is visible, making single-plane attribution uncertain. Flags are evidence of disagreement rather than proof that the poster or the background moved by the measured amount. No final video was released.

## Validation and limits

109 main tests and five spatial tests passed. Cases include static backgrounds with moving foreground, blank frames, translated cameras, injected drift, three frame rates, loss and return, angled versus frontal support, premature rejection and an evidence-cited digital rejection. The digital case is a scripted interface test. Real-world classification, live model retries and the rate of false rejections have not been established. The underlying semantic model still favors walls. New categories can be missed. Persistent digital graphics, reflections or stationary foreground structures may fool background tracking. Mask reuse, approximate intrinsics, relative depth and limited structural support restrict certainty. A failed or unknown proof cannot authorize export.

Local diagnostic folders under output/recovery include Abaseline, A1final, A2final, Bold, Breviewed, P2final and X2final. The JSON frame traces and proof media remain local. V2.1 is experimental.
Studio final replay measured 12 adjacent pairs, 4.699 px p95, zero accepted direct pairs from 126 probes, and flagged frames 268 and 325. The scan took 18.46 s with 313.95 MB sampled RSS growth. Both alternate alignment and anomaly review ran before rejection.
