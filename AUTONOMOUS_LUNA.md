# Autonomous Luna experiment

Run the following from Windows PowerShell. The launcher reuses the local instance when running.

~~~powershell
Set-Location -LiteralPath 'C:\Users\tarun\Documents\Codex\2026-12-21\new-chat\wall-luna'
.\start.cmd
~~~

Open [the Playground](http://127.0.0.1:17334/). See [environment setup and reviewer behavior](WALL_LUNA.md). Select Stable for local processing, reviewer for a stable render followed by review, or Autonomous for camera selection before registration. Confirm processing rights for the footage and artwork before either cloud mode. The provider receives sampled stills, previews and diagnostics. Text inside images is untrusted. Use Stop execution to terminate local director work. A submitted remote request cannot be recalled. Download the report and outputs before resetting.

## How a decision becomes an export

1. The Playground samples the prepared upload. Experiential Labs returned a native function call with image input on gpt-6-luna:free. The director uses one validated function per decision. Unsupported capabilities, uncertain billing or missing authorization stop autonomous execution. There is no paid retry. Choose Stable explicitly for a local run.
2. Luna can request metadata, frames, keyframes or transition estimates. It identifies a camera and up to six fixed rectangular exclusions in normalized full-frame coordinates. An exclusion narrows the usable camera to a clear rectangle. It cannot track a moving overlay. People remain subject to release foreground handling.
3. The [tool registry](playground/agent_tools.py) and [dispatcher](playground/agent.py) restrict actions by state. Position and size requests narrow the search window. Luna cannot set corners, change validation gates, supply executable code or choose files. The original worker evaluates geometry, tracking and occlusion together for each draft. Related inspector calls share that result. Failure evidence can inform a different region, size or time window.
4. The [region adapter](playground/agent_cv.py) translates local corners by the crop origin and normalizes them against the original dimensions. Regional exports composite the result back into the prepared layout and verify timing and audio. Re-encoding can affect pixels outside the placement. One contiguous interval and one camera are supported per export. Geometry overlays describe the analysis window. A changed draft needs a new preview. Only the validated, previewed candidate may be released.
5. Activity shows observations and tool summaries. Job-local checkpoints record progress without replaying requests after interruption. The action budget is 5–16 with at most three draft attempts. Repeated actions, three consecutive errors, network timeouts and a 15-minute supervisor limit bound work. Each decision has at most six images. The panel distinguishes unreported usage from zero cost.

## Placement recovery update

The failed manual trace showed a 720 × 536 physical camera narrowed to 468 × 348 during a smaller right-side poster request. Both the full shot and first half used this crop and frame zero. The last failure was insufficient fixed structure after unsafe geometry and unreliable patch consensus. This confirms a restriction in the adapter. It does not establish whether the wider view has enough fixed features.

Autonomous drafts now keep the full safe physical rectangle for registration, geometry and compositing. Poster search bounds apply during candidate selection. Smaller requests limit candidate height to 22% of the shorter analysis side, subject to the existing readability minimum. The first projected quad is checked against the requested window. The normal visibility, plane, confidence and motion gates remain in force.

The director can request inspect_anchors to see potential landmarks in green and PPHumanSeg masks in red at the first, middle and last frames of the interval. The motion estimate is advisory. Tracking masks detected people in optical flow, SIFT, stationary anchor validation and temporal refinement. Directed runs skip unmasked patch voting. Alternate reference attempts use the existing distributed fixture tracker and convert its transforms back to frame-zero coordinates. A failed registration cannot be retried by changing only poster size or position. The director can reselect a wider physical camera, change reference or change interval. Temporary occlusion is acceptable when the masking and recovery look correct. Persistent blockage or unreliable motion can still prevent export.

- [70 offline tests](output/recovery-tests.log) include a known 12-pixel pan, reference rebasing, foreground filtering and repeated registration prevention. The [stable Playground replay](output/recovery-parity.json) matched all 12 release artifacts byte for byte. Chrome showed three modes and enforced consent.
- [Controlled draft trace](output/recovery-smoke.log) used local tool calls on a synthetic room. The right-side compact placement tracked the full camera. The middle-reference draft selected the static model and exported a [100-frame simulation](output/tmpfjgan37u/motion_adfusion_output.mp4). This exercise preceded the final change allowing compact, unrestricted searches across the entire camera. No live cloud inference or real clip retest was performed for this update.
- The new optional hooks are active only in directed jobs. Stable and reviewer jobs retain default release behavior. Person detection can miss limbs. Digital exclusions depend on the selected camera and fixed rectangles.

## Initial verification before the recovery update

- Release v0.3.5 at 33896d543274dd2fb7f244d720f3b6ce2f048b8f. The initial integration preceded the optional directed tracking hooks.
- [67 unit tests passed](output/agent-tests.log). The frontend built. Chrome exposed all three modes and passed synthetic upload, consent, budget selection and cancellation checks.
- [Stable playback hashes](output/autonomous-parity.json) matched all 12 shared artifacts from both the [fresh release archive replay](output/stock-agent-check/checksums.json) and the previous synthetic room run. The extra reviewer file was ranked.jpg. MP4 SHA-256 was 08026e8ddf63248a781cab2ed29e35a9cda684b4ed1a7c2a363f089c19b38580.
- The default director declined the illustrated room as digital graphics. A separate test explicitly described it as simulated camera footage. Luna chose the camera, proposed a placement, inspected a preview and authorized export in four native calls reporting zero cost. [Trace](output/native-test-73eba9/agent.json) and [simulation](output/native-test-73eba9/motion_adfusion_output.mp4). The simulation instruction is absent from the Playground.
- A [separate split-screen adapter check](output/region-test/motion_adfusion_output.mp4) supplied the exclusions and interval directly. The 1280 × 540 output retained 100 frames at 25 fps and AAC audio. The excluded panel had zero mean absolute difference on frames 0, 24, 25, 49, 74, 75 and 99. The placement covered frames 25–74. This checks coordinate handling, not autonomous discovery.
- No official benchmarks or real creator footage were run. Manual evaluation is still needed for camera classification, moving overlays, loss of tracking support in small windows and visually convincing placement. Local evidence under output is excluded from Git.
