# Stable wall placement with optional Luna review

Run from Windows PowerShell in the isolated clone.

~~~powershell
Set-Location -LiteralPath 'C:\Users\tarun\Documents\Codex\2026-12-21\new-chat\wall-luna'
.\start.cmd
~~~

Open [the local Playground](http://127.0.0.1:17334/). The launcher reopens an existing instance. The release launcher uses the existing sibling Python environment when .venv is absent. For a fresh installation follow [the release setup](playground/README.md) and install requests==2.34.2 into the Playground environment for optional review. EXPERIENTIAL_API_KEY is read from the process or Windows user environment. Keep it out of source, logs and chat.

## Comparing outputs

Stable V0.3.5 runs the original robust wall worker and displays original versus processed. Stable V0.3.5 + Luna starts with that exact same job. Only select it for footage and artwork authorized for third-party AI processing. Confirm the checkbox per upload. The left pane shows the stable render and the right shows the review outcome. Use the right selector to return to the original comparison, tracking or mask view. Download both files and the JSON report before Reset. Reset deletes the current upload and results.

- Approval reuses the stable MP4 unchanged. Rejection preserves the stable output for inspection and shows the unmodified prepared source in the Luna pane.
- The release exports a sample of proposals and one validated selection. Luna assigns preference tiers to those IDs. An alternative yellow outline is not validated merely because it received a higher rating. Position and size advice is advisory. The director cannot write coordinates, change tracking or relax validation.
- One requested refinement is allowed on clips with at least 1.5 seconds per half. The original worker processes the first or last half using a lossless cut with the same artwork. If the suggested interval is full length, the director tries the half away from peak occlusion. Only after another approval does FFmpeg combine the result with unedited source content outside the interval. The final join adds one H.264 encode using the release output settings, checks timing, frame count, dimensions and AAC packet digest, and can introduce a visible appearance or disappearance at the midpoint.
- On an engine rejection, the director can comment on the scene but cannot create a render. On missing credentials, invalid decisions, inconsistent approvals, network trouble or failed refinement, the stable result remains available. A review failure is not an engine rejection.
- The numbered card, diagnostics, decisions and comparison downloads are available until reset. Candidate IDs apply to the reference analysis grid. The wall region count is not a count of usable placements. Corner acceleration includes camera motion and correction changes are a stabilization proxy. Neither measures true physical drift.

## Data and cost boundaries

The adapter checks the authenticated catalog and, when needed, [individual model metadata](https://docs.experientiallabs.ai/reference/retrieve-model). It requires image input, structured output and a no-training declaration. Zero retention is not guaranteed. Only the [free route](https://docs.experientiallabs.ai/kb/free-models) gpt-6-luna:free is allowed. No automatic retries, redirects, paid fallback or local VLM.

Each clip allows one catalog lookup, one optional detail lookup and at most three inference calls. Each request includes at most six compressed stills with a 512-pixel maximum edge plus bounded instructions and diagnostics. No source MP4 or audio is uploaded. Preview evidence includes a sequence of real rendered frame pairs, including peak occlusion and motion. This is a sparse review. It can miss brief errors. The client uses 6-second connect and 45-second read timeouts, a 2,048 output-token cap and checks reported input usage against 8,192 tokens after each response. Cost is unknown if no usage is received. Quota or accounting failures stop further calls using playground/.runs/free-quota.stop. Verify account status before clearing that marker. Stable mode does not require cloud access.

## Verification

The published annotated tag v0.3.5 resolves to 33896d543274dd2fb7f244d720f3b6ce2f048b8f. Branch experiment/v0.3.5-wall-luna lives in a separate local clone. HEAD remains the tag commit with the experiment as working-tree edits. No release engine, model, tracker, geometry, renderer, media validator or worker source was edited.

The untouched release passed 47 tests, started on port 17334 and processed the original S01 Playground fixture with ALTO. After integration 55 tests passed, including eight new director contracts. The same S01 upload with Luna off matched all 12 saved media and numeric artifacts by SHA-256, including the MP4, motion.npz and both preview videos. Runtime and memory vary. This single regression fixture cannot establish determinism on every video.

- 960 × 540, 250 frames, 25 fps, AAC preserved. Output SHA-256 710b8b0b2c503c6490903754f9c4c9ebf247ca29861ccfb33e4a4399600f05b6.
- Direct projective tracking, 0.293 px median fit error and 10.86% peak occlusion. Low geometry confidence retained the original orientation. No threshold or tilt changes.
- A synthetic room with ALTO verified real free scene ranking and preview review. The interval worker also passed a separate 50-frame half-shot test with a verified 100-frame, 25 fps, AAC output. No official dataset was executed. No real footage was sent during this experiment.
- [Original environment, hashes and measurements](output/release.json) · [Stable replay](output/stable.json) · [Synthetic review](output/synthetic-review.json) · [Unit tests](output/after-tests.log). Evidence is local and excluded from Git.

To repeat unit tests from this checkout use the following command.

~~~powershell
..\work\py\Scripts\python.exe -m unittest discover -v
~~~

