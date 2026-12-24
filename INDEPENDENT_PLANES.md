# Independent wall-plane tracking

[Playground](http://127.0.0.1:17334/) · [Corridor trace](output/plane-latest.log) · [Plane measurements](output/tmpbp2ojljr/plane-trials.json) · [Synthetic export](output/tmpy5v8ip34/motion_adfusion_output.mp4) · [Synthetic metrics](output/tmpy5v8ip34/C1/metrics.json)

## Execution

Autonomous Luna can call initialize_wall_plane immediately after isolating the camera. Following a registration failure it is the only next action offered while a fresh search and draft budget remain. After an unsuccessful search the director can decline. It does not need to use every request. A live provider timeout or exhausted action budget can still stop a job. The original whole-shot path remains available.

The local tool samples up to six one-second windows. It separates semantic wall components with large structural edges, excludes detected people and tracks fine texture at the original tracking resolution. These are plane hypotheses. Connected walls and repetitive patterns can still be ambiguous. While more than one candidate may be evaluated, a draft uses just one. The camera-wide tracker is bypassed for that draft.

A quarter of the reference landmarks are reserved for validation. The fit needs 20 training points, six check points, spatial spread, at least 70% consensus, held-out p85 at most 1.25 pixels and inlier RMS at most one pixel. Adjacent forward/backward flow preserves reference identities. Refresh occurs on feature loss, every six steps or at the end. A direct match against the reference checks drift within two tracking pixels. Candidate selection uses the common supported area and validation error. Placement is limited to the intersection of the wall and verified landmark hulls. The release semantic, geometry, foreground and rendering checks still apply.

A partial independent draft requires a relocalization attempt before approval. The map uses the same plane and poster coordinates. Unsupported frames are hidden. Reappearance requires descriptor confirmation and sequential agreement. An unsuccessful extension may leave only the original short seed. The system conservatively hides near-boundary projections rather than rendering a partially clipped, unsupported print. A textureless plane without surrounding coplanar landmarks remains difficult. The highest-ranked seed goes to rendering, so lower-ranked seeds are not exhaustively rendered.

## Evaluation

The local replay used the original saved prepared corridor input and artwork. The offline driver called the actual director actions without cloud inference. Whole-shot registration failed, the only remaining recovery action was initialize_wall_plane and it executed. The final run evaluated 16 hypotheses at six starts. Ten failed held-out checks and six failed plane consistency. The best survived five adjacent steps despite 566 initial adjacent matches. No safe one-second interval was found in the sampled search. No corridor output was released. The initial 21-trial version overfragmented texture, so tracking now separates structural barriers on a smoothed view and measures original texture. This change is isolated from the release placement mask.

[Controlled tests](output/independent-tests.log) cover two independently scaling planes with rotation and forward translation, held-out disagreement, lost texture, simulated foreground crossing, similar distractor and return. Peak center errors on the two synthetic planes were 0.0121 and 0.0058 px. The return test measured a 0.0118 px peak corner error and 0.0086 px final drift. These synthetic tests do not establish real creator success or real human-mask accuracy.

The separate 25-frame synthetic room [tool replay](output/independent-verified.log) initialized without a global draft, inspected low-confidence geometry, previewed and exported through the original renderer. This tests integration, not a live Luna decision. [Stable replay checksums](output/plane-parity.json). No official benchmark, new model, paid call or GitHub publication.
