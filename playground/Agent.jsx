import Quality from "./Quality";
import React from "react";

const compact = (object) =>
  Object.entries(object || {})
    .map(([k, v]) => k + " " + (Array.isArray(v) ? v.join(", ") : v))
    .join(" · ");
const human = (name) => name.replaceAll("_", " ");
export default function Agent({ job }) {
  if (job?.mode !== "agent") return null;
  const d = job.agent;
  const active = ["running", "queued"].includes(job.state);
  const calls = d?.calls || [],
    attempts = d?.attempts || [];
  const tokens = calls.reduce(
    (n, c) => n + (c.input_tokens || 0) + (c.output_tokens || 0),
    0,
  );
  const last = attempts.at(-1);
  const anchor=last?.measurements?.anchor, light=last?.measurements?.readability;
  const stability = last?.measurements?.temporal;
  return (
    <section className="card review director">
      <Quality job={job}/>
      {d?.proofs?.map(({candidate,metrics:m,readability})=><div key={candidate} className="mb-4">
        <strong>{candidate} · {m.passed?"Local proof checks passed":"Proof needs correction"}</strong>
        <p>Frames {m.interval[0]}–{m.interval[1]-1} · {m.projected_frames} projected · Wall residual p95 {m.wall_error_p95_px??"unknown"} px ({m.wall_pairs} pairs) · Clear RGB change p95 {m.clear_rgb_mae_p95??"unknown"} · Geometry {m.orientation}</p>
        <p>Direct baseline drift p95 {m.drift_p95_px??"unknown"} px · Print luma {readability?.poster?.[0]??"unknown"} · Contrast {readability?.poster?.[1]??"unknown"} · Occluded frames {m.occluded_frames??"unknown"}</p>
        {d.reviews?.filter(r=>r.candidate===candidate && (r.decision.defect||r.decision.reason)).map((r,i)=><p key={i}>{human(r.action)} · {r.decision.defect||r.decision.reason}</p>)}
        <p>Director receives sampled stills only. {m.warning}</p>
        <video controls preload="none" className="w-full max-w-xl" src={"/api/media/"+job.key+"/"+candidate}/>
        <a href={"/api/media/"+job.key+"/"+candidate+"?download=true"} download>Download proof ↓</a>
      </div>)}
      {d?.proofs?.length>0 && job.state==="done" && <a href={"/api/media/"+job.key+"/comparison?download=true"} download>Download original and final comparison ↓</a>}
      <div className="flex justify-between items-center gap-2 flex-wrap">
        <h2>
          Director activity <span>{active ? job.stage : job.state}</span>
        </h2>
        {!active && (
          <a href={"/api/media/" + job.key + "/report"} download>
            Download diagnostic report ↓
          </a>
        )}
      </div>
      <dl className="reviewstats">
        {[
          ["Director",d?.model || "Connecting"],
          ["Last request",calls.at(-1)?.status||"—"],

          ["Requests", calls.length + " / " + (d?.limit ?? "—")],
          ["Reported tokens", tokens.toLocaleString()],
          [
            "API cost",
            d?.usd == null ? "Pending or unknown" : "$" + d.usd.toFixed(9),
          ],
          ["Credits after call (est.)",calls.at(-1)?.remaining==null?"—":"$"+calls.at(-1).remaining.toFixed(8)],
          ["Elapsed", (job.seconds || 0).toFixed(1) + " s"],
          ["Camera", d?.region || "Pending"],
          ["Refinements", Math.max(0, attempts.length - 1)],
        ].map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      {d?.spatial && <div className="my-3 text-sm">
        <strong>Experimental 3D map</strong>
        <p>{d.spatial.poses} / {d.spatial.frames} poses · {d.spatial.map_points} landmarks · Median held-out P85 {d.spatial.median_hold85.toFixed(2)} px</p>
        {d.spatial.anchors.map(a=><p key={a.id}>{a.id} · frames {a.start}–{a.end-1} · {a.support} points · normal {a.normal.map(n=>n.toFixed(2)).join(", ")} · provisional</p>)}
      </div>}
      {d?.camera && (
        <p>
          Tracking window · {d.camera.join(", ")} px (left, top, right, bottom)
          · {d.excluded.length} exclusions
        </p>
      )}
      {d?.excluded?.map((x) => (
        <p key={x.id}>
          {x.id} · {x.kind} · {x.pixels.join(", ")} px
        </p>
      ))}
      {last?.placement && (
        <p>Poster search · {last.placement.join(", ")} px · {last.plan.size} · {last.plan.reference || "first"} reference</p>
      )}
      {last && (
        <p>
          {last.id} · Frames {last.frames[0]}–{last.frames[1] - 1} ·{" "}
          {last.failure ||
            (last.measurements
              ? last.measurements.geometry +
                " geometry confidence · " +
                last.measurements.rms_px.toFixed(3) +
                " px RMS · " +
                (100 * last.measurements.peak_occlusion).toFixed(1) +
                "% peak occlusion"
              : "Validating")}
        </p>
      )}
      {d?.plane_trials?.length > 0 && <details open>
        <summary>Independent tracking · {d.plane_trials.length} plane trials</summary>
        <div style={{maxHeight:220,overflow:"auto"}}>
        {d.plane_trials.map((p,i)=><p key={i}>Frame {p.start} · Plane {p.plane ?? "—"} · {p.adjacent ?? 0}/{p.features ?? 0} adjacent matches · {p.verified ?? 0} steps · {p.error || "Validated"} · Held-out p85 max {p.verified ? p.heldout_max.toFixed(2)+" px" : "—"} · Refresh {p.refresh?.join(", ")}</p>)}
        </div></details>}
      {anchor && <details open><summary>Wall {anchor.id} · {anchor.descriptors} landmarks</summary>
        <p>{compact(anchor.states)} · {anchor.attempts} searches · Seed confidence {anchor.confidence.toFixed(2)}</p>
        <p>State changes {anchor.timeline?.map(([i,s])=>i+" "+s).join(" · ")}</p>
        <p>Keyframes {anchor.keyframes.join(", ")} · Returns {anchor.recovered.map(r=>r.frame+" ("+r.error_px+" px fit)").join(", ")||"none"}</p>
        {light && <p>Seed print {light.size_px.join(" × ")} px · Wall luma {light.wall[0]} · Print luma {light.poster[0]} · Contrast {light.poster[1]} · Chroma error {light.chroma_error}</p>}
      </details>}
      {stability && (
        <details className="mt-3" open>
          <summary>Temporal check · {stability.clear_pairs} unobstructed frame pairs</summary>
          <p>Corner step, 95th percentile {stability.corner_step_p95_px} px · Maximum {stability.corner_step_max_px} px</p>
          <p>Nearby anchor residual, 95th percentile {stability.local_residual_p95_px == null ? "unavailable" : stability.local_residual_p95_px + " px"} · {stability.local_anchor_frames ?? 0} supported frames</p>
          <p>Rectified brightness change, 95th percentile {stability.clear_luma_jump_p95 ?? "unavailable"} · Pixel error {stability.clear_warped_luma_mae_p95 ?? "unavailable"} (0–255)</p>
          <p>Corner movement includes camera motion. The director receives stills and measurements only.</p>
        </details>
      )}
      {active && d?.pending && (
        <p className="mt-3">
          {human(d.pending.tool)} · {compact(d.pending.args)}
        </p>
      )}
      <div className="actions">
        {[...(d?.steps || [])].reverse().map((item, j) => {
          const n = d.steps.length - 1 - j;
          const call = calls[n - 1];
          return (
            <article key={n}>
              <div className="flex gap-2 items-center flex-wrap">
                <b>{String(n + 1).padStart(2, "0")}</b>
                <strong>{human(item.tool)}</strong>
                <small className="ml-auto">
                  {item.origin ||
                    "Tool " +
                      (item.seconds ?? 0).toFixed(2) +
                      " s · Director " +
                      (call?.seconds ?? 0).toFixed(2) +
                      " s"}
                </small>
              </div>
              <p>{compact(item.args)}</p>
              {item.error && <p className="text-amber-800">{item.error}</p>}
              {item.images?.length > 0 && (
                <div className="filmstrip">
                  {item.images.map((im) => {
                    const src =
                      "/api/clips/" + job.key + "/evidence/" + im.file;
                    return (
                      <a
                        key={im.file}
                        target="_blank"
                        rel="noreferrer"
                        href={src}
                      >
                        <img alt={im.label} src={src} />
                        <small>{im.label}</small>
                      </a>
                    );
                  })}
                </div>
              )}
              <details>
                <summary>Tool result</summary>
                <pre>
                  {JSON.stringify(
                    { result: item.result ?? item.error, usage: call },
                    null,
                    2,
                  )}
                </pre>
              </details>
            </article>
          );
        })}
      </div>
    </section>
  );
}
