import React from "react";

function Inspection({job,check,stage}) {
  const m=check.metrics;
  if(!m?.dimensions) return null;
  const url=file=>"/api/clips/"+job.key+"/evidence/"+file;
  const events=m.anomalies||[];
  const target=i=>stage+check.candidate+"-event-"+i;
  return <section className="quality">
    <h3>{stage} · {check.candidate} · {m.passed?"Local checks passed":"Release blocked"}</h3>
    <div className="quality-grid">{Object.entries(m.dimensions).map(([label,state])=>
      <div key={label}>{label}<strong data-state={state}>{state.replace("_"," ")}</strong></div>)}</div>
    <p>{m.wall_pairs} measured pairs · {m.stationary_pairs} stationary estimates · {m.drift_samples} long pairs · 12-frame p95 {m.drift_12f_p95_px??"unknown"} px</p>
    <p>{m.event_count} flags · Peak brightness change {m.peak_brightness} · Dominant change {m.dominant_hz?.toFixed(2)??"—"} Hz</p>
    <div className="severity" title="Gray means no flagged event. Amber and red indicate increasing severity.">
      {m.timeline.map((v,i)=><span key={i} data-level={v}/>)}
    </div>
    {m.missing.length>0 && <p>Missing evidence for {m.missing.join(", ")}. Investigate another reference or interval.</p>}
    {events.map(e=><details key={target(e.frame)}>
      <summary>{e.seconds.toFixed(2)} s · {e.kind} · {e.severity} · frame {e.frame}</summary>
      <p>Possible cause — {e.possible_cause}. Confidence {e.confidence}. Try {e.recovery.join(", ")}.</p>
      <p>Source / edit / rectified / tracking / mask</p>
      <a href={url(e.sheet)} target="_blank" rel="noreferrer"><img loading="lazy" src={url(e.sheet)} alt="Consecutive diagnostic frames"/></a>
    </details>)}
    {m.outside_risk && <a href={url(m.outside_risk.sheet)} target="_blank" rel="noreferrer">Outside proof · frame {m.outside_risk.frame} ↗</a>}
    <p><a download href={url(m.measurements)}>Download frame measurements ↓</a></p>
  </section>
}

export default function Quality({job}) {
  const d=job.agent;
  if(!d)return null;
  return <div>
    <h2>Visual quality inspection</h2>
    <p>{d.category||d.phases?.at(-1)?.state||"Waiting for a validated candidate"}</p>
    {d.proofs?.map(c=><Inspection job={job} stage="Proof" check={c} key={c.candidate}/>)}
    {d.full_checks?.map((c,i)=><Inspection job={job} stage="Export" check={c} key={i}/>)}
    {d.phases?.length>0 && <details><summary>Decision history</summary>{d.phases.map((p,i)=><p key={i}>{p.candidate} · {p.state} {p.action} {p.reason} {p.via}</p>)}</details>}
  </div>
}
