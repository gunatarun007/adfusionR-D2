import React from "react";

export default function Review({ job }) {
  const d = job?.direction;
  if (!d) return null;
  const url = (kind) => "/api/media/" + job.key + "/" + kind;
  const plan = d.plan;
  const calls = d.calls;
  const ranks = ["preferred", "acceptable", "uncertain", "avoid"];
  const ids = Object.keys(d.candidates || {}).sort(
    (a, b) => ranks.indexOf(plan?.[a]) - ranks.indexOf(plan?.[b]),
  );
  const interval = (span) =>
    span
      ? span.map((i) => (i / job.meta.fps).toFixed(2)).join(" – ") + " s"
      : "—";
  const description = {
    original:
      "The right pane shows the original with no ad. The stable render is preserved.",
    result: "Both panes use the same verified stable file.",
    directed:
      "A second V0.3.5 render covers the approved interval. The rest shows the original.",
  };
  const stats = d.stable || {};
  return (
    <section className="card review">
      <div className="flex gap-3 justify-between items-center flex-wrap">
        <h2>
          {d.enabled ? "Luna review" : "Stable V0.3.5"} <span>{d.status}</span>
        </h2>
        <a href={url("report")} download>
          Download report ↓
        </a>
      </div>
      {d.stable_reason && (
        <p>
          V0.3.5 stopped during <b>{d.engine_stage}</b>. {d.stable_reason}
        </p>
      )}
      {d.reason && d.reason !== d.stable_reason && (
        <p className="mt-3">{d.reason}</p>
      )}
      {d.enabled && d.output && <p>{description[d.output]}</p>}
      {d.enabled && !d.output && (
        <p>
          No validated render was available. Scene advice cannot override the
          engine.
        </p>
      )}
      <dl className="reviewstats">
        {[
          ["Wall regions", stats.planes],
          ["Proposals shown", stats.proposals],
          ["Geometry", stats.geometry],
          ["Engine time", d.engine_seconds?.toFixed(2) + " s"],
          ["Credits after call (est.)",calls.at(-1)?.remaining==null?"—":"$"+calls.at(-1).remaining.toFixed(8)],
          ["Luna calls",calls.length],["Tokens",calls.reduce((n,c)=>n+(c.input_tokens||0)+(c.output_tokens||0),0)],
          ["API cost", d.usd === null ? "Unconfirmed" : "$" + d.usd.toFixed(9)],
        ].map(([name, v]) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>{v ?? "—"}</dd>
          </div>
        ))}
      </dl>
      {plan && (
        <div className="reviewbody">
          {ids.length > 0 && (
            <a href={url("ranked")} target="_blank" rel="noreferrer">
              <img src={url("ranked")} alt="Numbered V0.3.5 wall proposals" />
            </a>
          )}
          <div>
            <h3>Scene and placement</h3>
            <p>
              {plan.wall} · {plan.reason}
            </p>
            <p>Suggested action · {plan.suggestion}</p>
            <p>Suggested interval · {interval(d.intervals[plan.interval])}</p>
            {d.attempted && <p>Refinement tried · {interval(d.attempted)}</p>}
            {d.active && <p>Active interval · {interval(d.active)}</p>}
            <div className="pills">
              {ids.map((k) => (
                <span key={k} className={d.selected === k ? "selected" : ""}>
                  {k} · {plan[k]}
                  {d.selected === k ? " · stable" : ""}
                </span>
              ))}
            </div>
            {ids.length > 0 && (
              <p>
                Rankings are advisory. Only the engine can validate and project
                a poster.
              </p>
            )}
          </div>
        </div>
      )}
      {calls.length > 0 && (
        <details className="trace" open>
          <summary>Decision history · {d.model}</summary>
          {calls.map((c, i) => (
            <div key={i}>
              <strong>{c.stage}</strong>
              <p>
                {c.answer?.decision || c.answer?.wall || "Unavailable"} ·{" "}
                {c.answer?.reason || d.reason}
              </p>
              <small>
                {c.images} images · {c.input_tokens ?? "—"} input /{" "}
                {c.output_tokens ?? "—"} output tokens · {c.seconds.toFixed(2)}{" "}
                s
              </small>
            </div>
          ))}
        </details>
      )}
      {d.enabled && stats.tracking && (
        <p className="mt-3">
          Stable measurements · {stats.tracking} · {stats.rms_px.toFixed(3)} px
          median fit error · {(100 * stats.peak_occlusion).toFixed(1)}% peak
          occlusion at frame {stats.peak_frame}. {stats.projection}. Luna’s
          visual judgments are advisory.
        </p>
      )}
      {d.alternate && (
        <p>
          Interval geometry · {d.alternate.geometry} · Tracking RMS{" "}
          {d.alternate.rms_px?.toFixed(3)} px · Mean occlusion{" "}
          {(100 * d.alternate.mean_occlusion).toFixed(1)}%
        </p>
      )}
    </section>
  );
}
