import ApiSettings from "./ApiSettings";
import Agent from "./Agent";
import Review from "./Review";
import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Upload,
  Film,
  RotateCcw,
  ImagePlus,
  Check,
  Play,
  Pause,
  Maximize,
  Minimize,
  Volume2,
  VolumeX,
  Download,
  Activity,
  ChevronDown,
  Clock3,
  LoaderCircle,
  Monitor,
  ShieldCheck,
  TriangleAlert,
  X,
  ArrowRight,
  Layers,
  ScanLine,
} from "lucide-react";
import "@fontsource-variable/inter/index.css";
import "./style.css";

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok)
    throw Error(
      typeof body.detail === "string"
        ? body.detail
        : "Local request failed. Check the server window.",
    );
  return body;
}
const time = (s) =>
  Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
const pct = (x) => (x == null ? "—" : (x * 100).toFixed(1) + "%");
const url = (job, kind) => "/api/media/" + job.key + "/" + kind;
function Player({ job }) {
  const compared = job.state === "done" && job.direction?.enabled;
  const main = useRef(),
    other = useRef(),
    box = useRef();
  const [t, T] = useState(0),
    [playing, P] = useState(false),
    [mute, M] = useState(false),
    [full, F] = useState(false),
    [mode, Mode] = useState(compared ? "luna" : "result"),
    [error, E] = useState("");
  const paired = job.state === "done";
  const dur = job.meta.duration;
  function pause() {
    main.current?.pause();
    other.current?.pause();
    P(false);
  }
  function seek(value) {
    const s = Number(value);
    T(s);
    for (const v of [main.current, other.current])
      if (v?.readyState) v.currentTime = s;
  }
  async function play() {
    E("");
    try {
      if (main.current.ended) seek(0);
      if (other.current) other.current.currentTime = main.current.currentTime;
      await Promise.all([main.current.play(), other.current?.play()]);
      P(true);
    } catch {
      pause();
      E("Could not start playback. Retry once the clips load.");
    }
  }
  useEffect(() => {
    let id;
    function tick() {
      const a = main.current,
        b = other.current;
      if (a && !a.paused) {
        T(a.currentTime);
        if (b && b.readyState >= 2 && !b.seeking) {
          const diff = a.currentTime - b.currentTime;
          if (Math.abs(diff) > 0.075) b.currentTime = a.currentTime;
          b.playbackRate = Math.abs(diff) > 0.02 ? 1 + diff * 0.35 : 1;
        }
      }
      id = requestAnimationFrame(tick);
    }
    tick();
    const fs = () => F(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", fs);
    return () => {
      cancelAnimationFrame(id);
      document.removeEventListener("fullscreenchange", fs);
    };
  }, []);
  const toggle = () => (playing ? pause() : play());
  return (
    <div ref={box} className="player">
      <div className={"screen " + (paired ? "pair" : "")}>
        <div>
          <video
            ref={main}
            muted={mute}
            onEnded={() => {
              pause();
              T(dur);
            }}
            onError={() =>
              E("Playback unavailable. Use an H.264 MP4 in Chrome or Edge.")
            }
            src={url(job, compared && mode === "luna" ? "result" : "original")}
            playsInline
            onClick={toggle}
          />
          <span>
            {compared && mode === "luna" ? "Stable V0.3.5" : "Original"}
          </span>
        </div>
        {paired && (
          <div>
            <video
              ref={other}
              key={mode}
              onLoadedMetadata={(e) =>
                (e.target.currentTime = main.current.currentTime)
              }
              src={url(job, mode)}
              muted
              playsInline
              onClick={toggle}
            />
            <select
              aria-label="Processed view"
              value={mode}
              onChange={(e) => {
                pause();
                Mode(e.target.value);
              }}
            >
              {compared && (
                <option value="luna">
                  {job.direction.output === "original"
                    ? "Luna · No ad"
                    : job.direction.status === "Stable fallback"
                      ? "Luna · Fallback"
                      : "Stable + Luna"}
                </option>
              )}
              <option value="result">
                {job.mode === "agent" ? job.agent?.model || "Autonomous director" : "Stable V0.3.5"}
              </option>
              <option value="tracking">Tracking</option>
              <option value="mask">Segmentation</option>
            </select>
          </div>
        )}
      </div>
      {error && <div role="alert">{error}</div>}
      <div className="controls flex items-center gap-4">
        <button aria-label={playing ? "Pause" : "Play"} onClick={toggle}>
          {playing ? <Pause /> : <Play fill="currentColor" />}
        </button>
        <span>
          {time(t)} / {time(dur)}
        </span>
        <input
          aria-label="Seek"
          type="range"
          min="0"
          max={dur}
          step="0.001"
          value={t}
          onChange={(e) => seek(e.target.value)}
        />
        {job.meta.audio && (
          <button
            aria-label={mute ? "Unmute" : "Mute"}
            onClick={() => M(!mute)}
          >
            {mute ? <VolumeX /> : <Volume2 />}
          </button>
        )}
        <button
          aria-label="Fullscreen"
          onClick={() =>
            full ? document.exitFullscreen() : box.current.requestFullscreen()
          }
        >
          {full ? <Minimize /> : <Maximize />}
        </button>
      </div>
    </div>
  );
}
function Illustration() {
  return (
    <svg className="illu" viewBox="0 0 168 108" fill="none" aria-hidden="true">
      <g transform="rotate(-12 80 55)">
        <rect
          x="31"
          y="17"
          width="96"
          height="72"
          rx="9"
          fill="#e4e9e7"
          stroke="#c5d1cd"
        />
        <path d="M38 26h82v54H38z" fill="#f7f9f8" />
      </g>
      <rect
        x="37"
        y="18"
        width="101"
        height="75"
        rx="8"
        fill="#fff"
        stroke="#aec6be"
      />
      <clipPath id="land">
        <rect x="43" y="24" width="89" height="63" rx="4" />
      </clipPath>
      <g clipPath="url(#land)">
        <path fill="#d7f4ec" d="M43 24h89v63H43z" />
        <circle fill="#ffa673" cx="104" cy="43" r="10" />
        <path d="M42 76l24-30 27 28 21-19 22 17v18H42" fill="#74c4ae" />
        <path d="M42 67l25-8 26 12 19-5 24 9v16H42" fill="#238574" />
        <path d="M42 84l21-14 25 10 48-13v22H42" fill="#19584f" />
      </g>
      <g stroke="#143f38" strokeWidth="2.7" strokeLinecap="round">
        <path d="M32 30V13h18m76 0h17v17M32 81v17h18m76 0h17V81" />
      </g>
      <circle cx="86" cy="55" r="15" fill="#fff" />
      <path d="M82 48v14l11-7z" fill="#183e35" />
    </svg>
  );
}
function Geometry({ job }) {
  const [view, setView] = useState("grid");
  const g = job.geometry;
  const modes = {
    grid: [
      "Perspective grid",
      "The grid extends the poster edges over the selected wall.",
    ],
    depth: [
      "Estimated depth",
      "Warmer colors indicate nearer surfaces. Depth is relative.",
    ],
    planes: [
      "Wall planes",
      "Colors group supported wall patches. P" + g.plane + " holds the poster.",
    ],
    orientation: [
      "Surface orientation",
      "Arrows show the image direction of outward normals. A dot indicates a front-facing estimate.",
    ],
    quad: [
      "Final quadrilateral",
      "Corners 1–4 follow the artwork clockwise on the reference frame.",
    ],
    confidence: ["Geometry confidence", g.method],
  };
  return (
    <details className="card diag">
      <summary className="flex items-center gap-3">
        <Activity />
        Wall geometry
        <ChevronDown className="ml-auto" />
      </summary>
      <div className="inside">
        <div className="flex flex-wrap items-center gap-4 justify-between mb-4">
          <select
            aria-label="Geometry view"
            className="border rounded-lg px-3 py-2"
            value={view}
            onChange={(e) => setView(e.target.value)}
          >
            {Object.entries(modes).map(([k, [name]]) => (
              <option key={k} value={k}>
                {name}
              </option>
            ))}
          </select>
          <span className="text-sm">
            {g.confidence} confidence ·{" "}
            {g.adjusted ? "Perspective applied" : "Original placement retained"}
          </span>
        </div>
        {view === "confidence" ? (
          <dl>
            {[
              ["Orientation evidence", g.method],
              ["Camera estimate", g.intrinsics],
              ["Focal length in analysis pixels", g.focal_px.toFixed(1)],
              [
                "Corner change under focal variation",
                g.focal_sensitivity_px.toFixed(1) + " px",
              ],
              [
                "Wall normal in camera coordinates",
                g.normal.map((n) => n.toFixed(3)).join(", "),
              ],
              [
                "Depth inference",
                g.runtime.adapter + " · " + g.runtime.seconds.toFixed(2) + " s",
              ],
              [
                "Peak depth process memory",
                Math.round(g.runtime.peak_ram_mb) + " MB",
              ],
            ].map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
        ) : (
          <a href={url(job, view)} target="_blank" rel="noreferrer">
            <img
              className="w-full rounded-xl"
              src={url(job, view)}
              alt={modes[view][0]}
            />
          </a>
        )}
        <p>
          {modes[view][1]} Confidence describes agreement between cues. Camera
          calibration and absolute distances are unknown.
        </p>
      </div>
    </details>
  );
}
function Diagnostics({ job }) {
  let d = job || {};
  const values = [
    ["Processing time", d.seconds != null ? d.seconds.toFixed(2) + " s" : "—"],
    ["Processing FPS", d.fps?.toFixed(2)],
    ["Peak Python memory", d.memory && Math.round(d.memory) + " MB"],
    ["Placement confidence¹", pct(d.confidence)],
    ["Median tracking RMS", d.error != null ? d.error.toFixed(3) + " px" : "—"],
    ["Mean visibility", pct(d.visibility)],
    ["Mean occlusion", pct(d.occlusion)],
    ["Peak occlusion", pct(d.peak)],
    ["Person model calls", d.calls],
    ["Tracking method", d.method],
    [
      "Stable engine time",
      d.direction?.engine_seconds != null
        ? d.direction.engine_seconds.toFixed(2) + " s"
        : "—",
    ],
    [
      "Corner acceleration p95",
      (d.direction?.stable ?? d.agent?.attempts?.at(-1)?.measurements)
        ?.corners_p95_px != null
        ? (
            d.direction?.stable ?? d.agent?.attempts?.at(-1)?.measurements
          ).corners_p95_px.toFixed(3) + " px/frame²"
        : "—",
    ],
    [
      "Correction change p95",
      (d.direction?.stable ?? d.agent?.attempts?.at(-1)?.measurements)
        ?.correction_p95_px != null
        ? (
            d.direction?.stable ?? d.agent?.attempts?.at(-1)?.measurements
          ).correction_p95_px.toFixed(3) + " px/frame"
        : "—",
    ],
  ];
  return (
    <details className="card diag">
      <summary className="flex items-center gap-3">
        <Activity />
        Technical diagnostics
        <ChevronDown className="ml-auto" />
      </summary>
      <div className="inside">
        {d.reason && <p className="mb-4">Reason · {d.reason}</p>}
        <dl>
          {values.map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v ?? "—"}</dd>
            </div>
          ))}
        </dl>
        <p>
          ¹ Proxy based on median tracking consensus × mean visibility. This is
          not a calibrated probability. Memory excludes FFmpeg. Corner
          acceleration includes real camera motion. Correction change measures
          frame-to-frame variation in the stabilization adjustment. Neither is
          independent drift ground truth.
        </p>
        {d.state === "done" && (
          <div className="flex flex-wrap gap-4 mt-4">
            {["tracking", "mask"].map((k) => (
              <a key={k} href={url(d, k)} target="_blank" rel="noreferrer">
                {k === "tracking" ? "Tracking" : "Segmentation"} preview ↗
              </a>
            ))}
          </div>
        )}
      </div>
    </details>
  );
}
function App() {
  const [engine, setEngine] = useState("stable");
  const [spatial,setSpatial]=useState(false);
  const [limit, setLimit] = useState(10);
  const [opened,setOpened]=useState(false);
  const [paid,setPaid]=useState(false),[cap,setCap]=useState("0.50");
  useEffect(()=>{fetch("/api/billing?default_only=true",{cache:"no-store"}).then(r=>r.json()).then(d=>{if(d.paid&&sessionStorage.lunaPaid!=="off"){setPaid(true);allow(false)}}).catch(()=>{})},[]);
  const [consent, allow] = useState(false);
  const [job, J] = useState(null),
    [name, N] = useState(""),
    [ad, A] = useState(null),
    [drag, D] = useState(false),
    [err, E] = useState(""),
    [pending, B] = useState(false),
    [src, S] = useState("/api/alto");
  const file = useRef(),
    art = useRef();
  const state = job?.state,
    done = state === "done",
    running = ["running", "queued"].includes(state),
    busy = pending || running;
  useEffect(() => {
    if (!ad) {
      S("/api/alto");
      return;
    }
    const u = URL.createObjectURL(ad);
    S(u);
    return () => URL.revokeObjectURL(u);
  }, [ad]);
  useEffect(() => {
    if (!running) return;
    let stopped = false,
      id;
    async function poll() {
      try {
        const x = await request("/api/clips/" + job.key);
        if (!stopped) {
          J(x);
          E("");
        }
      } catch (e) {
        if (!stopped) E("Connection interrupted. Retrying local engine…");
      }
      if (!stopped) id = setTimeout(poll, 400);
    }
    poll();
    return () => {
      stopped = true;
      clearTimeout(id);
    };
  }, [running, job?.key]);
  async function upload(f) {
    if (!f || busy || job) return;
    E("");
    B(true);
    const data = new FormData();
    data.append("video", f);
    try {
      J(await request("/api/clips", { method: "POST", body: data }));
      N(f.name);
    } catch (e) {
      E(e.message);
    } finally {
      B(false);
      file.current.value = "";
    }
  }
  async function generate() {
    B(true);
    E("");
    const data = new FormData();
    data.append("mode", engine);
    data.append("limit", String(limit));
    if(engine==="agent")data.append("spatial",String(spatial));
    data.append("consent", String(consent));
    if(engine!=="stable"&&paid){data.append("paid","true");data.append("cap",cap)}
    if (ad) data.append("art", ad);
    try {
      await request("/api/clips/" + job.key + "/generate", {
        headers:{"X-AdFusion-Generate":"1"},
        method: "POST",
        body: data,
      });
      J({ ...job, mode: engine, state: "queued", stage: "Starting" });
    } catch (e) {
      E(e.message);
    } finally {
      B(false);
    }
  }
  async function reset() {
    const key = job?.key;
    allow(false);
    J(null);
    N("");
    A(null);
    E("");
    if (key)
      await request("/api/clips/" + key, { method: "DELETE" }).catch(() =>
        E("The previous files are still on disk."),
      );
  }
  const meta = job?.meta;
  return (
    <>
      <header>
        <div className="wrap flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="logo">
              <Layers />
            </div>
            <strong>AdFusion</strong>
            <span className="version">v0.3.5</span>
          </div>
          <div className="local flex items-center gap-2">
            <i />{" "}
            {engine === "stable"
              ? "Local engine"
              : engine === "agent"
                ? "Local render · AI director"
                : "Local render · Cloud review"}
          </div>
        </div>
      </header>
      <main className="wrap">
        <div className="titlerow flex items-center justify-between gap-3">
          <h1>Research playground</h1>
          <button
            className="textbtn"
            disabled={busy || (!job && !ad && !err)}
            onClick={reset}
          >
            <RotateCcw />
            Reset
          </button>
        </div>
        <ApiSettings expanded={opened} key={String(paid)} paid={paid} cap={cap} locked={busy||Boolean(job&&state!=="ready")} change={v=>{setOpened(true);sessionStorage.lunaPaid=v?"on":"off";setPaid(v);allow(false)}} setCap={v=>{setCap(v);allow(false)}} />
        <div className="engineRow">
          <div className="switcher" role="group" aria-label="Engine mode">
            {[
              ["stable", "Stable V0.3.5"],
              ["luna", "Stable V0.3.5 + Luna reviewer"],
              ["agent", "Stable V0.3.5 + Autonomous director"],
            ].map(([id, label]) => (
              <button
                key={id}
                type="button"
                aria-pressed={engine === id}
                disabled={busy || Boolean(job && state !== "ready")}
                onClick={() => {
                  setEngine(id);
                  allow(false);
                }}
              >
                {label}
              </button>
            ))}
          </div>
          <p>
            {engine === "stable"
              ? "Wall placement · Fully local"
              : engine === "agent"
                ? "Autonomous Luna · "+(paid?"Paid":"Free")
                : "Luna reviewer · Up to 3 requests"}
          </p>
        </div>
        <div className="layout">
          <section className="card media flex flex-col">
            <div className="sectiontitle flex items-center gap-2">
              <Film />
              {done ? "Compare videos" : "Source video"}
              {meta && (
                <span className="ml-auto text-xs font-normal">
                  {meta.width} × {meta.height} · {meta.fps} fps
                </span>
              )}
            </div>
            <input
              hidden
              ref={file}
              id="video"
              type="file"
              accept=".mp4,video/mp4"
              onChange={(e) => upload(e.target.files[0])}
            />
            {job ? (
              <>
                <Player key={job.key + done} job={job} />
                {meta.original_duration && (
                  <p className="mt-3 text-sm text-emerald-800 flex gap-2 items-center">
                    <Clock3 />
                    Using the first {meta.duration.toFixed(2)} s of{" "}
                    {meta.original_duration.toFixed(2)} s. Your original file is
                    unchanged.
                  </p>
                )}
                <div className="filename flex gap-2 items-center">
                  <Film />
                  <span className="truncate">{name}</span>
                  <span className="ml-auto shrink-0">
                    {meta.duration.toFixed(2)} s ·{" "}
                    {meta.audio ? "AAC" : "Silent"}
                  </span>
                </div>
              </>
            ) : (
              <div
                className={"drop " + (drag ? "drag" : "")}
                onDragOver={(e) => {
                  e.preventDefault();
                  D(true);
                }}
                onDragLeave={() => D(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  D(false);
                  upload(e.dataTransfer.files[0]);
                }}
                onClick={() => file.current.click()}
              >
                <Illustration />
                <h2>{pending ? "Preparing video…" : "Drop a video here"}</h2>
                <p>MP4 · Up to 720p · Longer videos use the first 20 seconds</p>
                <button
                  className="secondary"
                  disabled={busy}
                  onClick={(e) => {
                    e.stopPropagation();
                    file.current.click();
                  }}
                >
                  <Upload />
                  Browse files
                </button>
              </div>
            )}
          </section>
          <section className="card artwork flex flex-col">
            <div className="sectiontitle flex items-center gap-2">
              <ImagePlus />
              Advertisement
            </div>
            <div className="creative">
              <img src={src} alt="Advertisement preview" />
              <div className="min-w-0">
                <strong className="truncate block">
                  {ad ? ad.name : "ALTO"}
                </strong>
                <p>{ad ? "Custom artwork" : "Default artwork"}</p>
              </div>
              {ad ? (
                <button
                  disabled={busy || (!!job && state !== "ready")}
                  aria-label="Restore ALTO"
                  onClick={() => A(null)}
                >
                  <X />
                </button>
              ) : (
                <Check className="ml-auto" />
              )}
            </div>
            <input
              hidden
              id="art"
              type="file"
              ref={art}
              accept="image/png,image/jpeg"
              onChange={(e) => {
                A(e.target.files[0] || null);
                E("");
                e.target.value = "";
              }}
            />
            <button
              className="secondary w-full"
              disabled={busy || (!!job && state !== "ready")}
              onClick={() => art.current.click()}
            >
              <Upload />
              Upload image
            </button>
            <p className="hint">Opaque PNG or JPG</p>
            {engine === "agent" && (!job || state === "ready") && (
              <label className="flex mt-4 justify-between text-sm items-center">
                Action budget
                <select
                  aria-label="Action budget"
                  className="border rounded-lg p-2"
                  value={limit}
                  onChange={(e) => setLimit(Number(e.target.value))}
                >
                  {[5, 8, 10, 12, 16].map((k) => (
                    <option key={k} value={k}>
                      {k} requests
                    </option>
                  ))}
                </select>
              </label>
            )}
            {engine==="agent"&&(!job||state==="ready")&&<label className="permission"><input type="checkbox" checked={spatial} onChange={e=>{setSpatial(e.target.checked);allow(false)}}/>Experimental 3D Recovery · Research previews after 2D failure. Full camera 16:9 only, width ≥960. Unverified anchors stay hidden.</label>}
            {engine !== "stable" && (!job || state === "ready") && (
              <label className="permission">
                <input
                  type="checkbox"
                  checked={consent}
                  onChange={(e) => allow(e.target.checked)}
                />
                I can share selected frames, artwork previews and diagnostics
                with Experiential Labs {paid?"using paid Luna up to $"+cap:"using free Luna"} for this clip. No audio is sent. The
                provider may retain images.
              </label>
            )}
            <div className="mt-auto pt-5">
              {running && (
                <div role="status">
                  <div className="flex justify-between gap-1">
                    <b>{job.stage}</b>
                    <span>{(job.seconds || 0).toFixed(1)} s</span>
                  </div>
                  {job.total > 0 && (
                    <>
                      <progress max={job.total} value={job.current} />
                      <small>
                        {job.current} / {job.total} frames
                      </small>
                    </>
                  )}
                </div>
              )}
              {running && engine === "agent" ? (
                <button
                  type="button"
                  className="secondary mt-3 w-full"
                  disabled={job.cancel}
                  onClick={async () => {
                    try {
                      await request("/api/clips/" + job.key + "/stop", {
                        method: "POST",
                      });
                    } catch (e) {
                      E(e.message);
                    }
                  }}
                >
                  {job.cancel ? "Stopping…" : "Stop execution"}
                </button>
              ) : done ? (
                <>
                  <p className="success">
                    <Check />
                    Complete in {job.seconds.toFixed(1)} s
                  </p>
                  <a
                    className="primary"
                    href={url(job, "result") + "?download=true"}
                    download
                  >
                    <Download />
                    {job.direction?.enabled
                      ? "Download stable"
                      : "Download video"}
                  </a>
                  {job.direction?.enabled && (
                    <a
                      className="secondary mt-2 w-full"
                      download
                      href={url(job, "luna") + "?download=true"}
                    >
                      <Download />
                      {job.direction.output === "original"
                        ? "Download no-ad version"
                        : "Download Luna version"}
                    </a>
                  )}
                </>
              ) : job?.reason ? (
                <button className="primary" onClick={reset}>
                  Test another video
                  <ArrowRight />
                </button>
              ) : (
                <button
                  className="primary"
                  disabled={
                    state !== "ready" ||
                    busy ||
                    (engine !== "stable" && !consent) || (engine!=="stable"&&paid&&!(Number(cap)>0&&Number(cap)<=100))
                  }
                  onClick={generate}
                >
                  {running ? (
                    <>
                      <LoaderCircle className="animate-spin" />
                      Processing
                    </>
                  ) : (
                    <>
                      <ScanLine />
                      Generate
                    </>
                  )}
                </button>
              )}
            </div>
          </section>
        </div>
        {(err || job?.reason) && (
          <div role="alert" className="alert">
            <TriangleAlert />
            <div>
              <strong>
                {state === "stopped"
                  ? "Execution stopped"
                  : state === "rejected"
                    ? "No suitable placement"
                    : state === "failed"
                      ? "Processing failed"
                      : "Check your input"}
              </strong>
              <p>{err || job.reason}</p>
              {state === "failed" && engine !== "agent" && (
                <a href={url(job, "report")} download>
                  Download failure report ↓
                </a>
              )}
              {state === "rejected" && (
                <p>
                  Try a continuous shot with a clear wall and stable background
                  details. No ad was inserted.
                </p>
              )}
            </div>
          </div>
        )}
        <Agent job={job} />
        <Review job={job} />
        {job?.surface && (
          <details className="card diag" open={state === "rejected"}>
            <summary className="flex items-center gap-3">
              <Activity />
              Surface Discovery
              <ChevronDown className="ml-auto" />
            </summary>
            <div className="inside">
              <div className="flex flex-wrap gap-5 mb-4 text-sm">
                {[
                  ["#269440", "Wall"],
                  ["#d44242", "Excluded"],
                  ["#dbad00", "Candidates"],
                  ["#176aff", "Selected"],
                ].map(([color, label]) => (
                  <span key={label} className="flex items-center gap-2">
                    <span
                      style={{
                        backgroundColor: color,
                        width: 12,
                        height: 12,
                        borderRadius: 3,
                      }}
                    />
                    {label}
                  </span>
                ))}
              </div>
              <a href={url(job, "surface")} target="_blank" rel="noreferrer">
                <img
                  src={url(job, "surface")}
                  className="w-full rounded-xl"
                  alt="Wall regions and candidate poster outlines on the reference frame"
                />
              </a>
              <p>
                Reference frame · {job.surface.planes} wall regions ·{" "}
                {job.surface.candidates.length} sample candidates
              </p>
              {Object.entries(job.surface.reasons).map(([reason, count]) => (
                <div
                  key={reason}
                  className="flex justify-between gap-3 mt-2 text-sm"
                >
                  <span>{reason}</span>
                  <strong>{count.toLocaleString()}</strong>
                </div>
              ))}
            </div>
          </details>
        )}
        {job?.geometry && <Geometry job={job} />}
        <Diagnostics job={job} />
        <footer className="flex justify-between gap-4 flex-wrap">
          <span>
            <ShieldCheck />
            {engine === "stable"
              ? "Files stay on this computer"
              : "Only authorized stills and diagnostics leave this computer"}
          </span>
          <span>
            <Monitor />
            H.264 MP4 · Constant frame rate · Upright pixels
          </span>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
