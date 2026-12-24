import React,{useState,useRef,useEffect} from "react";
import {KeyRound,Eye,EyeOff,ChevronDown,LoaderCircle} from "lucide-react";

export default function ApiSettings({expanded,paid,cap,change,setCap,locked}){

 const [credits,balance]=useState(null);
 const [visible,show]=useState(false),[dirty,edit]=useState(false),[busy,work]=useState(""),[state,set]=useState({});
 const field=useRef(null),inflight=useRef(false);
 async function send(action){
   if(inflight.current)return;
   inflight.current=true;
   work(action||"status");
   try{
     const res=await fetch("/api/provider"+(action?"/"+action:"")+"?paid="+paid,action?{
       method:"POST",redirect:"error",cache:"no-store",
       headers:{"Content-Type":"text/plain","X-AdFusion-Settings":"1"},
       body:action==="save"?field.current.value.trim():""
     }:{cache:"no-store"});
     const data=await res.json();
     if(paid)fetch("/api/billing",{cache:"no-store"}).then(r=>r.json()).then(d=>balance(d.credits)).catch(()=>{});
     set(prev=>({...prev,...data,text:data.message,error:!res.ok,connected:data.connected}));
   }catch{set({error:true,text:"Local Playground unavailable."});}
   finally{inflight.current=false;if(action==="save"&&field.current){field.current.value="";edit(false);show(false);}work("");}
 }
 useEffect(()=>{set({});send("")},[paid]);
 return <details open={expanded} className="provider" onToggle={e=>{if(!e.currentTarget.open){show(false);field.current.value="";edit(false)}}}>
 <summary><KeyRound size={17}/>API configuration <span role="status" className={state.error?"warning":state.connected?"success":""}>{state.text||"Checking local settings…"}</span><ChevronDown size={16}/></summary>
 <div className="providerBody"><fieldset disabled={locked||!!busy}>
 <label className="flex gap-2 items-center mb-3"><input type="checkbox" checked={paid} onChange={e=>change(e.target.checked)}/> Allow Paid Inference</label>
 <p>Experiential Labs · {paid?"gpt-6-luna":"gpt-6-luna:free"} · Account credits {credits==null?"unavailable":"$"+credits.toFixed(8)}</p>
 {paid&&<label>Maximum USD per video <input className="border rounded p-2 my-2" type="number" step="0.01" min="0.01" max="100" value={cap} onChange={e=>setCap(e.target.value)}/></label>}
 {paid&&credits===0&&<p className="warning">No credits available. Check your Experiential Labs payment method and balance.</p>}
 {state.checks && <ul className="mb-3 text-sm">{Object.entries(state.checks).map(([name,result])=><li key={name}><strong>{name}</strong> · {result}</li>)}</ul>}
 <label htmlFor="providerKey">Experiential Labs API key</label>
 <div className="providerRow">
 <div className="secretField"><input ref={field} id="providerKey" type={visible?"text":"password"} autoComplete="off" spellCheck={false} autoCapitalize="none" maxLength={2048} disabled={!!busy} placeholder="Enter a new or replacement key" onChange={e=>{edit(!!e.target.value.trim());}}/>
 <button type="button" className="textbtn" aria-label={visible?"Hide key":"Show key"} onClick={()=>show(!visible)}>{visible?<EyeOff/>:<Eye/>}</button></div>
 <button className="primary" disabled={!dirty||!!busy} onClick={()=>send("save")}>{busy==="save"&&<LoaderCircle className="animate-spin"/>}Save Key</button>
 <button className="secondary" disabled={dirty||!!busy} onClick={()=>send("test")}>{busy==="test"&&<LoaderCircle className="animate-spin"/>}Test Connection</button>
 </div>
 </fieldset>
 <p>Windows-protected key. Save Key and Test Connection each request one synthetic image check on the selected route. {paid?"The check uses account credits separately from the video limit.":"No paid fallback."}</p>
 </div></details>
}
