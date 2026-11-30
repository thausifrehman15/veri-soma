"""English-only preview of the same image and its Qwen2-VL predictions."""
PAGE=r'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Go2 Pure VLM Vision</title>
<style>body{margin:0;background:#111820;color:#eaf0f5;font:15px system-ui;padding:20px}main{max-width:1100px;margin:auto}
h1{font-size:25px;margin:4px 0 12px}#status,small{color:#afc0cf;line-height:1.6}#viewport{position:relative;background:#080c10;border-radius:10px;overflow:hidden}
#frame{display:block;width:100%;height:auto;max-height:65vh;object-fit:contain}#overlay{position:absolute;inset:0;pointer-events:none}
.box{position:absolute;box-sizing:border-box;border:2px solid;border-radius:2px}.name{position:absolute;left:-2px;padding:2px 5px;white-space:nowrap;
font-size:13px;font-weight:700;color:#06101b;border-radius:3px;max-width:300px;overflow:hidden;text-overflow:ellipsis}.where{display:block;font-size:11px;font-weight:500}
#legend{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.tag{padding:4px 9px;border:1px solid;border-radius:16px}.notice{padding:12px;border:1px solid #465c6e;border-radius:8px;line-height:1.6}
table{width:100%;border-collapse:collapse;margin:12px 0}th,td{text-align:left;padding:8px;border-bottom:1px solid #31404f;font-size:13px}.table-wrap{overflow:auto}
#error{color:#ffc2a8;white-space:pre-wrap}.panels{display:grid;grid-template-columns:1fr 1fr;gap:16px}h2{font-size:17px;margin:10px 0}
#live-frame{display:block;width:100%;max-height:65vh;object-fit:contain;background:#080c10;border-radius:10px}.panel-note{font-size:12px;color:#afc0cf}
@media(max-width:850px){.panels{grid-template-columns:1fr}}</style>
<main><h1>Go2 Pure VLM Vision</h1><p id="live-status">Waiting for the camera...</p>
<div class="panels"><section><h2>Live camera</h2><img id="live-frame" src="/stream/live.mjpg" alt="Continuous live camera">
<p class="panel-note">Continuous preview. No old boxes are placed on newer camera frames.</p></section>
<section><h2>Latest analyzed frame</h2><p id="status">Waiting for Qwen2-VL...</p>
<label><input id="raw-mode" type="checkbox"> Show raw VLM predictions</label><p id="stability-status" class="panel-note">Waiting for the first prediction...</p>
<div id="viewport"><img id="frame" alt="Waiting for a recognized frame"><div id="overlay"></div></div>
<p class="panel-note">VLM boxes refer only to this frozen source image.</p></section></div>
<div id="legend"></div><p id="scene">VLM objects: waiting</p><p id="door-status">Door: waiting for recognition</p><p id="error"></p>
<div class="notice"><strong>Recognition: Qwen2-VL only.</strong> Boxes are predicted by the VLM and have not been verified.
Current valid predictions are shown immediately. Tentative / repeated labels describe temporal agreement, not accuracy. Small same-class box jitter may be smoothed. View-local IDs are not SLAM landmarks.
No calibrated confidence score is available.<br>Visual directions refer to the image and assume a front-facing camera.
Range and robot-frame XYZ are unknown.<br><strong>Navigation: NOT READY. Movement: DISABLED.</strong>
A visible door may be closed or lead to another room. Depth / LiDAR, calibration, synchronization, SLAM and clearance checks are still required.</div>
<div class="table-wrap"><table><thead><tr><th>Object</th><th>Visual position</th><th>Range</th><th>Model box</th></tr></thead><tbody id="positions"></tbody></table></div>
<details><summary>Per-frame timing breakdown</summary><table><tbody id="timings"></tbody></table>
<small>GPU backend stages are inside HTTP time. Vision and image prefill are inside prompt time. Residual is an estimate; do not add overlapping rows.</small></details>
<small>Live video and VLM recognition update independently. Colors are fixed by category. Instance numbers apply to one analyzed frame only.</small></main>
<script>
let last=-1,current=null,loading=-1,fresh=false;
const frame=document.querySelector('#frame'),viewport=document.querySelector('#viewport'),overlay=document.querySelector('#overlay');
function shown(r){return document.querySelector('#raw-mode').checked?r.detections||[]:r.display_detections??r.detections??[];}
function english(value){return typeof value==='string'&&/^[\x20-\x7E]*$/.test(value)?value:'Unknown';}
function doorText(d){d=d||{};return {searching_for_door:'Door: not recognized in this observation',
door_unlocalized:'Door: recognized, position unknown | No exit proposal',
door_candidate:'Door candidate: '+(d.consecutive_observations||0)+'/'+(d.required_observations||3)+' observations',
awaiting_navigation:'Door: repeated image candidate | Exit through door: PROPOSED, NOT EXECUTABLE',
observation_unavailable:'Door: current observation unavailable'}[d.state]||'Door: unknown';}
function draw(){overlay.replaceChildren();if(!current||!fresh)return;const r=current.result;
const scale=Math.min(viewport.clientWidth/r.width,viewport.clientHeight/r.height),w=r.width*scale,h=r.height*scale;
const ox=(viewport.clientWidth-w)/2,oy=(viewport.clientHeight-h)/2;
for(const d of shown(r)){const b=d.bbox_normalized;if(!b)continue;
let box=document.createElement('div');box.className='box';box.dataset.label=d.label;box.dataset.color=d.color;
const y=oy+b[1]*h;Object.assign(box.style,{left:ox+b[0]*w+'px',top:y+'px',width:(b[2]-b[0])*w+'px',height:(b[3]-b[1])*h+'px',borderColor:d.color});
let name=document.createElement('span');name.className='name';name.style.background=d.color;name.style.top=y-oy<48?'0px':'-43px';name.textContent=english(d.label);
let where=document.createElement('span');where.className='where';where.textContent=english(d.position?.visual_direction)+' | range unknown';name.append(where);box.append(name);overlay.append(box);}}
new ResizeObserver(draw).observe(viewport);
function details(r){let groups=new Map();for(const d of shown(r)){const item=groups.get(d.label)||{n:0,color:d.color};item.n++;groups.set(d.label,item);}
const legend=document.querySelector('#legend');legend.replaceChildren();for(const [label,g]of groups){let tag=document.createElement('span');tag.className='tag';tag.style.color=g.color;tag.style.borderColor=g.color;tag.textContent=english(label)+' x '+g.n;legend.append(tag);}
if(!groups.size)legend.textContent=r.display_stability?.pending?'Confirming candidates; raw predictions are available':r.status==='ok'?'No displayed objects':'No current recognition';
document.querySelector('#scene').textContent=(document.querySelector('#raw-mode').checked?'Raw VLM objects: ':'Filtered display objects: ')+([...groups.keys()].map(english).join(' / ')||'None');
const stability=r.display_stability||{};
document.querySelector('#stability-status').textContent='Display: '+english(stability.state||'raw')+' | Raw '+(r.detections||[]).length+' | Displayed '+shown(r).length+
 (stability.pending?' | Tentative predictions visible':'')+' | Unverified model predictions';
document.querySelector('#door-status').textContent=doorText(r.door_exit);
document.querySelector('#error').textContent=r.error?'Recognition unavailable: '+english(r.error):'';
let timingRows=document.querySelector('#timings');timingRows.replaceChildren();
for(const [group,values] of [['Pipeline',r.stage_timings_ms||{}],['Backend',r.backend_breakdown_ms||{}]]){
for(const [key,value] of Object.entries(values)){if(typeof value!=='number')continue;let row=document.createElement('tr');
for(const valueText of [group+' '+key.replaceAll('_',' '),value.toFixed(1)+' ms']){let cell=document.createElement('td');cell.textContent=valueText;row.append(cell);}timingRows.append(row);}}
let rows=document.querySelector('#positions');rows.replaceChildren();for(const d of shown(r)){let row=document.createElement('tr');
for(const value of [english(d.instance_key),english(d.position?.visual_direction),'Unknown',d.display_state==='tentative'?'Tentative model prediction':d.display_state==='label_inconsistent'?'Current label; inconsistent with prior result':d.display_state==='label_change_pending'?'Label change pending (raw: '+english(d.raw_label)+')':d.bbox_normalized?'VLM prediction (unverified)':'Not localized']){let cell=document.createElement('td');cell.textContent=value;row.append(cell);}rows.append(row);}}
document.querySelector('#raw-mode').addEventListener('change',()=>{if(current&&fresh){draw();details(current.result);}});
function ageOf(r){return r.server_image_age_s!==undefined?r.server_image_age_s+Math.max(0,(performance.now()-(r.client_received_ms??performance.now()))/1000):Math.max(0,(Date.now()-r.response_received_unix_ns/1e6)/1000);}
function expire(){fresh=false;draw();document.querySelector('#legend').textContent='Waiting for fresh recognition';
document.querySelector('#stability-status').textContent='Display: expired | Waiting for fresh evidence';
document.querySelector('#positions').replaceChildren();document.querySelector('#scene').textContent='VLM objects: stale observation';
document.querySelector('#door-status').textContent='Door: stale observation | No current exit proposal';}
function show(d){const seq=d.result.sequence;if(seq<=last||seq<loading)return;loading=seq;const image=new Image();
image.onload=()=>{if(seq<last)return;last=seq;current=d;frame.src=image.src;frame.alt='Analyzed frame '+seq;
fresh=ageOf(d.result)<=d.result.display_ttl_s;if(fresh){draw();details(d.result);}else expire();};image.src='data:image/jpeg;base64,'+d.jpeg;}
async function refresh(){try{const response=await fetch('/api/latest?after='+last,{cache:'no-store'});
if(response.status===204){if(current){const r=current.result;document.querySelector('#status').textContent='Frame '+r.sequence+' | VLM '+r.inference_s.toFixed(2)+' s | Image age '+ageOf(r).toFixed(1)+' s';if(ageOf(r)>r.display_ttl_s)expire();}return;}
const d=await response.json();if(d.result)d.result.client_received_ms=performance.now();
if(response.ok){let r=d.result,age=ageOf(r);document.querySelector('#status').textContent='Frame '+r.sequence+' | '+shown(r).length+' displayed objects | VLM '+r.inference_s.toFixed(2)+' s | Image age '+age.toFixed(1)+' s | '+english(r.status);
if(r.sequence>last&&r.sequence>loading)show(d);if(current&&ageOf(current.result)>current.result.display_ttl_s)expire();}
else document.querySelector('#status').textContent='Waiting for the first VLM result...';}
catch(error){document.querySelector('#status').textContent='Disconnected. Waiting for the live service...';if(current&&ageOf(current.result)>current.result.display_ttl_s)expire();}
finally{setTimeout(refresh,500)}}refresh();
async function liveStatus(){try{const response=await fetch('/api/status',{cache:'no-store'});const s=await response.json();
document.querySelector('#live-status').textContent='Live preview '+s.live_fps.toFixed(1)+' FPS | Camera frame '+(s.live_sequence??'waiting')+
 (s.processing_sequence!==null?' | VLM analyzing frame '+s.processing_sequence+' ('+s.processing_s.toFixed(1)+' s)':s.recognition_waiting?
 ' | View unchanged; recheck in '+s.recognition_waiting.recheck_in_s.toFixed(1)+' s':' | Waiting for the next recognition');
document.querySelector('#live-frame').alt='Live camera frame '+(s.live_sequence??'waiting');}
catch(error){document.querySelector('#live-status').textContent='Live camera disconnected. Waiting for the service...';}
finally{setTimeout(liveStatus,500)}}liveStatus();
document.querySelector('#live-frame').addEventListener('error',()=>setTimeout(()=>{document.querySelector('#live-frame').src='/stream/live.mjpg?t='+Date.now();},3000));
</script></html>'''
