"""SDK camera + read-only experiment view; no model or movement APIs here."""
import argparse,base64,hashlib,json,os,signal,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'live_vlm'),str(ROOT/'camera_sdk')]
import go2_live_vlm as base
from go2_camera_reader import Go2CameraReader

PAGE=r'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Go2 VLM Scene View</title>
<style>body{background:#101827;color:#e5e7eb;font:16px system-ui;margin:24px}h1{font-size:24px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}section{background:#1f2937;padding:16px;border-radius:10px}img,canvas{width:100%;height:auto}#info,#camera{color:#93c5fd;white-space:pre-wrap}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}.note{color:#fbbf24}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style>
<h1>Go2 VLM Scene View</h1><p>Door (including glass) · Table · Chair · Person · Visible path</p>
<div class="grid"><section><h2>Live camera</h2><p id="camera">Connecting to camera...</p><img id="live" src="/stream/live.mjpg"></section>
<section><h2 id="mode">Analysis — waiting for VLM</h2><p id="info">Optimization tests are preparing. Camera preview continues independently.</p><canvas id="analysis"></canvas><p id="objects"></p><pre id="raw"></pre></section></div>
<section style="margin-top:18px"><h2>Ask about this analysis frame</h2>
<p>Ask where a door, table, chair, person or path is. Answers use the displayed VLM detections, with no extra inference.</p>
<form id="chat-form"><label for="question">Your question</label><br><input id="question" maxlength="512" placeholder="Where are the chairs?" style="width:75%;padding:10px"><button type="submit" style="padding:10px">Ask</button></form>
<pre id="chat-answer" role="status" aria-live="polite">Waiting for your question.</pre><img id="chat-image" alt="Frame used for the answer" style="display:none;max-width:640px"></section>
<p class="note">Front-left / front / front-right assume a forward-facing camera. Upper / middle / lower are image regions, not distance or front/back depth. Rear is not visible. Path is an approximate image-refined floor region, not a safe route. No movement commands.</p>
<script>let current=null,last=0,image=null,desired=null,loadedKey=null,loadingKey=null,loadVersion=0,receivedAt=0,wasExpired=false;const canvas=document.querySelector('#analysis'),ctx=canvas.getContext('2d');
function displayLabel(d){return d.label==='door'&&['open','closed'].includes(d.door_state)?(d.door_material==='glass'?'Glass Door ':'Door ')+(d.door_state==='open'?'Open':'Closed')+(d.door_role==='foreground_entry'?' (current entry)':''):d.label;}
function imagePosition(d){let b=d.bbox_normalized;if(!Array.isArray(b)||b.length!==4||!b.every(Number.isFinite)||b[0]>=b[2]||b[1]>=b[3])return null;
let center=d.polygon_normalized&&d.position?.center_uv,u=center?center[0]:(b[0]+b[2])/2,v=center?center[1]:(b[1]+b[3])/2;return {horizontal:u<1/3?'left':u>2/3?'right':'center',vertical:v<1/3?'upper':v>2/3?'lower':'middle',direction:u<1/3?'Front-left':u>2/3?'Front-right':'Front'};}
function draw(expired=false){if(!image)return;canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;ctx.drawImage(image,0,0);if(expired)return;
const detections=current.detections||[];
for(const d of detections){if(d.label!=='path'||!imagePosition(d))continue;const valid=points=>Array.isArray(points)&&points.length>=3&&points.length<=64&&points.every(p=>Array.isArray(p)&&p.length===2&&p.every(v=>Number.isFinite(v)&&v>=0&&v<=1));let points=d.polygon_normalized;if(!valid(points))continue;ctx.fillStyle='rgba(165,243,252,0.22)';ctx.beginPath();for(const ring of [points,...(d.polygon_holes_normalized||[]).filter(valid)]){ring.forEach((p,i)=>i?ctx.lineTo(p[0]*canvas.width,p[1]*canvas.height):ctx.moveTo(p[0]*canvas.width,p[1]*canvas.height));ctx.closePath();}ctx.fill('evenodd');}
for(const d of detections){let p=imagePosition(d);if(!p)continue;let [x1,y1,x2,y2]=d.bbox_normalized;x1*=canvas.width;x2*=canvas.width;y1*=canvas.height;y2*=canvas.height;ctx.strokeStyle=d.color||'#f59e0b';ctx.lineWidth=Math.max(3,canvas.width/500);if(d.label!=='path')ctx.strokeRect(x1,y1,x2-x1,y2-y1);let font=Math.max(18,Math.round(canvas.width/48)),tx=Math.max(4,Math.min(x1+4,canvas.width-font*13)),ty=Math.min(canvas.height-font-8,Math.max(font+4,y1+font+4));ctx.font='bold '+font+'px system-ui';ctx.fillStyle=d.label==='path'?'#cffafe':ctx.strokeStyle;ctx.fillText(d.label==='path'?'Path (visual candidate)':displayLabel(d),tx,ty);ctx.fillText(p.direction+' / '+p.vertical+' image',tx,ty+font+3);}}
function key(r){return String(r.input_sequence??r.source_image??'saved')+':'+r.input_sha256;}
function age(r){return (r.server_image_age_s||0)+(performance.now()-receivedAt)/1000;}
function sceneAge(r){return r.scene_checked_age_s==null?Infinity:r.scene_checked_age_s+(performance.now()-receivedAt)/1000;}
function held(r){return r.inference_paused===true&&r.scene_unchanged===true&&sceneAge(r)<=2;}
function expired(r){if(r.source_mode!=='live_camera')return false;return r.inference_paused===true?!held(r):age(r)>15;}
function answerQuestion(question){let q=String(question||'').trim().slice(0,512),r=current;
if(!q)return {text:'Please ask where a door, table, chair, person or path is.'};
if(!r||!image||!desired||key(r)!==key(desired.result))return {text:'The analysis frame is still loading. Please wait and ask again.'};
if(expired(r)||!['ok','streaming'].includes(r.status))return {text:'No fresh valid VLM analysis is available. Wait for a new result and ask again.'};
const aliases={door:/\bdoors?\b|门/i,table:/\btables?\b|\bdesks?\b|桌/i,chair:/\bchairs?\b|椅/i,person:/\bpeople\b|\bpersons?\b|\bhumans?\b|人/i,path:/\bpaths?\b|\bwalkways?\b|\broad\b|路径|通道|道路/i};
let requested=Object.keys(aliases).filter(k=>aliases[k].test(q)),rear=/\bbehind\b|\brear\b|后方|后面/i.test(q);
let header='Frame '+(r.input_sequence??r.source_image??'saved')+' | Image SHA256 '+r.input_sha256+'\n'+(r.source_mode==='live_camera'?'Input age at question: '+age(r).toFixed(1)+' s':'Saved input; capture time unknown')+(held(r)?' | Scene unchanged; retained analysis':'')+(r.awaiting_new_result?' | Previous analysis; processing a newer frame':'')+(r.is_final===false?' | Provisional detections':'');
let lines=[];
if(rear)lines.push('Behind the robot cannot be observed from this front-camera frame.');
if(!requested.length&&!rear)lines.push('Supported questions: Where is the door / table / chair / person / path?');
for(const label of requested){let glassOnly=label==='door'&&(/\bglass\b|玻璃/i.test(q)),rows=(r.detections||[]).filter(d=>d.label===label&&(!glassOnly||d.door_material==='glass')),located=rows.filter(d=>imagePosition(d));
 if(!located.length){lines.push(label+': '+(rows.length?'Returned without a usable box.':'Not returned in this frame\'s VLM detections. This does not prove absence.'));continue;}
 located.forEach((d,i)=>{let p=imagePosition(d);lines.push(displayLabel(d)+' '+(i+1)+': '+p.direction+'; '+p.vertical+' image.');});
 if(label==='path')lines.push('Path is a visible floor candidate only; clearance and reachability are not verified.');}
lines.push('Positions come from predicted object boxes or the floor polygon center. Image height does not measure distance.');
return {text:header+'\n\n'+lines.join('\n'),frameKey:key(r),jpeg:image.src};}
document.querySelector('#chat-form').addEventListener('submit',event=>{event.preventDefault();let answer=answerQuestion(document.querySelector('#question').value);document.querySelector('#chat-answer').textContent=answer.text;let photo=document.querySelector('#chat-image');photo.style.display=answer.jpeg?'block':'none';if(answer.jpeg)photo.src=answer.jpeg;else photo.removeAttribute('src');});
function applySnapshot(d){desired=d;receivedAt=performance.now();let r=d.result,k=key(r);
if(loadedKey===k&&image){current=r;wasExpired=expired(r);draw(wasExpired);return;}
if(loadingKey===k)return;
image=null;current=null;loadedKey=null;ctx.clearRect(0,0,canvas.width,canvas.height);loadingKey=k;
let version=++loadVersion,next=new Image();next.onload=()=>{if(version!==loadVersion||key(desired.result)!==k)return;image=next;current=desired.result;loadedKey=k;loadingKey=null;wasExpired=expired(current);draw(wasExpired);};
next.onerror=()=>{if(version===loadVersion)loadingKey=null;};next.src='data:image/jpeg;base64,'+d.jpeg;}
function info(){if(!desired)return;let r=desired.result,progress=r.is_final===false,count=(r.detections||[]).length,isExpired=expired(r),isHeld=held(r);
document.querySelector('#mode').textContent=isHeld?'Analysis — paused (scene unchanged)':(r.awaiting_new_result?'Analysis — updating next frame':(progress?'Analysis — receiving boxes':(r.source_mode==='live_camera'?'Analysis — captured live frame':'Analysis — saved test frame')));
if(r.door_refinement?.status==='pending')document.querySelector('#mode').textContent='Analysis — locating complete doorway';
let ageText=r.source_mode==='live_camera'?' | Input age '+age(r).toFixed(1)+' s':' | Saved test input; capture time unknown';
let firstValue='first_visible_box_s' in r?r.first_visible_box_s:r.first_box_s,first=firstValue==null?'':' | First shown box '+firstValue.toFixed(2)+' s',elapsed=r.inference_s+(progress?(performance.now()-receivedAt)/1000:0);
document.querySelector('#info').textContent=(r.phase||'Qwen3')+' | '+r.profile+' | Image budget '+r.image_max_tokens+' | '+(progress?'Elapsed ':'VLM ')+elapsed.toFixed(2)+' s'+first+ageText+(isHeld?' | Scene checked '+sceneAge(r).toFixed(1)+' s ago':'')+' | '+(isHeld?'Inference paused':r.status);
if(r.entry_box_ready_s!=null)document.querySelector('#info').textContent+=' | Complete entry '+r.entry_box_ready_s.toFixed(2)+' s';
document.querySelector('#objects').textContent=isExpired?'Expired analysis — waiting for fresh evidence':(count?(r.detections||[]).map(displayLabel).join(', ')+(isHeld?' | Held result; no new inference':(r.awaiting_new_result?' | Showing previous analyzed image':(progress?' | Receiving more boxes...':''))):(isHeld?'No requested objects returned | Inference paused':(progress?'Generating first box...':(r.status==='ok'?'No requested objects returned':'Invalid or interrupted response — boxes cleared'))));
if(!isExpired&&r.door_layout?.suppressed_count)document.querySelector('#objects').textContent+=' | '+r.door_layout.suppressed_count+' touching/overlapping door prediction(s) hidden';
if(!isExpired&&r.object_quality?.suppressed_count)document.querySelector('#objects').textContent+=' | '+r.object_quality.suppressed_count+' near-identical furniture box(es) hidden';
if(!isExpired&&r.door_assembly?.group_count)document.querySelector('#objects').textContent+=' | Door frame fragments grouped'+(r.door_assembly.groups.some(g=>g.state_conflict)?' (state conflict; first prediction shown)':'');
if(!isExpired&&r.door_refinement?.status==='applied')document.querySelector('#objects').textContent+=' | Complete entry frame refined'+(r.door_refinement.background_doors?.length?' | Inner background door kept separate':'');
if(!isExpired&&r.door_refinement?.status==='not_applied')document.querySelector('#objects').textContent+=' | Entry frame could not be confirmed';
document.querySelector('#raw').textContent=r.door_refinement?.raw_reply?'General objects: '+(r.raw_reply||'')+'\nEntry frame: '+r.door_refinement.raw_reply:(r.raw_reply||'');
if(current&&key(current)===key(r)&&isExpired!==wasExpired){wasExpired=isExpired;draw(wasExpired);}}
async function poll(){try{let response=await fetch('/api/latest?after='+last,{cache:'no-store'});if(response.status===200){let d=await response.json();last=d.result.sequence;applySnapshot(d);}info();
}catch(e){info();document.querySelector('#info').textContent='Analysis service disconnected';}setTimeout(poll,150)}poll();
async function camera(){try{let s=await(await fetch('/api/status',{cache:'no-store'})).json();document.querySelector('#camera').textContent='Preview '+s.live_fps.toFixed(1)+' FPS | Frame '+(s.live_sequence??'waiting')+(s.preview_error?' | '+s.preview_error:'');}catch(e){document.querySelector('#camera').textContent='Camera service disconnected';}setTimeout(camera,800)}camera();
document.querySelector('#live').addEventListener('error',()=>setTimeout(()=>{document.querySelector('#live').src='/stream/live.mjpg?t='+Date.now()},2000));</script></html>'''

def atomic(path,data):
    temp=path.with_name('.'+path.name+'.tmp');temp.write_bytes(data);os.replace(temp,path)


MONITOR_PAGE='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Go2 Camera Monitor</title>
<style>body{background:#101827;color:#e5e7eb;font:16px system-ui;margin:24px}section{background:#1f2937;padding:16px;border-radius:10px}img{width:100%;height:auto}#status{color:#93c5fd}.note{color:#fbbf24}</style>
<h1>Go2 Camera Monitor</h1><p class="note">Live video only — VLM recognition is paused. GPU memory is in use by another service.</p>
<section><h2>Live camera</h2><p id="status">Connecting to camera...</p><img id="live" src="/stream/live.mjpg"></section>
<script>async function status(){try{let s=await(await fetch('/api/status',{cache:'no-store'})).json();document.querySelector('#status').textContent='Preview '+s.live_fps.toFixed(1)+' FPS | Frame '+(s.live_sequence??'waiting')+(s.preview_error?' | '+s.preview_error:'');}catch(e){document.querySelector('#status').textContent='Camera service disconnected';}setTimeout(status,800)}status();document.querySelector('#live').addEventListener('error',()=>setTimeout(()=>{document.querySelector('#live').src='/stream/live.mjpg?t='+Date.now()},2000));</script></html>'''

def main():
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--port',type=int,default=18765)
    parser.add_argument('--interface',default='enP8p1s0')
    parser.add_argument('--monitor-only',action='store_true',help='Show live camera only; do not publish recognition results')
    args=parser.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'runtime'):parser.error('Output must stay in runtime')
    out.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'live_vlm/camera_vlm.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base.PAGE=MONITOR_PAGE if args.monitor_only else PAGE
    preview=base.Preview(args.port);stop=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *unused:stop.set())
    reader=Go2CameraReader(interface=args.interface,domain_id=0,timeout=3,sdk_path=Path('/home/unitree/unitree_sdk2_python'))
    def camera_loop():
        sequence=0
        while not stop.is_set():
            start=time.monotonic()
            try:
                frame=reader.capture();sequence+=1;received=time.monotonic_ns()
                preview.submit(base.Observation(sequence,frame,received));preview.encoding_error=None
                data={'sequence':sequence,'jpeg':base64.b64encode(frame.jpeg).decode(),'sha256':hashlib.sha256(frame.jpeg).hexdigest(),'width':frame.width,'height':frame.height,
                      'received_monotonic_ns':received,'response_received_unix_ns':frame.response_received_unix_ns,'exposure_timestamp_available':False}
                atomic(out/'latest_frame.json',json.dumps(data).encode())
            except Exception as error:preview.encoding_error='Camera unavailable: '+str(error);stop.wait(1)
            stop.wait(max(0,.2-(time.monotonic()-start)))
    thread=threading.Thread(target=camera_loop,daemon=True);thread.start();last=None;published=0
    print('FAST_PREVIEW=http://127.0.0.1:'+str(preview.port),flush=True)
    try:
        while not stop.wait(.05):
            if args.monitor_only:continue
            path=out/'analysis.json'
            if not path.exists():continue
            stamp=path.stat().st_mtime_ns
            if stamp==last:continue
            try:
                data=json.loads(path.read_text());jpeg=base64.b64decode(data['jpeg']);r=data['result']
                if hashlib.sha256(jpeg).hexdigest()!=r['input_sha256']:raise ValueError('Analysis image hash mismatch')
                published+=1;r['sequence']=published
                if 'scene_checked_monotonic_ns' in r:r['scene_checked_age_s']=max(0,(time.monotonic_ns()-r['scene_checked_monotonic_ns'])/1e9)
                age=max(0,(time.monotonic_ns()-r['input_received_monotonic_ns'])/1e9) if r.get('source_mode')=='live_camera' else 0
                preview.publish(r,jpeg,source_age_s=age);last=stamp
            except Exception as error:print('ANALYSIS_WARNING='+str(error),flush=True)
    finally:
        stop.set();thread.join(timeout=5);preview.close();lock.close()

if __name__=='__main__':main()
