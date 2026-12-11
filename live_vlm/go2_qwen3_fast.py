"""Qwen3 inference worker using the camera owner's atomic latest-frame slot."""
import argparse,base64,hashlib,io,json,os,signal,socket,subprocess,sys,threading,time,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'live_vlm'),str(ROOT/'camera_sdk')]
from go2_live_vlm import parser as base_parser,runtime_spec,json_request
from go2_vlm_timings import backend_breakdown
from qwen3_fourclass import request,parse,SCENE_LABELS,PROFILES
from qwen3_stream import stream_completion
from qwen3_door_layout import non_overlapping_doors,consolidate_door_fragments
from qwen3_object_quality import distinct_furniture
from qwen3_floor_region import refine_floor
from qwen3_entry_refinement import frame_request,refinement_reason,apply_frame_refinement
from qwen3_handle_rule import scene_handle_evidence,finish_handle_future,warm_handle_rule
from go2_vlm_stability import StaticInferenceGate
from go2_fast_preview import atomic

def telemetry():
    result={}
    for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:result[(zone/'type').read_text().strip()]=int((zone/'temp').read_text())/1000
        except (OSError,ValueError):pass
    return result

class Qwen3Server:
    def __init__(self,output,budget,model_size='4b',quantization='Q4_K_M',server_binary=None):
        if model_size not in ('2b','4b'):raise ValueError('Expected Qwen3 model size 2b or 4b')
        if quantization not in ('Q4_K_M','Q8_0'):raise ValueError('Unsupported quantization')
        self.output=Path(output);self.budget=budget;self.process=None;self.model_size=model_size;self.quantization=quantization
        self.model_name='Qwen3-VL-'+model_size.upper()+'-Instruct-'+quantization;self.alias='qwen3vl-'+model_size
        self.server_binary=None
        if server_binary is not None:
            path=Path(server_binary).resolve()
            if not path.is_relative_to(ROOT/'runtime') or not path.is_file() or not os.access(path,os.X_OK):
                raise ValueError('Server override must be an executable inside project runtime/')
            self.server_binary=path
    def __enter__(self):
        self.output.mkdir(parents=True,exist_ok=False)
        binary,flags=runtime_spec(base_parser().parse_args(['--image-max-tokens',str(self.budget)]))
        if self.server_binary is not None:binary=self.server_binary
        folder=ROOT/('models/Qwen3-VL-'+self.model_size.upper()+'-Instruct-GGUF')
        replacements={'-m':str(folder/('Qwen3VL-'+self.model_size.upper()+'-Instruct-'+self.quantization+'.gguf')),'--mmproj':str(folder/('mmproj-Qwen3VL-'+self.model_size.upper()+'-Instruct-F16.gguf')),'--alias':self.alias}
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        replacements['--port']=str(port)
        for flag,value in replacements.items():flags[flags.index(flag)+1]=value
        flags+=['--device','CUDA0','--mmproj-device','CUDA0','--cache-ram','0','--log-verbosity','4','--log-colors','off','--log-file',str(self.output/'backend.log')]
        env={k:v for k,v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
        for key,path in (('CUDA_CACHE_PATH','cache/cuda'),('XDG_CACHE_HOME','cache'),('TMPDIR','tmp')):
            directory=ROOT/'runtime/pure_vlm'/path;directory.mkdir(parents=True,exist_ok=True);env[key]=str(directory)
        env['PYTHONDONTWRITEBYTECODE']='1'
        (self.output/'command.json').write_text(json.dumps([str(binary),*flags],indent=2))
        with (self.output/'stdio.log').open('w') as stream:self.process=subprocess.Popen([str(binary),*flags],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));self.url=f'http://127.0.0.1:{port}'
        deadline=time.monotonic()+150
        try:
            while True:
                if self.process.poll() is not None:raise RuntimeError((self.output/'stdio.log').read_text()[-2500:])
                try:json_request(self.opener,self.url+'/health',timeout=2);break
                except (OSError,urllib.error.HTTPError):pass
                if time.monotonic()>deadline:raise TimeoutError('Qwen3 startup timed out')
                time.sleep(.25)
        except Exception:self.close();raise
        return self
    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=12)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
    def __exit__(self,*unused):self.close()
    def infer(self,jpeg,profile,max_objects=4,max_tokens=160,on_update=None,frame_only=False):
        with Image.open(io.BytesIO(jpeg)) as image:width,height=image.size
        primary_entry=os.environ.get('VLM_PRIMARY_ENTRY','0')=='1' and profile in ('door_label_four','scene_path')
        if frame_only and (profile!='array_four' or max_objects!=1):raise ValueError('Entry-frame requests need array_four with one object')
        payload=(frame_request(base64.b64encode(jpeg).decode()) if frame_only else
                 request(base64.b64encode(jpeg).decode(),profile,max_objects,max_tokens,primary_entry=primary_entry))
        payload['model']=self.alias
        header={'model':self.model_name,'profile':profile,'image_max_tokens':self.budget,
                'max_objects':max_objects,'max_output_tokens':max_tokens,
                'door_scope':'nearest_complete_entry' if primary_entry else 'all_visible_entries',
                'task':'entry_frame' if frame_only else 'general_scene',
                'input_sha256':hashlib.sha256(jpeg).hexdigest()}
        if on_update is not None:
            result=stream_completion(self.opener,self.url+'/v1/chat/completions',payload,profile,width,height,
                                     lambda update:on_update({**header,**update}),max_objects=max_objects)
            return {**header,**result,'backend_breakdown_ms':backend_breakdown(self.output/'backend.log',result['timings']),
                    'temperature_c':telemetry()}
        start=time.monotonic();response=json_request(self.opener,self.url+'/v1/chat/completions',payload,120);wall=time.monotonic()-start
        choice=response['choices'][0];raw=choice['message']['content']
        r={**header,'raw_reply':raw,'finish_reason':choice.get('finish_reason'),'inference_s':wall,'timings':response.get('timings'),'usage':response.get('usage'),
           'backend_breakdown_ms':backend_breakdown(self.output/'backend.log',response.get('timings')),'temperature_c':telemetry(),'status':'ok','detections':[],
           'is_final':True,'streaming':False,'first_box_s':None}
        try:r['detections']=parse(raw,profile,width,height,finish_reason=r['finish_reason'],max_objects=max_objects)
        except Exception as error:r.update(status='invalid_response',parse_error=str(error))
        return r

def publish(view,r,jpeg):
    visible=dict(r)
    with Image.open(io.BytesIO(jpeg)) as image:width,height=image.size
    distinct,visible['object_quality']=distinct_furniture([d for d in r['detections'] if d['label'] in SCENE_LABELS])
    grouped,visible['door_assembly']=consolidate_door_fragments(distinct,width,height)
    visible['detections'],visible['door_layout']=non_overlapping_doors(grouped)
    visible['door_layout']['input_space']='after_fragment_grouping'
    if r.get('profile')=='scene_path':
        visible['detections'],visible['floor_refinement']=refine_floor(jpeg,visible['detections'])
    visible['raw_detection_count']=len(r['detections'])
    atomic(Path(view)/'analysis.json',json.dumps({'result':visible,'jpeg':base64.b64encode(jpeg).decode()}).encode())


def display_update(result,jpeg,previous):
    """Keep the previous analyzed image while waiting for a new frame's first box."""
    if result.get('is_final') is False and not result['detections'] and previous and previous[0]['status']=='ok':
        old,old_jpeg=previous
        return dict(old,awaiting_new_result=True,pending_input_sequence=result.get('input_sequence'),
                    inference_paused=False,scene_unchanged=False),old_jpeg
    return dict(result,awaiting_new_result=False,inference_paused=False,scene_unchanged=False),jpeg


def static_snapshot(result,frame,skipped):
    """Fresh scene check, old model observation: never renew inference timestamps."""
    return dict(result,inference_paused=True,scene_unchanged=True,awaiting_new_result=False,
                scene_checked_monotonic_ns=frame['received_monotonic_ns'],scene_checked_sequence=frame['sequence'],
                static_skipped_frames=skipped)

def main():
    args_parser=argparse.ArgumentParser(description=__doc__);args_parser.add_argument('--view',type=Path,required=True);args_parser.add_argument('--output',type=Path,required=True)
    args_parser.add_argument('--budget',type=int,choices=(256,384,512),default=512);args_parser.add_argument('--profile',choices=PROFILES,default='native_four')
    args_parser.add_argument('--model-size',choices=('2b','4b'),default='4b')
    args_parser.add_argument('--quantization',choices=('Q4_K_M','Q8_0'),default='Q4_K_M')
    args_parser.add_argument('--server-binary',type=Path,help='Optional independent llama-server inside runtime/')
    args_parser.add_argument('--no-stream-results',dest='stream_results',action='store_false',default=True,
                             help='Wait for the complete reply before publishing boxes')
    args_parser.add_argument('--no-static-gate',dest='static_gate',action='store_false',default=True,
                             help='Repeat inference even when the camera view is unchanged')
    args=args_parser.parse_args();view=args.view.resolve();out=args.output.resolve()
    if not view.is_relative_to(ROOT/'runtime') or not out.is_relative_to(ROOT/'runtime'):args_parser.error('Paths must stay in runtime')
    stop=threading.Event();server=Qwen3Server(out,args.budget,args.model_size,args.quantization,args.server_binary)
    def finish(*unused):stop.set();server.close()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,finish)
    last=0;count=0;gate=StaticInferenceGate();displayed=None;successful=None;skipped=0;held_at=0
    entry_refinement=os.environ.get('VLM_ENTRY_REFINEMENT','1')=='1'
    handle_enabled=os.environ.get('VLM_HANDLE_RULE','1')=='1' and args.profile in ('door_state_four','door_label_four','scene_path','scene_polygon')
    if handle_enabled:warm_handle_rule()
    last_handle_job=None
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='joined-handle') as handle_pool, server:
        with (out/'events.jsonl').open('w') as events:
            while not stop.is_set():
                try:
                    frame=json.loads((view/'latest_frame.json').read_text());sequence=frame['sequence']
                    if sequence<=last or time.monotonic_ns()-frame['received_monotonic_ns']>2_000_000_000:stop.wait(.05);continue
                    last=sequence;jpeg=base64.b64decode(frame['jpeg'])
                    if hashlib.sha256(jpeg).hexdigest()!=frame['sha256']:raise ValueError('Camera input mismatch')
                    current,change=gate.inspect(jpeg) if args.static_gate else (None,{'skip':False,'reason':'disabled'})
                    if change['skip'] and successful:
                        skipped+=1
                        if time.monotonic()-held_at>=.5:
                            record,old_jpeg=successful
                            held=static_snapshot(record,frame,skipped)
                            publish(view,held,old_jpeg);displayed=(held,old_jpeg);held_at=time.monotonic()
                        if skipped==1:
                            events.write(json.dumps({'event':'static_pause','is_final':False,'checked_sequence':sequence,'comparison':change})+'\n');events.flush()
                            print('STATIC_PAUSED: scene unchanged; retaining analyzed image',flush=True)
                        continue
                    if skipped:
                        events.write(json.dumps({'event':'static_resume','is_final':False,'checked_sequence':sequence,'skipped_frames':skipped,'comparison':change})+'\n');events.flush()
                        print('STATIC_RESUMED: scene changed',flush=True)
                    skipped=0
                    phase='Live Qwen3 '+args.model_size.upper()+(' / objects + visible path' if args.profile in ('scene_path','scene_polygon') else ' / four classes')
                    if os.environ.get('VLM_PRIMARY_ENTRY','0')=='1' and args.profile in ('door_label_four','scene_path'):phase+=' / primary complete doorway'
                    if server.server_binary is not None:phase+=' / candidate engine'
                    frame_started=time.monotonic();first_visible=None
                    handle_job=None
                    if handle_enabled and (last_handle_job is None or last_handle_job.done()):
                        handle_job=last_handle_job=handle_pool.submit(scene_handle_evidence,jpeg)
                    def update(r):
                        nonlocal displayed,first_visible
                        if stop.is_set():return
                        r.update(source_mode='live_camera',input_sequence=sequence,input_received_monotonic_ns=frame['received_monotonic_ns'],phase=phase)
                        r['event']='recognition_complete' if r.get('is_final',True) else ('box_update' if r['detections'] else 'recognition_start')
                        display_record=r
                        if entry_refinement and r.get('is_final') is False and refinement_reason(r['detections'],frame['width'],frame['height']):
                            display_record=dict(r,detections=[d for d in r['detections'] if d['label']!='door'],
                                                door_refinement={'status':'pending','source':'same_image_vlm_frame_localization'})
                        if display_record['detections'] and first_visible is None:first_visible=time.monotonic()-frame_started
                        r['first_visible_box_s']=first_visible
                        display_record['first_visible_box_s']=first_visible
                        shown,shown_jpeg=display_update(display_record,jpeg,displayed)
                        publish(view,shown,shown_jpeg);displayed=(shown,shown_jpeg)
                        events.write(json.dumps(r)+'\n');events.flush()
                    r=server.infer(jpeg,args.profile,max_objects=5 if args.profile in ('scene_path','scene_polygon') else 4,
                                   max_tokens=192 if args.profile=='scene_polygon' else 160,
                                   on_update=update if args.stream_results else None);count+=1
                    if stop.is_set():break
                    reason=refinement_reason(r['detections'],frame['width'],frame['height']) if r['status']=='ok' and entry_refinement else None
                    if reason:
                        update(dict(r,is_final=False,door_refinement={'status':'pending','reason':reason}))
                        started=time.monotonic()
                        try:focused=server.infer(jpeg,'array_four',max_objects=1,max_tokens=64,frame_only=True)
                        except Exception as error:
                            if stop.is_set():break
                            focused={'status':'invalid_response','input_sha256':r['input_sha256'],
                                     'raw_reply':'','detections':[],'inference_s':time.monotonic()-started,'error':str(error)}
                        if stop.is_set():break
                        r=apply_frame_refinement(r,focused,frame['width'],frame['height'])
                        if r['door_refinement']['status']=='applied':r['entry_box_ready_s']=time.monotonic()-frame_started
                    if handle_enabled:r=finish_handle_future(r,handle_job)
                    update(r)
                    if r['status']=='ok':
                        if args.static_gate:gate.accepted(current)
                        successful=(dict(r),jpeg)
                    else:
                        gate.reset();successful=None;stop.wait(.5)
                    print(json.dumps({'frame':sequence,'status':r['status'],'seconds':round(r['inference_s'],2),'labels':[d['label'] for d in r['detections']]}),flush=True)
                except Exception as error:
                    if stop.is_set():break
                    print('INFERENCE_ERROR='+str(error),flush=True);stop.wait(.5)
    print('Qwen3 worker stopped',flush=True)

if __name__=='__main__':main()
