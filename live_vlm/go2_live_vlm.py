#!/usr/bin/env python3
"""Pure Qwen2-VL SDK camera recognition; no navigation/control API calls.

Run from the VLM project. One camera slot overwrites pending frames, and only one
VLM request can be in flight. Preview shows the analyzed frame with its result.
Only request/response timestamps are available, not camera exposure timestamps.
"""
from __future__ import annotations
import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse,parse_qs
import uuid

sys.dont_write_bytecode=True
PROJECT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PROJECT/('camera_sdk' if (PROJECT/'camera_sdk').is_dir() else 'tools')))
from go2_camera_reader import CameraError, Go2CameraReader, atomic_write, project_path
from go2_vlm_recognition import build_request,parse_recognition,parse_compact,DoorObserver,annotate
from go2_vlm_recognition import build_native_request,parse_native,image_quality
from go2_vlm_timings import backend_breakdown
from go2_vlm_stability import SceneGate,DisplayStabilizer
from go2_vlm_preview import PAGE


class StopRequested(Exception):
    """Interrupt a blocking HTTP read when the user stops this process."""


@dataclass(frozen=True)
class Observation:
    sequence: int
    frame: object
    received_monotonic_ns: int


class LatestSlot:
    def __init__(self):
        self.condition=threading.Condition()
        self.latest=None
        self.captured=0
        self.errors=0
        self.fatal_error=None

    def put(self,frame):
        with self.condition:
            self.captured+=1
            self.latest=Observation(self.captured,frame,time.monotonic_ns())
            self.condition.notify_all()
            return self.latest

    def after(self,sequence,timeout=0.5):
        with self.condition:
            self.condition.wait_for(lambda:self.fatal_error or
                (self.latest is not None and self.latest.sequence>sequence),timeout)
            return self.latest if self.latest and self.latest.sequence>sequence else None

    def failed(self,error,fatal):
        with self.condition:
            self.errors+=1
            if fatal: self.fatal_error=str(error)
            self.condition.notify_all()


class EventLog:
    def __init__(self,path):
        self.stream=path.open('x',encoding='utf-8',buffering=1)
        self.lock=threading.Lock()
    def write(self,event):
        with self.lock: self.stream.write(json.dumps(event,ensure_ascii=False)+'\n')
    def close(self): self.stream.close()


class Preview:
    def __init__(self,port,live_width=960,live_fps=8):
        self.lock=threading.Lock()
        self.snapshot=None
        self.published_at=None;self.published_source_age=0
        self.live_condition=threading.Condition();self.pending=None;self.live=None
        self.stopping=threading.Event();self.live_width=live_width;self.live_fps=live_fps
        self.live_times=[];self.live_frames=0;self.processing=None;self.encoding_error=None;self.waiting=None
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_GET(self):
                target=urlparse(self.path)
                if target.path=='/stream/live.mjpg':
                    self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
                    self.send_header('Cache-Control','no-store');self.end_headers()
                    previous=-1
                    try:
                        while not owner.stopping.is_set():
                            with owner.live_condition:
                                owner.live_condition.wait_for(lambda:owner.stopping.is_set() or
                                    (owner.live is not None and owner.live[0]>previous),timeout=1)
                                sample=owner.live
                            if owner.stopping.is_set(): break
                            if sample is None or sample[0]<=previous: continue
                            previous,jpeg=sample
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                            self.wfile.flush()
                    except (BrokenPipeError,ConnectionResetError,OSError): pass
                    self.close_connection=True;return
                if target.path=='/': body=PAGE.encode();content='text/html; charset=utf-8';code=200
                elif target.path=='/api/status':
                    body=json.dumps(owner.status()).encode();content='application/json';code=200
                elif target.path=='/api/latest':
                    with owner.lock:
                        snapshot=None if owner.snapshot is None else {'result':dict(owner.snapshot['result']),'jpeg':owner.snapshot['jpeg']}
                        if snapshot is not None:
                            snapshot['result']['server_image_age_s']=owner.published_source_age+time.monotonic()-owner.published_at
                    after=parse_qs(target.query).get('after')
                    try: unchanged=bool(snapshot and after and snapshot['result']['sequence']<=int(after[0]))
                    except (ValueError,KeyError): unchanged=False
                    if unchanged: body=b'';content='application/json';code=204
                    else:
                        body=json.dumps(snapshot or {'status':'initializing'},ensure_ascii=False).encode()
                        content='application/json; charset=utf-8';code=200 if snapshot else 503
                else: body=b'Not found';content='text/plain';code=404
                self.send_response(code);self.send_header('Content-Type',content)
                self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                try: self.wfile.write(body)
                except (BrokenPipeError,ConnectionResetError): pass
        self.server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.port=self.server.server_port
        self.encoder=threading.Thread(target=self.encode_live,daemon=True,name='vlm_preview');self.encoder.start()
    def submit(self,observation):
        with self.live_condition: self.pending=observation;self.live_condition.notify_all()
    def encode_live(self):
        import io
        from PIL import Image
        previous=-1;last_time=0
        while not self.stopping.is_set():
            with self.live_condition:
                self.live_condition.wait_for(lambda:self.stopping.is_set() or (self.pending and self.pending.sequence>previous),timeout=1)
            if self.stopping.is_set(): break
            if self.stopping.wait(max(0,last_time+1/self.live_fps-time.monotonic())): break
            with self.live_condition: observation=self.pending
            if observation is None or observation.sequence<=previous: continue
            previous=observation.sequence
            try:
                with Image.open(io.BytesIO(observation.frame.jpeg)) as image:
                    image=image.convert('RGB');image.thumbnail((self.live_width,self.live_width),getattr(Image,'Resampling',Image).BILINEAR)
                    stream=io.BytesIO();image.save(stream,format='JPEG',quality=70);jpeg=stream.getvalue()
                last_time=time.monotonic()
                with self.live_condition:
                    self.live=(previous,jpeg);self.live_frames+=1
                    self.live_times=(self.live_times+[last_time])[-32:];self.live_condition.notify_all()
            except Exception as error: self.encoding_error=str(error)
    def set_processing(self,sequence=None):
        with self.lock:
            self.processing=None if sequence is None else (sequence,time.monotonic())
            if sequence is not None:self.waiting=None
    def set_waiting(self,gate,skipped):
        with self.lock:self.waiting={'reason':'scene_unchanged','recheck_in_s':gate['recheck_in_s'],'static_skipped_frames':skipped}
    def status(self):
        with self.live_condition:
            times=list(self.live_times);sequence=self.live[0] if self.live else None;count=self.live_frames
        with self.lock:
            processing=self.processing;recognized=self.snapshot['result'].get('sequence') if self.snapshot else None;waiting=self.waiting
        fps=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else 0
        live_age=time.monotonic()-times[-1] if times else None
        if live_age is not None and live_age>2: fps=0
        return {'live_sequence':sequence,'live_frames':count,'live_fps':round(fps,2),
            'live_age_s':round(live_age,2) if live_age is not None else None,
            'recognition_sequence':recognized,'processing_sequence':processing[0] if processing else None,
            'processing_s':round(time.monotonic()-processing[1],2) if processing else None,
            'preview_error':self.encoding_error,'recognition_waiting':waiting}
    def publish(self,result,jpeg,source_age_s=None):
        snapshot={'result':result,'jpeg':base64.b64encode(jpeg).decode()}
        with self.lock:
            self.snapshot=snapshot;self.published_at=time.monotonic()
            self.published_source_age=(result.get('frame_age_at_dispatch_s',0)+result.get('inference_s',0)) if source_age_s is None else source_age_s
    def close(self):
        self.stopping.set()
        with self.live_condition: self.live_condition.notify_all()
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=2);self.encoder.join(timeout=2)


def camera_loop(reader,slot,stop,events,fps,max_errors,preview=None):
    consecutive=0
    while not stop.is_set():
        start=time.monotonic()
        try:
            frame=reader.capture()
            if stop.is_set(): break
            observation=slot.put(frame);consecutive=0
            if preview: preview.submit(observation)
        except Exception as error:
            consecutive+=1
            slot.failed(error,consecutive>=max_errors)
            events.write({'event':'camera_error','error':str(error),'time_unix_ns':time.time_ns()})
            if consecutive>=max_errors: break
        stop.wait(max(0,1/fps-(time.monotonic()-start)))


def json_request(opener,url,payload=None,timeout=30):
    data=json.dumps(payload).encode() if payload is not None else None
    request=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    try:
        with opener.open(request,timeout=timeout) as response:
            raw=response.read(1024*1024+1)
    except urllib.error.HTTPError as error:
        if error.code==503: raise
        details=error.read(4096).decode(errors='replace')
        raise ValueError(f'VLM HTTP {error.code}: {details}') from error
    if len(raw)>1024*1024: raise ValueError('Response exceeds limit')
    return json.loads(raw)


def runtime_spec(args):
    spec=json.loads((PROJECT/'runtime/go2_vlm_server.json').read_text(encoding='utf-8'))
    binary=project_path(PROJECT,Path(spec['binary']))
    if not binary.is_relative_to((PROJECT/'runtime').resolve()): raise ValueError('Server must be in project runtime/')
    flags=list(spec['flags'])
    for option in ('-m','--mmproj'):
        index=flags.index(option)+1
        flags[index]=str(project_path(PROJECT,Path(flags[index])))
        if not Path(flags[index]).is_file(): raise FileNotFoundError('Missing model asset: '+flags[index])
    if not binary.is_file(): raise FileNotFoundError('Missing existing llama-server: '+str(binary))
    for option,value in (('--image-max-tokens',args.image_max_tokens),('--image-min-tokens',64)):
        if option in flags: flags[flags.index(option)+1]=str(value)
        else: flags.extend([option,str(value)])
    return binary,flags


def start_model(output,args):
    binary,flags=runtime_spec(args)
    if not os.access(binary,os.X_OK): raise PermissionError('Server is not executable; run tools/deploy_pure_vlm.sh')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    flags[flags.index('--port')+1]=str(port)
    flags+=['--device','CUDA0','--mmproj-device','CUDA0','--cache-ram','0','--log-verbosity','4',
            '--log-colors','off','--log-file',str(output/'model_backend.log')]
    env={k:v for k,v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
    env['PYTHONDONTWRITEBYTECODE']='1'
    for key,relative in (('CUDA_CACHE_PATH','cache/cuda'),('XDG_CACHE_HOME','cache'),('TMPDIR','tmp')):
        directory=PROJECT/'runtime/pure_vlm'/relative;directory.mkdir(parents=True,exist_ok=True);env[key]=str(directory)
    atomic_write(output/'model_command.json',json.dumps([str(binary),*flags],indent=2).encode())
    with (output/'model_stdio.log').open('w') as stream:
        process=subprocess.Popen([str(binary),*flags],stdout=stream,stderr=subprocess.STDOUT,
            env=env,cwd=PROJECT,start_new_session=True)
    return process,f'http://127.0.0.1:{port}'


def parser():
    result=argparse.ArgumentParser(description=__doc__)
    result.add_argument('--sdk-path',type=Path,default=Path.home()/'unitree_sdk2_python')
    result.add_argument('--interface',default='enP8p1s0')
    result.add_argument('--domain-id',type=int,default=0)
    result.add_argument('--camera-fps',type=float,default=5)
    result.add_argument('--camera-timeout',type=float,default=3)
    result.add_argument('--max-camera-errors',type=int,default=5)
    result.add_argument('--request-timeout',type=float,default=120)
    result.add_argument('--startup-timeout',type=float,default=180)
    result.add_argument('--max-frame-age',type=float,default=2)
    result.add_argument('--result-ttl',type=float,default=15)
    result.add_argument('--max-tokens',type=int,default=160)
    result.add_argument('--max-objects',type=int,default=2)
    result.add_argument('--image-max-tokens',type=int,default=256)
    modes=result.add_mutually_exclusive_group()
    modes.add_argument('--labels-only',dest='labels_only',action='store_true',help='Recognize names without predicted boxes')
    modes.add_argument('--grounding',dest='labels_only',action='store_false',help='Default: VLM-predicted boxes; verify localization manually')
    result.set_defaults(labels_only=False)
    result.add_argument('--verbose-output',action='store_true',help='Use the older verbose reply format for compatibility')
    result.add_argument('--compact-output',action='store_true',help='Legacy compact array format; native bbox_2d is the default')
    result.add_argument('--no-stabilize',action='store_true',help='Disable display continuity and unchanged-view inference gating')
    result.add_argument('--strict-display',action='store_true',help='Compatibility: hide candidates until repeatedly confirmed')
    result.add_argument('--static-gating',action='store_true',help='Opt in to unchanged-view inference pauses; disabled for motion by default')
    result.add_argument('--static-refresh',type=float,default=6,help='Recheck an unchanged view at least this often (seconds)')
    result.add_argument('--instruction',default='',help='Optional recognition focus; no robot actions')
    result.add_argument('--unconstrained-json',action='store_true',help='Compatibility only; strict response validation remains enabled')
    result.add_argument('--door-confirm-frames',type=int,default=3)
    result.add_argument('--door-max-gap',type=float,default=8)
    result.add_argument('--iterations',type=int,default=0,help='0 = continuous')
    result.add_argument('--preview-port',type=int,default=18765)
    result.add_argument('--no-preview',action='store_true')
    result.add_argument('--output',type=Path)
    result.add_argument('--image',type=Path,help='Saved-image test without loading the robot SDK')
    result.add_argument('--server-url',help='Use an already running loopback VLM server; never stop that server')
    return result


def main(argv=None):
    arguments=parser();args=arguments.parse_args(argv)
    if not 1<=args.max_objects<=8 or not 32<=args.max_tokens<=1024 or not 64<=args.image_max_tokens<=1024:
        arguments.error('Invalid object/token limits')
    if not 0<=args.preview_port<=65535 or args.iterations<0 or args.max_camera_errors<1 or args.door_confirm_frames<2:
        arguments.error('Invalid preview/iteration/confirmation settings')
    for value in (args.camera_fps,args.camera_timeout,args.request_timeout,args.startup_timeout,
                  args.max_frame_age,args.result_ttl,args.door_max_gap,args.static_refresh):
        if not math.isfinite(value) or value<=0: arguments.error('Rates and timeouts must be finite and positive')
    if len(args.instruction)>1000: arguments.error('Instruction is too long')
    if args.server_url:
        parsed=urlparse(args.server_url)
        if parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost','::1') or parsed.username or parsed.password or parsed.query or parsed.fragment:
            arguments.error('--server-url must be a local HTTP endpoint')
    stop=threading.Event();slot=LatestSlot()
    process=preview=events=camera_thread=lock_file=output=None
    handlers={};attempts=valid=errors=skipped=previous=0
    reason='complete';request_active=False;output_created=False;static_skipped=0
    scene_gate=SceneGate(min(args.static_refresh,args.result_ttl/2));stabilizer=DisplayStabilizer(show_tentative=not args.strict_display);last_valid=False
    result={'success':False,'recognition_backend':'qwen2vl_only','movement_commands_sent':False,
        'camera_exposure_timestamp_available':False,'model_mode':'external' if args.server_url else 'owned_cuda'}
    try:
        import fcntl
        lock_path=PROJECT/'live_vlm/camera_vlm.lock'
        lock_file=lock_path.open('a');fcntl.flock(lock_file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:6]
        output=project_path(PROJECT,args.output or Path('runtime/live')/run)
        output.mkdir(parents=True,exist_ok=False)
        output_created=True
        result.update(output_directory=str(output),started_unix_ns=time.time_ns(),
            max_tokens=args.max_tokens,max_objects=args.max_objects,labels_only=args.labels_only,
            image_max_tokens=args.image_max_tokens if not args.server_url else None,display_stabilization=not args.no_stabilize,
            display_policy='raw' if args.no_stabilize else 'strict' if args.strict_display else 'light',static_gating=args.static_gating)
        def request_stop(_sig,_frame):
            stop.set();result['stop_requested_unix_ns']=time.time_ns()
            if process is not None and process.poll() is None:
                try: process.terminate()
                except ProcessLookupError: pass
            if request_active: raise StopRequested()
        handlers={sig:signal.signal(sig,request_stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        if not args.no_preview:
            preview=Preview(args.preview_port);result['preview_url']=f'http://127.0.0.1:{preview.port}'
            print('[PREVIEW] '+result['preview_url'],flush=True)
        events=EventLog(output/'events.jsonl')
        if args.server_url: url=args.server_url.rstrip('/')
        else:
            print('[VLM] Starting the existing Qwen2-VL CUDA server...',flush=True)
            process,url=start_model(output,args);result['model_pid']=process.pid
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline=time.monotonic()+args.startup_timeout
        while not stop.is_set():
            if process and process.poll() is not None: raise RuntimeError('Model exited; inspect model logs')
            try: json_request(opener,url+'/health',timeout=2);break
            except (urllib.error.URLError,TimeoutError): pass
            if time.monotonic()>=deadline: raise TimeoutError('Model startup timed out')
            stop.wait(.3)
        if stop.is_set(): raise StopRequested()
        observer=DoorObserver(args.door_confirm_frames,args.door_max_gap)
        if args.image:
            jpeg=args.image.read_bytes();width,height=__import__('go2_camera_reader').jpeg_dimensions(jpeg)
            now=time.time_ns()
            from go2_camera_reader import CameraFrame
            observation=slot.put(CameraFrame(jpeg,width,height,now,now,0))
            if preview: preview.submit(observation)
            result['input_mode']='saved_image';limit=1
        else:
            reader=Go2CameraReader(args.interface,args.domain_id,args.camera_timeout,args.sdk_path)
            result.update(sdk_file=reader.sdk_file,input_mode='sdk_camera')
            camera_thread=threading.Thread(target=camera_loop,args=(reader,slot,stop,events,
                args.camera_fps,args.max_camera_errors,preview),daemon=True,name='vlm_camera')
            camera_thread.start();limit=args.iterations
        print('[VLM] Pure VLM recognition active. Ctrl+C stops this session.',flush=True)
        while not stop.is_set() and (limit==0 or attempts<limit):
            if slot.fatal_error: raise CameraError(slot.fatal_error)
            observation=slot.after(previous)
            if observation is None: continue
            frame=observation.frame
            age=(time.monotonic_ns()-observation.received_monotonic_ns)/1e9
            skipped+=max(0,observation.sequence-previous-1);previous=observation.sequence
            if age>args.max_frame_age:
                skipped+=1;events.write({'event':'stale_frame_skipped','sequence':previous,'age_s':age})
                if args.image: raise RuntimeError('Saved-image test became stale before dispatch')
                continue
            view_fingerprint=None;gate={'changed':True,'skip':False}
            if not args.no_stabilize:
                view_fingerprint,gate=scene_gate.inspect(frame.jpeg,time.monotonic(),stabilizer.pending or not last_valid)
                gate['skip']=gate['skip'] and args.static_gating
                gate['enabled']=args.static_gating
                if gate['skip'] and not args.image:
                    static_skipped+=1
                    if preview:preview.set_waiting(gate,static_skipped)
                    continue
                scene_gate.dispatched(view_fingerprint,time.monotonic())
            record={'event':'recognition','schema':'vlm_grounded_scene/v1','sequence':previous,
                'status':'ok','source':'qwen2vl_only','detections':[],'labels':[],
                'width':frame.width,'height':frame.height,'confidence_calibrated':False,
                'coordinate_system':'normalized_0_1000','input_jpeg_sha256':hashlib.sha256(frame.jpeg).hexdigest(),
                'request_start_unix_ns':frame.request_start_unix_ns,'response_received_unix_ns':frame.response_received_unix_ns,
                'sensor_exposure_stamp_ns':None,'timestamp_source':'host_request_response_interval',
                'frame_age_at_dispatch_s':age,'display_ttl_s':args.result_ttl,
                'navigation_ready':False,'occupancy_grid':None,'route':None,
                'movement_commands_sent':False}
            record['scene_gate']=gate
            stages={'camera_rpc_ms':getattr(frame,'request_duration_ms',None),'frame_wait_ms':age*1000}
            record['stage_timings_ms']=stages
            stage_start=time.perf_counter();record['image_quality']=image_quality(frame.jpeg)
            stages['input_quality_ms']=(time.perf_counter()-stage_start)*1000
            stage_start=time.perf_counter()
            native_mode=not (args.compact_output or args.verbose_output or args.labels_only)
            if native_mode:
                payload=build_native_request(base64.b64encode(frame.jpeg).decode(),args.max_tokens,args.max_objects,
                    args.instruction,not args.unconstrained_json)
            else:
                payload=build_request(base64.b64encode(frame.jpeg).decode(),args.max_tokens,args.max_objects,
                    args.labels_only,args.instruction,not args.unconstrained_json,compact=not args.verbose_output)
            payload.update(cache_prompt=False,seed=42)
            stages['request_build_ms']=(time.perf_counter()-stage_start)*1000
            record['request_wire_format']='native_bbox_2d/v1' if native_mode else 'verbose/v1' if args.verbose_output else 'compact/v1'
            start=time.monotonic();attempts+=1
            try:
                if not record['image_quality']['usable']:
                    raise ValueError('insufficient_visual_detail')
                request_active=True
                if preview: preview.set_processing(previous)
                stage_start=time.perf_counter()
                try: response=json_request(opener,url+'/v1/chat/completions',payload,args.request_timeout)
                finally: request_active=False
                stages['http_total_ms']=(time.perf_counter()-stage_start)*1000
                stage_start=time.perf_counter()
                choice=response['choices'][0];record['raw_reply']=choice['message']['content']
                record['finish_reason']=choice.get('finish_reason');record['usage']=response.get('usage')
                record['model_timings']=response.get('timings')
                parse=parse_native if native_mode else parse_recognition if args.verbose_output else parse_compact
                record['detections'],record['normalization_steps']=parse(record['raw_reply'],
                    frame.width,frame.height,previous,choice.get('finish_reason'),args.max_objects,args.labels_only)
                record['labels']=list(dict.fromkeys(d['label'] for d in record['detections']))
                stages['response_parse_ms']=(time.perf_counter()-stage_start)*1000
                record['backend_breakdown_ms']=backend_breakdown(output/'model_backend.log',record['model_timings'])
                if (time.monotonic_ns()-observation.received_monotonic_ns)/1e9>args.result_ttl:
                    record.update(status='stale_result',recognized_detections=record['detections'],detections=[],labels=[])
            except Exception as error:
                if stop.is_set(): break
                record.update(status='invalid_response',detections=[],labels=[],error=str(error))
                if str(error)=='insufficient_visual_detail':record['status']='insufficient_visual_detail'
            if stop.is_set(): break
            last_valid=record['status']=='ok'
            if args.no_stabilize:
                record['display_detections']=record['detections'];record['display_stability']={'state':'disabled','pending':False}
            else:
                record['display_detections'],record['display_stability']=stabilizer.update(record['detections'],previous,
                    observation.received_monotonic_ns/1e9,frame.width,frame.height,valid=last_valid,view_changed=gate.get('view_changed',gate['changed']))
            record['door_exit']=observer.update(record['detections'],previous,frame.response_received_unix_ns,
                valid=record['status']=='ok')
            record.update(inference_s=time.monotonic()-start,completed_unix_ns=time.time_ns(),
                slam_handoff={'source_image_sha256':record['input_jpeg_sha256'],
                    'capture_interval_unix_ns':[frame.request_start_unix_ns,frame.response_received_unix_ns],
                    'sensor_exposure_stamp_ns':None,'calibration_version':None,'map_epoch':None,
                    'T_odom_base_at_capture':None,'T_base_camera_optical':None,'metric_geometry':None,'ready':False})
            if record['status']=='ok': valid+=1
            else: errors+=1
            stage_start=time.perf_counter()
            atomic_write(output/'latest.jpg',frame.jpeg)
            stages['source_write_ms']=(time.perf_counter()-stage_start)*1000
            stage_start=time.perf_counter()
            try: atomic_write(output/'latest_annotated.jpg',annotate(frame.jpeg,record['detections']))
            except Exception as error: record['annotation_warning']=str(error)
            try:atomic_write(output/'latest_display.jpg',annotate(frame.jpeg,record['display_detections']))
            except Exception as error:record['display_annotation_warning']=str(error)
            stages['annotation_and_write_ms']=(time.perf_counter()-stage_start)*1000
            stage_start=time.perf_counter()
            atomic_write(output/'latest_result.json',json.dumps(record,ensure_ascii=False,indent=2).encode())
            stages['result_metadata_write_ms']=(time.perf_counter()-stage_start)*1000
            stage_start=time.perf_counter()
            if preview: preview.publish(record,frame.jpeg,(time.monotonic_ns()-observation.received_monotonic_ns)/1e9)
            if preview: preview.set_processing()
            stages['preview_publish_ms']=(time.perf_counter()-stage_start)*1000
            stages['received_to_publish_ms']=(time.monotonic_ns()-observation.received_monotonic_ns)/1e6
            events.write(record)
            print(f'[VLM] frame={previous} {record["inference_s"]:.2f}s status={record["status"]} objects='
                +(', '.join(record['labels']) or '(none)'),flush=True)
            if process and process.poll() is not None: raise RuntimeError('Model process exited')
        if stop.is_set(): reason='stopped'
    except StopRequested: reason='stopped'
    except BlockingIOError:
        reason='error';result['error']='Another live VLM session is running; stop that session with Ctrl+C first'
    except Exception as error: reason='error';result['error']=str(error)
    finally:
        stop.set()
        if process and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill();process.wait()
        if camera_thread: camera_thread.join(timeout=args.camera_timeout+2)
        if preview: preview.close()
        if events and (camera_thread is None or not camera_thread.is_alive()): events.close()
        for sig,handler in handlers.items(): signal.signal(sig,handler)
        if lock_file: lock_file.close()
        if output_created:
            log='\n'.join(p.read_text(errors='replace') for p in (output/'model_backend.log',output/'model_stdio.log') if p.exists())
            counts=re.findall(r'offloaded\s+(\d+)/(\d+)\s+layers',log,re.I)
            result.update(status=reason,attempts=attempts,valid_results=valid,invalid_results=errors,
                captured_frames=slot.captured,camera_errors=slot.errors,skipped_frames=skipped,
                static_skipped_frames=static_skipped,
                model_stopped=process is None or process.poll() is not None,
                camera_stopped=camera_thread is None or not camera_thread.is_alive(),
                gpu_offload_verified=any(int(a)==int(b) and int(a)>0 for a,b in counts),
                vision_cuda_verified=bool(re.search(r'mtmd_backends: using CUDA0 backend',log)),
                completed_unix_ns=time.time_ns())
            backend_ok=bool(args.server_url) or (result['gpu_offload_verified'] and result['vision_cuda_verified'])
            result['success']=(reason in ('complete','stopped') and valid>0 and errors==0 and
                result['model_stopped'] and result['camera_stopped'] and backend_ok)
            atomic_write(output/'RESULT.json',json.dumps(result,indent=2).encode())
        if result.get('error'): print('[VLM] '+result['error'],file=sys.stderr,flush=True)
        print('RESULT_JSON='+json.dumps(result),flush=True)
    return 0 if result['success'] or (reason=='stopped' and not result.get('error')) else 1


if __name__=='__main__': raise SystemExit(main())


