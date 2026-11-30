"""Saved-JPEG Qwen3 CUDA benchmark, with backend placement evidence and timings."""
import argparse,base64,hashlib,json,os,re,shutil,signal,socket,statistics,subprocess,sys,time,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'live_vlm'),str(ROOT/'camera_sdk')]
from go2_live_vlm import runtime_spec,parser as live_parser,json_request
from go2_vlm_timings import backend_breakdown
from go2_camera_reader import jpeg_dimensions
from qwen3_fourclass import request,parse,PROFILES
from go2_qwen3_fast import telemetry


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def save(path,data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2),encoding='utf-8');temporary.replace(path)


def placement(out):
    text='\n'.join(p.read_text(errors='replace') for p in (out/'backend.log',out/'stdio.log') if p.exists())
    counts=re.findall(r'offloaded\s+(\d+)/(\d+)\s+layers',text,re.I)
    evidence=[line for line in text.splitlines() if any(word in line.lower() for word in
        ('offloaded','using cuda','cuda0 model buffer','cuda0 kv buffer','mtmd_backends','flash_attn'))]
    return {'all_language_layers_cuda':any(int(a)==int(b) and int(a)>0 for a,b in counts),
            'vision_cuda':bool(re.search(r'mtmd_backends: using CUDA0 backend',text)),
            'offloaded_layer_counts':counts,'log_evidence':list(dict.fromkeys(evidence))}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--profiles',nargs='+',choices=PROFILES,default=['light_four'])
    ap.add_argument('--quantization',choices=('Q8_0','Q4_K_M'),default='Q8_0')
    args=ap.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'runtime/vlm_gpu_benchmark'):ap.error('Output must stay in runtime/vlm_gpu_benchmark')
    if not 2<=args.repeats<=10:ap.error('repeats must be between 2 and 10')
    if len(set(args.profiles))!=len(args.profiles):ap.error('Profiles must be unique')
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit():
            try:
                executable=(proc/'exe').resolve().name
            except OSError:executable=''
            try:
                argv0=os.fsdecode((proc/'cmdline').read_bytes().split(b'\0',1)[0])
            except OSError:argv0=''
            # Ollama can expose llama-server in argv[0] with a different exe name.
            if executable=='llama-server' or Path(argv0).name=='llama-server':
                raise RuntimeError('Another inference server is running; not stopped')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise RuntimeError('Output already contains a result')
    engine=ROOT/'runtime/llama_cpp_48ac7369/bin/llama-server'
    folder=ROOT/'models/Qwen3-VL-2B-Instruct-GGUF'
    language=folder/f'Qwen3VL-2B-Instruct-{args.quantization}.gguf';vision=folder/'mmproj-Qwen3VL-2B-Instruct-F16.gguf'
    config=ROOT/'runtime/go2_vlm_server.json';config_before=sha(config)
    assets=[engine,language,vision]
    metadata={'phase':'preparing','model':'Qwen3-VL-2B-Instruct '+args.quantization,'quantization':args.quantization,'vision':'FP16 mmproj',
              'scope':'JPEG available in host memory to parsed VLM result; no camera, motion or overlay',
              'gpu_scope':'Language model layers and vision model on CUDA. JPEG parsing, tokenization, grammar/sampling, HTTP and Python control may use CPU; not an all-GPU transport pipeline.',
              'deepstream_in_path':False,
              'input_boundary':'Original JPEG over llama-server HTTP; no direct NVMM/CUDA tensor input or zero-copy reuse is claimed.',
              'settings':{'image_max_tokens':512,'max_output_tokens':160,'max_objects':4,'profile':args.profiles[0] if len(args.profiles)==1 else 'paired_profiles','profiles':args.profiles,
                          'cache_prompt':False,'temperature':0,'seed':42,'threads':6,'batch':2048,'ubatch':512,
                          'context':4096,'kv':'f16','flash_attention':True},
              'assets':{str(p.relative_to(ROOT)):sha(p) for p in assets},
              'protocol_sha256':sha(ROOT/'live_vlm/qwen3_fourclass.py'),
              'request_templates':{p:request('',p,4,160) for p in args.profiles},'inputs':[],'records':[]}
    try:
        power=subprocess.run(['/usr/sbin/nvpmodel','-q'],capture_output=True,text=True,timeout=10)
        metadata['power_mode_readonly']=power.stdout+power.stderr
    except OSError as error:metadata['power_mode_readonly']=str(error)
    paths=[ROOT/'results/model_comparison/inputs'/f'{name}.jpg' for name in ('00000478','00002190','00002214','00002235')]
    paths += [ROOT/'runtime/reference_inputs/20261123'/f'{name}.jpg' for name in ('chairs_wall','person_chair')]
    inputs=[]
    for path in paths:
        data=path.read_bytes();width,height=jpeg_dimensions(data)
        inputs.append({'id':path.stem,'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(data).hexdigest(),
                       'width':width,'height':height,'jpeg':data})
    metadata['inputs']=[{k:v for k,v in item.items() if k!='jpeg'} for item in inputs]
    _,flags=runtime_spec(live_parser().parse_args(['--image-max-tokens','512']))
    def option(key,value):
        if key in flags:flags[flags.index(key)+1]=str(value)
        else:flags.extend([key,str(value)])
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    for key,value in {'-m':language,'--mmproj':vision,'--alias':'qwen3vl-2b','--port':port,
                      '--host':'127.0.0.1','--device':'CUDA0','--mmproj-device':'CUDA0','-ngl':99,
                      '-fa':'on','-b':2048,'-ub':512,'-tb':6,'-ctk':'f16','-ctv':'f16',
                      '--cache-ram':0,'--log-verbosity':4,'--log-colors':'off','--log-file':out/'backend.log'}.items():option(key,value)
    if '--no-mmproj-offload' in flags:raise RuntimeError('CPU vision override found')
    command=[str(engine),*flags];save(out/'command.json',command)
    environment={k:v for k,v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
    for key,relative in (('CUDA_CACHE_PATH','cache/cuda'),('XDG_CACHE_HOME','cache'),('TMPDIR','tmp')):
        directory=out/relative;directory.mkdir(parents=True,exist_ok=True);environment[key]=str(directory)
    environment['PYTHONDONTWRITEBYTECODE']='1'
    server=monitor=None;opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));url=f'http://127.0.0.1:{port}'
    def stop(*unused):raise KeyboardInterrupt
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop)
    def call(item,profile):
        before=telemetry()
        started=time.perf_counter();width,height=jpeg_dimensions(item['jpeg'])
        payload=request(base64.b64encode(item['jpeg']).decode(),profile,4,160);payload['model']='qwen3vl-2b'
        prepared=time.perf_counter()
        sent=time.perf_counter();response=json_request(opener,url+'/v1/chat/completions',payload,150);received=time.perf_counter()
        choice=response['choices'][0];raw=choice['message']['content'];error=None;detections=[]
        parse_start=time.perf_counter()
        try:detections=parse(raw,profile,width,height,finish_reason=choice.get('finish_reason'),max_objects=4)
        except Exception as failure:error=str(failure)
        parsed=time.perf_counter()
        return {'image':item['id'],'profile':profile,'source_sha256':item['sha256'],
                'request_sha256':hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
                'client_prepare_ms':(prepared-started)*1000,'inference_s':received-sent,
                'parse_ms':(parsed-parse_start)*1000,'jpeg_to_result_s':parsed-started,
                'raw':raw,'finish_reason':choice.get('finish_reason'),'timings':response.get('timings',{}),
                'backend_breakdown_ms':backend_breakdown(out/'backend.log',response.get('timings')),
                'status':'invalid_response' if error else 'ok','parse_error':error,'detections':detections,
                'nonempty':bool(detections),'before_temperature_c':before,'after_temperature_c':telemetry()},response
    try:
        metadata['phase']='loading_model';save(out/'results.json',metadata);started=time.monotonic()
        with (out/'stdio.log').open('w') as stream:
            server=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                                    stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        if shutil.which('tegrastats'):
            with (out/'tegrastats_stdio.log').open('w') as stream:
                monitor=subprocess.Popen(['tegrastats','--interval','200','--logfile',str(out/'tegrastats.log')],
                                         stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        while True:
            if server.poll() is not None:raise RuntimeError('Model server exited; see stdio.log')
            try:json_request(opener,url+'/health',timeout=2);break
            except (OSError,urllib.error.HTTPError):pass
            if time.monotonic()-started>180:raise TimeoutError('Model startup timed out')
            time.sleep(.25)
        metadata['startup_s']=time.monotonic()-started
        for profile in args.profiles:
            warm,response=call(inputs[0],profile);save(out/f'warmup_{profile}.json',response)
        metadata['gpu_placement']=placement(out)
        if not metadata['gpu_placement']['all_language_layers_cuda'] or not metadata['gpu_placement']['vision_cuda']:
            raise RuntimeError('Full language-layer and vision CUDA placement was not verified')
        metadata['phase']='benchmarking';save(out/'results.json',metadata)
        print('GPU_VERIFIED '+json.dumps(metadata['gpu_placement']),flush=True)
        for round_index in range(args.repeats):
            order=inputs if round_index%2==0 else list(reversed(inputs))
            for image_index,item in enumerate(order):
                profiles=args.profiles if (round_index+image_index)%2==0 else list(reversed(args.profiles))
                for profile in profiles:
                    record,response=call(item,profile);record['round']=round_index;metadata['records'].append(record)
                    save(out/f'{round_index}_{profile}_{item["id"]}_response.json',response);save(out/'results.json',metadata)
                    print(json.dumps({k:record[k] for k in ('round','profile','image','inference_s','status','nonempty')}),flush=True)
        metadata['summary']=[]
        for item in inputs:
          for profile in args.profiles:
            rows=[r for r in metadata['records'] if r['image']==item['id'] and r['profile']==profile]
            metadata['summary'].append({'image':item['id'],'profile':profile,'runs':len(rows),
                'median_inference_s':statistics.median(r['inference_s'] for r in rows),
                'median_jpeg_to_result_s':statistics.median(r['jpeg_to_result_s'] for r in rows),
                'median_prompt_ms':statistics.median(r['timings']['prompt_ms'] for r in rows),
                'median_decode_ms':statistics.median(r['timings']['predicted_ms'] for r in rows),
                'predicted_n':[r['timings']['predicted_n'] for r in rows],
                'median_decode_tokens_s':statistics.median(r['timings']['predicted_per_second'] for r in rows),
                'valid':sum(r['status']=='ok' for r in rows),'nonempty':sum(r['nonempty'] for r in rows)})
        metadata['phase']='complete'
    except BaseException as error:
        metadata.update(phase='failed',error=repr(error));raise
    finally:
        for process in (server,monitor):
            if process and process.poll() is None:
                process.terminate()
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        metadata.update(server_stopped=server is None or server.poll() is not None,
                        input_hashes_unchanged=all(sha(ROOT/item['path'])==item['sha256'] for item in inputs),
                        live_config_unchanged=sha(config)==config_before,
                        completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        save(out/'results.json',metadata)
    print('COMPLETE '+str(out),flush=True)


if __name__=='__main__':main()
