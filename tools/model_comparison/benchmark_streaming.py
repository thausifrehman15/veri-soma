"""Saved-image GPU validation: first whole-box delivery versus full completion."""
import argparse,hashlib,json,os,signal,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'live_vlm'),str(ROOT/'camera_sdk'),str(Path(__file__).parent)]
from go2_qwen3_fast import Qwen3Server,publish
from vlm_gpu_benchmark import placement


def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'runtime/stream_validation'):ap.error('Output must stay in runtime/stream_validation')
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:argv0=os.fsdecode((proc/'cmdline').read_bytes().split(b'\0',1)[0])
        except OSError:continue
        if Path(argv0).name=='llama-server':raise RuntimeError('Another model server is running; left untouched')
    out.mkdir(parents=True,exist_ok=False);view=out/'view';view.mkdir()
    sources=[ROOT/'results/model_comparison/inputs/00000478.jpg',
             ROOT/'runtime/reference_inputs/20261123/chairs_wall.jpg',
             ROOT/'runtime/reference_inputs/20261123/person_chair.jpg']
    inputs=[{'image':p.stem,'path':str(p.relative_to(ROOT)),'jpeg':p.read_bytes()} for p in sources]
    report={'phase':'loading','model':'Qwen3-VL-2B Q8_0','vision':'FP16','profile':'array_four',
            'scope':'Saved JPEG to validated complete item callback, not browser paint or camera exposure latency.',
            'settings':{'image_max_tokens':512,'max_output_tokens':160,'max_objects':4,'repeats':2},
            'inputs':[{k:v for k,v in item.items() if k!='jpeg'}|{'sha256':hashlib.sha256(item['jpeg']).hexdigest()} for item in inputs],
            'records':[]}
    def stop(*unused):raise KeyboardInterrupt
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop)
    server=Qwen3Server(out/'model',512,'2b','Q8_0',ROOT/'runtime/llama_cpp_48ac7369/bin/llama-server')
    try:
        save(out/'results.json',report)
        with server:
            for streaming in (False,True):
                warm=server.infer(inputs[0]['jpeg'],'array_four',on_update=(lambda r:None) if streaming else None)
                if warm['status']!='ok':raise RuntimeError('Warmup failed: '+str(warm))
            report['gpu_placement']=placement(out/'model')
            if not all(report['gpu_placement'][k] for k in ('all_language_layers_cuda','vision_cuda')):
                raise RuntimeError('GPU placement was not verified')
            report['phase']='benchmarking';save(out/'results.json',report)
            for repeat in range(2):
                for index,item in enumerate(inputs):
                    for streaming in ((False,True) if (repeat+index)%2==0 else (True,False)):
                        updates=[];start=time.monotonic()
                        def update(record):
                            publish(view,record,item['jpeg'])
                            stored=json.loads((view/'analysis.json').read_text())
                            if stored['result']['input_sha256']!=hashlib.sha256(item['jpeg']).hexdigest():
                                raise RuntimeError('Published image hash mismatch')
                            updates.append({'seconds':time.monotonic()-start,'status':record['status'],
                                            'boxes':len(record['detections']),'is_final':record['is_final']})
                        result=server.infer(item['jpeg'],'array_four',on_update=update if streaming else None)
                        update(result)
                        record={'image':item['image'],'repeat':repeat,'streaming':streaming,'updates':updates,'result':result}
                        report['records'].append(record);save(out/'results.json',report)
                        print(json.dumps({'image':item['image'],'streaming':streaming,'status':result['status'],
                                          'first_box_s':result['first_box_s'],'full_s':result['inference_s']}),flush=True)
            report['phase']='complete'
    except BaseException as error:
        report.update(phase='failed',error=repr(error));raise
    finally:
        server.close();report['server_stopped']=server.process is None or server.process.poll() is not None
        report['inputs_unchanged']=all(hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256'] for item in report['inputs'])
        save(out/'results.json',report)
    print('COMPLETE='+str(out),flush=True)


if __name__=='__main__':main()
