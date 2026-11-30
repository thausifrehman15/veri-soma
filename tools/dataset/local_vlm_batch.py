"""Local Intel OpenVINO VLM pre-annotation, resumable and explicitly unreviewed."""
import argparse
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'runtime/local_annotation/openvino_deps'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import numpy as np
from PIL import Image,ImageDraw,ImageFont
try:
    import openvino as ov
    import openvino_genai as genai
except ImportError:
    ov = None
    genai = None

DATA=Path('C:/Users/Maggie77/Desktop/VLM_Finetune_Data/run04_20min')
MODEL=PROJECT/'runtime/local_annotation/models/Qwen3-VL-4B-Instruct-int4-ov'
MODEL_ID='OpenVINO/Qwen3-VL-4B-Instruct-int4-ov'
COLORS={'door_open':'#00d6a3','door_closed':'#ff9b31','table':'#00b7ff','chair':'#50d265','person':'#f36bca'}
PROMPT=('Locate up to 4 prominent room-entry doorways, people, tables and chairs. Prioritize doorways. '
        'Allowed labels: door_open, door_closed, table, chair, person. '
        'For each doorway, ONE box must enclose its entire visible entrance, from left outer jamb to right outer jamb, '
        'including BOTH leaves and the passage opening, even when a leaf is swung open. '
        'door_open: the entrance has a visibly open passage. door_closed: the leaves are shut. '
        'A plain full-size room door with a handle counts as a door; cabinets, windows, wall seams, murals and narrow ambiguous edge strips do NOT. '
        'If door identity or state is unclear, omit it. Do not label pictures/posters as real people. '
        'Box each whole visible object, not only a part. Multiple instances are allowed. '
        'Output ONLY a compact JSON array: [{"label":"chair","bbox_2d":[x1,y1,x2,y2]}]. '
        'Coordinates must be integers normalized to 0-1000, x1<x2 and y1<y2. Return [] if none. No explanation or markdown.')
SCHEMA={'type':'array','maxItems':4,'items':{'type':'object','properties':{
    'bbox_2d':{'type':'array','items':{'type':'integer','minimum':0,'maximum':1000},'minItems':4,'maxItems':4},
    'label':{'type':'string','enum':list(COLORS)}},'required':['bbox_2d','label'],'additionalProperties':False}}
STRUCTURED=genai.StructuredOutputConfig(json_schema=json.dumps(SCHEMA)) if genai is not None else None


class PredictionFormatError(ValueError):
    def __init__(self,error,evidence):
        super().__init__(str(error));self.evidence=evidence


def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    for attempt in range(15):
        try:
            temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path);return
        except PermissionError:
            if attempt==14:raise
            time.sleep(.05*(attempt+1))


def parse(raw,width,height):
    text=raw.strip();changes=[]
    if text.startswith('```') and text.endswith('```'):
        text=re.sub(r'^```(?:json)?\s*','',text,flags=re.I)[:-3].strip();changes.append('removed_markdown')
    data=json.loads(text)
    if not isinstance(data,list):raise ValueError('Expected JSON array')
    boxes=[]
    aliases={'open_door':'door_open','closed_door':'door_closed'}
    for obj in data:
        if not isinstance(obj,dict):raise ValueError('Invalid object')
        label=aliases.get(obj.get('label'),obj.get('label'))
        if label not in COLORS:raise ValueError('Unknown class: '+str(label))
        b=obj.get('bbox_2d')
        if not isinstance(b,list) or len(b)!=4 or any(isinstance(v,bool) or not isinstance(v,(float,int)) or not np.isfinite(v) for v in b):raise ValueError('Invalid bbox')
        x1,y1,x2,y2=[round(v) for v in b]
        if not (0<=x1<x2<=1000 and 0<=y1<y2<=1000):raise ValueError('Normalized bbox out of bounds')
        pixel=[label,round(x1/1000*width),round(y1/1000*height),round(x2/1000*width),round(y2/1000*height)]
        if pixel[1]>=pixel[3] or pixel[2]>=pixel[4]:raise ValueError('Empty pixel bbox')
        if pixel not in boxes:boxes.append(pixel)
        else:changes.append('removed_exact_duplicate')
    if len(boxes)>4:changes.append('kept_4_largest')
    boxes=sorted(boxes,key=lambda b:(b[3]-b[1])*(b[4]-b[2]),reverse=True)[:4]
    return boxes,changes


def pipeline(device):
    cache=PROJECT/'runtime/local_annotation/ov_cache'/device
    cache.mkdir(parents=True,exist_ok=True)
    config={'CACHE_DIR':str(cache),'PERFORMANCE_HINT':'LATENCY'}
    if device=='CPU':config['INFERENCE_NUM_THREADS']=8
    return genai.VLMPipeline(str(MODEL),device,**config)


def infer(pipe,identity,path,width,height,max_tokens=240):
    source=path.read_bytes()
    image=Image.open(io.BytesIO(source)).convert('RGB');image.thumbnail((768,432))
    tensor=ov.Tensor(np.asarray(image)[None].copy())
    started=time.monotonic()
    result=pipe.generate(PROMPT,image=tensor,max_new_tokens=max_tokens,do_sample=False,structured_output_config=STRUCTURED)
    seconds=time.monotonic()-started
    texts=getattr(result,'texts',None)
    raw=texts[0] if texts is not None else str(result)
    record={'id':identity,'model':MODEL_ID,'raw':raw,'inference_s':round(seconds,3),
            'input_size':image.size,'source_sha256':hashlib.sha256(source).hexdigest(),
            'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),
            'human_reviewed':False,'pending_review':True}
    try:boxes,corrections=parse(raw,width,height)
    except (ValueError,TypeError) as error:raise PredictionFormatError(error,record) from error
    return dict(record,boxes=boxes,format_corrections=corrections)


def overlay(record,path,out):
    image=Image.open(path).convert('RGB');draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',30)
    for label,x1,y1,x2,y2 in record['boxes']:
        draw.rectangle((x1,y1,x2,y2),outline=COLORS[label],width=6)
        draw.text((x1+4,min(y1+4,image.height-35)),label,fill=COLORS[label],font=font,stroke_width=1,stroke_fill='black')
    image.thumbnail((1280,720));image.save(out,quality=94)


def import_results(items):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open('http://127.0.0.1:18767/api/index',timeout=20) as stream:index=json.load(stream)
    if Path(index['root']).resolve()!=DATA.resolve():raise RuntimeError('Editor points to another dataset')
    body=json.dumps({'items':items}).encode()
    request=urllib.request.Request('http://127.0.0.1:18767/api/import',data=body,
        headers={'Content-Type':'application/json','X-Annotation-Token':index['token']})
    with opener.open(request,timeout=120) as stream:return json.load(stream)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=('CPU','GPU'),default='GPU')
    ap.add_argument('--benchmark',action='store_true')
    ap.add_argument('--benchmark-tag',default='')
    ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args();out=DATA/'batch_2000';out.mkdir(exist_ok=True)
    if not re.fullmatch('[a-zA-Z0-9_-]*',args.benchmark_tag):ap.error('Invalid benchmark tag')
    status=out/('benchmark_status.json' if args.benchmark else 'progress.json')
    atomic_json(status,{'phase':'loading_model','device':args.device,'model':MODEL_ID})
    print('LOADING',args.device,MODEL_ID,flush=True)
    loaded=time.monotonic();pipe=pipeline(args.device)
    print('MODEL_READY_SECONDS',round(time.monotonic()-loaded,1),flush=True)
    if args.benchmark:
        samples=json.loads((DATA/'annotations/seed_samples.json').read_text())
        ids=['frame_001134','frame_008261','frame_007725','frame_008971','negative_wall_car_mural_004410']
        records=[];preview=out/'benchmark_previews'/args.benchmark_tag;preview.mkdir(parents=True,exist_ok=True)
        for identity in ids:
            sample=next(s for s in samples if s['id']==identity)
            try:
                record=infer(pipe,identity,DATA/sample['image'],sample['width'],sample['height'])
                record['reference_boxes']=sample['boxes'];record['status']='ok'
                overlay(record,DATA/sample['image'],preview/(identity+'.jpg'))
            except Exception as error:record=dict(getattr(error,'evidence',{}),id=identity,status='failed',error=repr(error))
            records.append(record)
            atomic_json(status,{'phase':'benchmarking','device':args.device,'completed':len(records),'records':records})
            print(json.dumps(record,ensure_ascii=True),flush=True)
        suffix='_'+args.benchmark_tag if args.benchmark_tag else ''
        atomic_json(out/f'benchmark_{args.device.lower()}{suffix}.json',{'device':args.device,'model':MODEL_ID,'prompt':PROMPT,'records':records})
        atomic_json(status,{'phase':'complete','device':args.device,'records':records})
        return
    manifest=json.loads((out/'selection_manifest.json').read_text())
    wanted=[r for r in manifest['items'] if not r['preserve_existing']]
    if args.limit:wanted=wanted[:args.limit]
    result_file=out/'model_predictions.jsonl';done={}
    if result_file.exists():
        for line in result_file.read_text(encoding='utf-8').splitlines():
            try:r=json.loads(line);done[r['id']]=r
            except ValueError:continue
    failures=[];pending=[];start=time.monotonic();new_seconds=[]
    with result_file.open('a',encoding='utf-8') as stream:
        for row in wanted:
            if (out/'stop_requested').exists():break
            if row['id'] in done:continue
            image=DATA/row['image']
            if hashlib.sha256(image.read_bytes()).hexdigest()!=row['sha256']:raise RuntimeError('Original image changed: '+str(image))
            record=None
            for attempt in range(2):
                try:
                    record=infer(pipe,row['id'],image,row['width'],row['height'],240 if attempt==0 else 320)
                    record.update(device=args.device,source_frame=row['frame_index'])
                    break
                except Exception as error:
                    record=None;last_error=repr(error);last_evidence=getattr(error,'evidence',{})
            if record is None:
                failures.append({'id':row['id'],'error':last_error,'evidence':last_evidence})
                atomic_json(out/'failed_predictions.json',failures)
            else:
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                done[row['id']]=record;pending.append(record);new_seconds.append(record['inference_s'])
            if len(pending)>=25:
                try:import_results(pending);pending=[]
                except Exception as error:print('EDITOR_IMPORT_DELAYED',repr(error),flush=True)
            average=sum(new_seconds[-50:])/len(new_seconds[-50:]) if new_seconds else None
            state={'phase':'annotating','device':args.device,'model':MODEL_ID,
                   'completed_new':len(done),'target_new':len(wanted),'failures':len(failures),
                   'existing_samples':len(manifest['existing_ids']),'current_id':row['id'],
                   'recent_seconds_per_image':average,'eta_seconds':max(0,len(wanted)-len(done))*average if average else None,
                   'elapsed_s':round(time.monotonic()-start,1),'updated_unix_ns':str(time.time_ns())}
            atomic_json(status,state)
            print(json.dumps({k:state[k] for k in ('completed_new','target_new','failures','current_id','recent_seconds_per_image','eta_seconds')}),flush=True)
    all_records=[done[r['id']] for r in wanted if r['id'] in done]
    merged=import_results(all_records)
    summary={'phase':'complete' if len(all_records)==len(wanted) else 'stopped' if (out/'stop_requested').exists() else 'incomplete',
             'model':MODEL_ID,'device':args.device,'valid_new_predictions':len(all_records),
             'target_new':len(wanted),'failures':failures,'editor_import':merged,
             'prompt':PROMPT,'schema':SCHEMA,
             'annotation_kind':'automatic_preannotation_pending_user_review','completed_unix_ns':str(time.time_ns())}
    atomic_json(out/'batch_report.json',summary);atomic_json(status,summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
