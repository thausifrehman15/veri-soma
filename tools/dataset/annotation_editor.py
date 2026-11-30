"""Loopback-only, editable grounding labels. Originals are never written."""
import argparse
import collections
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import io
import math
import os
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw, ImageFont

COLORS={'door_open':'#00d6a3','door_closed':'#ff9b31','table':'#00b7ff','chair':'#50d265','person':'#f36bca'}
PROMPT=('<image>Detect up to four prominent, clearly visible objects in classes door_open, door_closed, table, chair, person. '
        'A door is a room-entry doorway assembly, not a cabinet or wall graphic. Use door_open for visibly open and '
        'door_closed for visibly closed doors. Do not guess uncertain states. Enclose visible objects only. '
        'Output a minified JSON array with label and bbox_2d in integer 0-1000 coordinates. Return [] if none.')


def atomic(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    for attempt in range(15):
        try:
            if isinstance(text,bytes):temp.write_bytes(text)
            else:temp.write_text(text,encoding='utf-8')
            temp.replace(path)
            return
        except PermissionError:
            if attempt==14:raise
            time.sleep(.05*(attempt+1))


def json_save(path,value):atomic(path,json.dumps(value,ensure_ascii=False,indent=2))


def revision(sample):
    return hashlib.sha256(json.dumps(sample,sort_keys=True).encode()).hexdigest()


class Dataset:
    def __init__(self,root,token=None):
        self.root=Path(root).resolve()
        self.lock=threading.RLock()
        self.samples_path=self.root/'annotations/seed_samples.json'
        self.samples=json.loads(self.samples_path.read_text(encoding='utf-8'))
        with (self.root/'metadata/frames.csv').open() as stream:
            self.frames={f"frame_{int(r['frame_index']):06d}":r for r in csv.DictReader(stream)}
        with (self.root/'metadata/candidates_1hz.csv').open() as stream:
            self.candidates={f"frame_{int(r['frame_index']):06d}" for r in csv.DictReader(stream)}
        seed_path=self.root/'metadata/initial_seed_ids.json'
        if not seed_path.exists():json_save(seed_path,[s['id'] for s in self.samples])
        self.seed_ids=set(json.loads(seed_path.read_text()))
        self.token=token or secrets.token_urlsafe(32)

    def _load(self):
        self.samples=json.loads(self.samples_path.read_text(encoding='utf-8'))

    def get(self,identity):
        with self.lock:
            self._load()
            found=next((s for s in self.samples if s['id']==identity),None)
            if found is not None:return dict(found)
            if identity not in self.frames:raise KeyError('Unknown image')
            row=self.frames[identity]
            return {'id':identity,'image':row['image'],'source_frame':int(row['frame_index']),
                    'width':int(row['width']),'height':int(row['height']),
                    'header_stamp_ns':row['header_stamp_ns'],'bag_receive_ns':row['bag_receive_ns'],
                    'video_pts_ns':row['video_pts_ns'],'image_sha256':row['sha256'],
                    'scene_group':'unassigned','boxes':[],'normalized_boxes':[],
                    'note':'','negative':False,'unlabeled':True,'human_reviewed':False,
                    'review_status':'unlabeled','crop_xyxy':None,'exclude_from_training':False}

    def index(self):
        with self.lock:
            self._load()
            labeled={s['id']:s for s in self.samples}
            ids=list(self.frames)+[s['id'] for s in self.samples if s['id'] not in self.frames]
            result=[]
            for identity in ids:
                s=labeled.get(identity)
                row=self.frames.get(identity)
                stamp=s.get('video_pts_ns') if s else row['video_pts_ns']
                result.append({'id':identity,'time_s':round(int(stamp)/1e9,1),
                               'seed':identity in self.seed_ids,'candidate':identity in self.candidates,
                               'annotated':s is not None,'human_reviewed':bool(s and s.get('human_reviewed')),
                               'pending':bool(s and s.get('pending_review')),
                               'excluded':bool(s and s.get('exclude_from_training')),
                               'labels':list(dict.fromkeys(b[0] for b in s['boxes'])) if s else []})
            return {'items':result,'colors':COLORS,'token':self.token,'root':str(self.root)}

    def image_path(self,identity):
        s=self.get(identity)
        path=(self.root/s['image']).resolve()
        if not path.is_relative_to(self.root/'images') or path.is_symlink():raise ValueError('Unsafe image path')
        return path

    def save(self,payload):
        with self.lock:
            old=self.get(payload['id'])
            if payload.get('revision')!=revision(old):raise RuntimeError('Labels changed elsewhere. Reload before saving.')
            boxes=payload.get('boxes')
            if not isinstance(boxes,list) or len(boxes)>100:raise ValueError('Invalid box list')
            valid=[]
            for box in boxes:
                if not isinstance(box,list) or len(box)!=5 or box[0] not in COLORS:raise ValueError('Invalid class/box')
                if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) for v in box[1:]):raise ValueError('Invalid coordinates')
                x1,y1,x2,y2=[round(v) for v in box[1:]]
                if not (0<=x1<x2<=old['width'] and 0<=y1<y2<=old['height']):raise ValueError('Box outside image or empty')
                valid.append([box[0],x1,y1,x2,y2])
            sample=dict(old)
            sample.update(boxes=valid,unlabeled=False,negative=not bool(valid),
                          human_reviewed=payload.get('human_reviewed') is True,
                          exclude_from_training=payload.get('exclude_from_training') is True,
                          note=str(payload.get('note',''))[:4000],modified_unix_ns=str(time.time_ns()),
                          annotation_scope='user_editable_grounding_targets',review_status='user_edited')
            sample['pending_review']=not sample['human_reviewed'] and bool(old.get('pending_review'))
            if sample['pending_review']:sample['exclude_from_training']=True
            if sample['human_reviewed']:sample['review_status']='user_confirmed'
            sample['normalized_boxes']=[{'label':b[0],'bbox_2d':[round(b[1]/sample['width']*1000),round(b[2]/sample['height']*1000),round(b[3]/sample['width']*1000),round(b[4]/sample['height']*1000)]} for b in valid]
            current=[s for s in self.samples if s['id']!=sample['id']]+[sample]
            current.sort(key=lambda s:(s['source_frame'],s['id']))
            json_save(self.samples_path,current)
            self.samples=current
            self.export(changed_id=sample['id'])
            self.update_previews(sample)
            journal=self.root/'annotations/review_events.jsonl'
            with journal.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'time_unix_ns':str(time.time_ns()),'id':sample['id'],
                                         'before':old,'after':sample},ensure_ascii=False)+'\n')
            return sample

    def import_predictions(self,items):
        """Merge model suggestions, preserving every existing editable annotation."""
        if not isinstance(items,list) or len(items)>2000:raise ValueError('Invalid import batch')
        with self.lock:
            self._load();known={s['id'] for s in self.samples};added=[]
            for item in items:
                identity=item.get('id')
                if identity in known:continue
                if identity not in self.frames:raise ValueError('Unknown source frame')
                sample=self.get(identity)
                boxes=item.get('boxes')
                if not isinstance(boxes,list) or len(boxes)>4:raise ValueError('Invalid model boxes')
                valid=[]
                for box in boxes:
                    if not isinstance(box,list) or len(box)!=5 or box[0] not in COLORS:raise ValueError('Invalid model class')
                    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in box[1:]):raise ValueError('Invalid model coordinates')
                    label,x1,y1,x2,y2=box[0],*[round(v) for v in box[1:]]
                    if not (0<=x1<x2<=sample['width'] and 0<=y1<y2<=sample['height']):raise ValueError('Invalid model box bounds')
                    valid.append([label,x1,y1,x2,y2])
                sample.update(boxes=valid,unlabeled=False,negative=not valid,pending_review=True,
                              human_reviewed=False,exclude_from_training=True,review_status='auto_preannotated',
                              annotation_method=str(item.get('model','Qwen3-VL model suggestion')),
                              note='Automatic pre-annotation: inspect boxes and door states, then mark Reviewed by me. '+str(item.get('warning',''))[:700],
                              annotation_scope='up_to_4_model_suggested_targets',batch_name='run04_2000')
                sample['normalized_boxes']=[{'label':b[0],'bbox_2d':[round(b[1]/sample['width']*1000),round(b[2]/sample['height']*1000),round(b[3]/sample['width']*1000),round(b[4]/sample['height']*1000)]} for b in valid]
                added.append(sample);known.add(identity)
            self._load()
            # A concurrent external edit always wins over automatic suggestions.
            current={s['id']:s for s in self.samples}
            for sample in added:
                if sample['id'] not in current:current[sample['id']]=sample
            self.samples=sorted(current.values(),key=lambda s:(s['source_frame'],s['id']))
            json_save(self.samples_path,self.samples)
            self.export(changed_ids={s['id'] for s in added})
            return {'added':len(added),'annotated_total':len(self.samples),
                    'pending_review':sum(s.get('pending_review',False) for s in self.samples)}

    def update_previews(self,changed):
        def _load_font(size):
            for candidate in ('C:/Windows/Fonts/arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
                try:return ImageFont.truetype(candidate,size)
                except OSError:pass
            return ImageFont.load_default()
        font=_load_font(28)
        image=Image.open(self.image_path(changed['id'])).convert('RGB')
        draw=ImageDraw.Draw(image)
        for label,x1,y1,x2,y2 in changed['boxes']:
            draw.rectangle((x1,y1,x2,y2),outline=COLORS[label],width=5)
            draw.text((x1+4,min(y1+4,changed['height']-35)),label,fill=COLORS[label],font=font,stroke_width=1,stroke_fill='black')
        if not changed['boxes']:draw.text((5,5),'NO TARGET OBJECTS',fill='white',font=font,stroke_width=1,stroke_fill='black')
        image.thumbnail((1280,720));buffer=io.BytesIO();image.save(buffer,format='JPEG',quality=94)
        atomic(self.root/f"previews/{changed['id']}.jpg",buffer.getvalue())
        label_font=_load_font(17)
        preview_samples=[s for s in self.samples if s['id'] in self.seed_ids]
        for start in range(0,len(preview_samples),12):
            group=preview_samples[start:start+12]
            sheet=Image.new('RGB',(1920,((len(group)+3)//4)*300),'#152033');draw=ImageDraw.Draw(sheet)
            for i,sample in enumerate(group):
                path=self.root/f"previews/{sample['id']}.jpg"
                if not path.exists():continue
                thumb=Image.open(path).convert('RGB');thumb.thumbnail((480,270))
                x,y=i%4*480,i//4*300;sheet.paste(thumb,(x,y))
                title=sample['id']+(' [excluded]' if sample.get('exclude_from_training') else '')
                draw.text((x+4,y+273),title,fill='white',font=label_font)
            buffer=io.BytesIO();sheet.save(buffer,format='JPEG',quality=94)
            atomic(self.root/f'contact_sheets/annotated_seed_{start//12+1:02d}.jpg',buffer.getvalue())

    def export(self,changed_id=None,changed_ids=None):
        coco={'info':{'description':'Editable Go2 grounding seed; inspect human_reviewed per image',
                       'annotation_scope':'Selected grounding targets, not exhaustive detection evaluation'},
              'images':[],'annotations':[],'categories':[{'id':i+1,'name':name} for i,name in enumerate(COLORS)]}
        local=[];portable=[];counts=collections.Counter()
        for image_id,s in enumerate(self.samples,1):
            shapes=[]
            for label,x1,y1,x2,y2 in s['boxes']:
                shapes.append({'label':label,'points':[[x1,y1],[x2,y2]],'group_id':None,
                               'shape_type':'rectangle','flags':{'human_reviewed':s.get('human_reviewed',False)}})
            if changed_id is None and changed_ids is None or s['id']==changed_id or changed_ids and s['id'] in changed_ids:
                json_save(self.root/f"annotations/labelme/{s['id']}.json",{'version':'5.5.0',
                    'flags':{'human_reviewed':s.get('human_reviewed',False),'exclude_from_training':s.get('exclude_from_training',False)},
                    'shapes':shapes,'imagePath':'../../'+s['image'],'imageData':None,'imageHeight':s['height'],'imageWidth':s['width']})
            if s.get('exclude_from_training') or s.get('pending_review'):continue
            coco['images'].append({'id':image_id,'file_name':s['image'],'width':s['width'],'height':s['height'],
                                   'human_reviewed':s.get('human_reviewed',False),'source_frame':s['source_frame']})
            for label,x1,y1,x2,y2 in s['boxes']:
                counts[label]+=1
                coco['annotations'].append({'id':len(coco['annotations'])+1,'image_id':image_id,
                    'category_id':list(COLORS).index(label)+1,'bbox':[x1,y1,x2-x1,y2-y1],
                    'area':(x2-x1)*(y2-y1),'iscrowd':0,'segmentation':[]})
            chosen=sorted(s['boxes'],key=lambda b:(b[3]-b[1])*(b[4]-b[2]),reverse=True)[:4]
            normalized=[{'label':b[0],'bbox_2d':[round(b[1]/s['width']*1000),round(b[2]/s['height']*1000),round(b[3]/s['width']*1000),round(b[4]/s['height']*1000)]} for b in chosen]
            row={'messages':[{'role':'user','content':PROMPT},{'role':'assistant','content':json.dumps(normalized,separators=(',',':'))}],
                 'images':[str(self.root/s['image'])]}
            local.append(json.dumps(row,ensure_ascii=False))
            row=dict(row);row['images']=[s['image']];portable.append(json.dumps(row,ensure_ascii=False))
        json_save(self.root/'annotations/seed_grounding_coco.json',coco)
        atomic(self.root/'annotations/seed_sft_local.jsonl','\n'.join(local)+'\n')
        atomic(self.root/'annotations/seed_sft_portable.jsonl','\n'.join(portable)+'\n')
        report_path=self.root/'annotation_report.json'
        report=json.loads(report_path.read_text()) if report_path.exists() else {}
        all_counts=collections.Counter(b[0] for sample in self.samples for b in sample['boxes'])
        methods=collections.Counter(s.get('annotation_method','assistant_visual_manual_review') for s in self.samples)
        report.update(annotated_samples=len(self.samples),training_samples=len(local),
                      annotation_method='mixed_assistant_seed_and_model_preannotation' if len(methods)>1 else next(iter(methods),'none'),
                      annotation_methods=dict(methods),
                      human_reviewed=bool(self.samples) and all(s.get('human_reviewed') for s in self.samples),
                      positive_samples=sum(bool(s['boxes']) for s in self.samples),
                      negative_samples=sum(not s['boxes'] for s in self.samples),
                      boxes=sum(len(s['boxes']) for s in self.samples),class_counts=dict(all_counts),
                      training_boxes=len(coco['annotations']),training_class_counts=dict(counts),
                      human_reviewed_samples=sum(bool(s.get('human_reviewed')) for s in self.samples),
                      excluded_samples=sum(bool(s.get('exclude_from_training')) for s in self.samples),
                      pending_review_samples=sum(bool(s.get('pending_review')) for s in self.samples),
                      last_editor_export_unix_ns=str(time.time_ns()))
        json_save(report_path,report)


def server_for(dataset,port=18767):
    html=Path(__file__).with_name('annotation_editor.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def allowed_host(self):return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
        def send(self,status,data,content_type='application/json'):
            body=json.dumps(data,ensure_ascii=False).encode() if content_type=='application/json' else data
            self.send_response(status);self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if not self.allowed_host():self.send(403,{'error':'Loopback host required'});return
            try:
                route=urlparse(self.path);query=parse_qs(route.query)
                if route.path=='/':self.send(200,html,'text/html; charset=utf-8')
                elif route.path=='/api/index':self.send(200,dataset.index())
                elif route.path=='/api/sample':
                    sample=dataset.get(query['id'][0]);self.send(200,{'sample':sample,'revision':revision(sample)})
                elif route.path=='/image':
                    path=dataset.image_path(query['id'][0]);self.send(200,path.read_bytes(),'image/png' if path.suffix=='.png' else 'image/jpeg')
                else:self.send(404,{'error':'Not found'})
            except (KeyError,ValueError) as error:self.send(400,{'error':str(error)})
        def do_POST(self):
            if not self.allowed_host() or self.headers.get('X-Annotation-Token')!=dataset.token:
                self.send(403,{'error':'Invalid local editor token'});return
            if self.path not in ('/api/save','/api/import'):self.send(404,{'error':'Not found'});return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if length<=0 or length>(8000000 if self.path=='/api/import' else 100000):raise ValueError('Invalid request size')
                payload=json.loads(self.rfile.read(length))
                if self.path=='/api/import':self.send(200,dataset.import_predictions(payload.get('items')))
                else:
                    sample=dataset.save(payload)
                    self.send(200,{'sample':sample,'revision':revision(sample),'saved':True})
            except RuntimeError as error:self.send(409,{'error':str(error)})
            except (KeyError,ValueError,TypeError) as error:self.send(400,{'error':str(error)})
            except OSError as error:self.send(500,{'error':'Could not save files: '+str(error)})
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('C:/Users/Maggie77/Desktop/VLM_Finetune_Data/run04_20min'))
    parser.add_argument('--port',type=int,default=18767)
    args=parser.parse_args();server=server_for(Dataset(args.root,token=os.environ.get('VLM_ANNOTATION_SESSION_TOKEN')),args.port)
    print(f'ANNOTATION_EDITOR=http://127.0.0.1:{server.server_port}/',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
