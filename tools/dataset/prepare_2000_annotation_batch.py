"""Select a time-spread batch; preserve existing editable labels and user changes."""
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image

ROOT=Path('C:/Users/Maggie77/Desktop/VLM_Finetune_Data/run04_20min')
OUT=ROOT/'batch_2000'


def main():
    OUT.mkdir(exist_ok=True)
    existing=json.loads((ROOT/'annotations/seed_samples.json').read_text())
    with (ROOT/'metadata/frames.csv').open() as stream:rows=list(csv.DictReader(stream))
    cache=OUT/'image_quality.json'
    if cache.exists():features=json.loads(cache.read_text())
    else:
        features={}
        for i,row in enumerate(rows):
            with Image.open(ROOT/row['image']) as image:
                image.draft('L',(320,180));gray=image.convert('L');gray.thumbnail((320,180))
                a=np.asarray(gray,dtype=np.float32)
                lap=a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]-4*a[1:-1,1:-1]
                small=np.array(gray.resize((9,8)))
                dhash=''.join('1' if v else '0' for v in (small[:,1:]>small[:,:-1]).ravel())
                features[row['image']]={'sharpness':round(float(lap.var()),2),
                                        'brightness':round(float(a.mean()),2),'dhash':dhash}
            if i%1000==0:print('QUALITY',i+1,'/',len(rows),flush=True)
        cache.write_text(json.dumps(features),encoding='utf-8')
    keep_ids={s['id'] for s in existing}
    original_ids={s['id'] for s in existing if s['id'].startswith('frame_')}
    target_original=2000-sum(not s['id'].startswith('frame_') for s in existing)
    duration=int(rows[-1]['video_pts_ns'])/1e9
    bins=[[] for _ in range(target_original)]
    for row in rows:
        idx=min(target_original-1,int((int(row['video_pts_ns'])/1e9)/max(duration,1)*target_original))
        bins[idx].append(row)
    selected={int(s['source_frame']):next(r for r in rows if int(r['frame_index'])==s['source_frame']) for s in existing if s['id'].startswith('frame_')}
    last_hash=None
    for group in bins:
        if not group:continue
        if any(int(r['frame_index']) in selected for r in group):continue
        def score(row):
            f=features[row['image']]
            exposure=1 if 25<f['brightness']<235 else .15
            novelty=1 if last_hash is None else .5+sum(x!=y for x,y in zip(f['dhash'],last_hash))/64
            return f['sharpness']*exposure*novelty
        choice=max(group,key=score)
        selected[int(choice['frame_index'])]=choice
        last_hash=features[choice['image']]['dhash']
    if len(selected)<target_original:
        remaining=[r for r in rows if int(r['frame_index']) not in selected]
        # Fill empty time bins with frames maximally distant from current selections.
        while len(selected)<target_original:
            current_times=np.array([int(r['video_pts_ns'])/1e9 for r in selected.values()])
            def fill_score(row):
                distance=float(np.min(np.abs(current_times-int(row['video_pts_ns'])/1e9)))
                return distance*(1+min(features[row['image']]['sharpness'],1000)/1000)
            choice=max(remaining,key=fill_score)
            selected[int(choice['frame_index'])]=choice;remaining.remove(choice)
    if len(selected)>target_original:
        removable=[k for k in selected if f'frame_{k:06d}' not in original_ids]
        removable.sort(key=lambda k:features[selected[k]['image']]['sharpness'])
        for k in removable[:len(selected)-target_original]:del selected[k]
    items=[]
    for frame,row in sorted(selected.items()):
        identity=f'frame_{frame:06d}'
        items.append({'id':identity,'image':row['image'],'frame_index':frame,
                      'width':int(row['width']),'height':int(row['height']),
                      'header_stamp_ns':row['header_stamp_ns'],'bag_receive_ns':row['bag_receive_ns'],
                      'video_pts_ns':row['video_pts_ns'],'sha256':row['sha256'],
                      'quality':features[row['image']],'preserve_existing':identity in keep_ids})
    manifest={'source_session':'/home/unitree/VLM_Go2/datasets/20261128T144305_201568Z_run04_20min',
              'target_total_samples':2000,'original_frames_selected':len(items),
              'existing_crop_samples':len(existing)-len(original_ids),
              'new_model_requests':sum(not r['preserve_existing'] for r in items),
              'selection':'time-stratified, sharpness/exposure ranked; one room/session, not independent scenes',
              'labels':['door_open','door_closed','table','chair','person'],'items':items,
              'existing_ids':sorted(keep_ids),'created_unix_ns':str(time.time_ns())}
    assert len(items)+manifest['existing_crop_samples']==2000
    (OUT/'selection_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('items','existing_ids')},indent=2))


if __name__=='__main__':main()
