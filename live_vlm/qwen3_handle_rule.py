"""CPU-only closed-handle-pair cue for the calibrated double-door design.

A positive, complete paired-handle appearance match can correct a false OPEN
prediction. A missing match never implies OPEN. This is not a generic handle
detector or a navigation/clearance check. No inference requests are made here.
"""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

ASSETS=Path(__file__).resolve().parent/'assets/joined_handles'


@lru_cache(maxsize=1)
def _references():
    import cv2
    import numpy as np
    config=json.loads((ASSETS/'profile.json').read_text(encoding='utf-8'))
    if config.get('schema')!='joined_handle_pair/v1':raise ValueError('Invalid handle profile')
    templates=[]
    for profile in config['profiles']:
        path=(ASSETS/profile['template']).resolve()
        if not path.is_relative_to(ASSETS.resolve()):raise ValueError('Invalid handle asset path')
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=profile['template_sha256']:raise ValueError('Handle asset hash mismatch')
        template=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
        if template is None or min(template.shape)<16 or float(template.std())<8:raise ValueError('Invalid handle reference')
        templates.append((profile,template))
    return cv2,np,config,templates


def warm_handle_rule():
    """Load tiny reference assets during startup, outside model response timing."""
    try:
        cv2,_,_,templates=_references()
        patch=cv2.resize(templates[0][1],(32,32),interpolation=cv2.INTER_AREA)
        cv2.matchTemplate(patch,patch,cv2.TM_CCOEFF_NORMED)
        return True
    except Exception:return False


@lru_cache(maxsize=4)
def _measure(jpeg,boxes):
    cv2,np,config,templates=_references()
    gray=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if gray is None:raise ValueError('Invalid camera JPEG')
    height,width=gray.shape;records=[];measured={}
    for index,box in boxes:
        if box in measured:
            records.append(dict(measured[box],index=index));continue
        x1,y1,x2,y2=box;bw=x2-x1;bh=y2-y1
        if bw*width<40 or bh*height<45:
            records.append({'index':index,'matched':False,'reason':'door_too_small'});continue
        # Complete pair must fit inside the predicted entrance. Ignore floor and
        # outer wall regions; search the upper/interior part of the existing box.
        a=max(0,round((x1+.08*bw)*width));c=min(width,round((x2-.08*bw)*width))
        b=max(0,round(y1*height));d=min(height,round((y1+.72*bh)*height))
        search=gray[b:d,a:c];factor=min(1.,256/max(c-a,1))
        if min(search.shape)<16:
            records.append({'index':index,'matched':False,'reason':'no_handle_region'});continue
        if factor<1:search=cv2.resize(search,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        best=None
        for profile,original in templates:
            for scale in config['scales']:
                ratio=width/profile['reference_width']*scale*factor
                tw=max(1,round(original.shape[1]*ratio));th=max(1,round(original.shape[0]*ratio))
                if tw<20 or th<16 or tw>search.shape[1] or th>search.shape[0]:continue
                template=cv2.resize(original,(tw,th),interpolation=cv2.INTER_AREA)
                values=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
                _,score,_,(x,y)=cv2.minMaxLoc(values)
                if best is not None and score<=best['pair_similarity']:continue
                patch=search[y:y+th,x:x+tw];middle=tw//2
                halves=[float(cv2.matchTemplate(patch[:,:middle],template[:,:middle],cv2.TM_CCOEFF_NORMED)[0,0]),
                        float(cv2.matchTemplate(patch[:,middle:],template[:,middle:],cv2.TM_CCOEFF_NORMED)[0,0])]
                best={'index':index,'pair_similarity':float(score),'half_similarities':halves,
                      'profile':profile['name'],'reference_image_sha256':profile['reference_image_sha256'],
                      'matched_region_normalized':[(a+x/factor)/width,(b+y/factor)/height,
                                                    (a+(x+tw)/factor)/width,(b+(y+th)/factor)/height]}
                if score>=config['min_pair_score'] and min(halves)>=config['min_half_score']:break
            if best and best['pair_similarity']>=config['min_pair_score'] and min(best['half_similarities'])>=config['min_half_score']:break
        if best is None:records.append({'index':index,'matched':False,'reason':'no_compatible_reference_scale'});continue
        best['matched']=(best['pair_similarity']>=config['min_pair_score'] and min(best['half_similarities'])>=config['min_half_score'])
        best['reason']='joined_handle_pair' if best['matched'] else 'insufficient_paired_handle_evidence'
        records.append(best)
        measured[box]=best
    return records


def scene_handle_evidence(jpeg):
    """Precompute one small-image cue while the existing VLM request is running."""
    meta={'method':'cpu_joined_handle_pair_reference_match','scope':'calibrated_round_double_door_handles',
          'added_vlm_requests':0,'changed_count':0,'navigation_valid':False,'records':[],
          'input_sha256':hashlib.sha256(jpeg).hexdigest(),'waited_for_cpu':False}
    if os.environ.get('VLM_HANDLE_RULE','1')!='1':return dict(meta,status='disabled',processing_ms=0)
    started=time.perf_counter();hits=_measure.cache_info().hits
    try:
        records=_measure(jpeg,((0,(0.,0.,1.,1.)),))
        meta.update(status='checked',records=deepcopy(records),cache_hit=_measure.cache_info().hits>hits)
    except Exception as error:
        meta.update(status='unavailable',error=str(error),cache_hit=False)
    meta['processing_ms']=round((time.perf_counter()-started)*1000,3)
    return meta


def _belongs_to_entry(handle,door):
    """Reject a pair outside this frame or too small to belong to its foreground."""
    x1,y1,x2,y2=handle;a,b,c,d=door;w=c-a;h=d-b
    if w<=0 or h<=0:return False
    coverage=max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))/max((x2-x1)*(y2-y1),1e-12)
    return (coverage>=.98 and .20<=(x2-x1)/w<=.50 and .20<=(y2-y1)/h<=.55 and
            .2<=((x1+x2)/2-a)/w<=.8 and .05<=((y1+y2)/2-b)/h<=.65)


def apply_handle_evidence(result,evidence):
    """Associate ready same-image CPU evidence to final boxes, without waiting."""
    if result.get('status')!='ok' or result.get('is_final') is False:return result
    if evidence is None:
        return dict(result,handle_rule={'status':'not_ready_no_wait','added_vlm_requests':0,'changed_count':0,'waited_for_cpu':False})
    meta=deepcopy(evidence);shown=list(result.get('detections',[]));meta['door_checks']=[]
    if meta.get('input_sha256')!=result.get('input_sha256'):
        meta.update(status='input_image_mismatch',changed_count=0);return dict(result,handle_rule=meta)
    for i,item in enumerate(shown):
        if item.get('label')!='door' or not item.get('bbox_normalized') or item.get('door_state') not in ('open','closed'):continue
        matched=next((r for r in meta['records'] if r['matched'] and _belongs_to_entry(r['matched_region_normalized'],item['bbox_normalized'])),None)
        meta['door_checks'].append({'index':i,'joined_pair_in_this_entry':matched is not None})
        if matched is None or item['door_state']=='closed':continue
        changed=deepcopy(item)
        changed.update(door_state='closed',color='#ef4444',door_state_before_handle_rule=item['door_state'],
                       door_state_source='cpu_joined_handle_pair_rule',door_state_verified=False)
        shown[i]=changed;meta['changed_count']+=1
    answer=dict(result,handle_rule=meta,detections=shown)
    if meta['changed_count']:
        answer['vlm_detections_before_handle_rule']=deepcopy(result['detections'])
        if result.get('door_refinement',{}).get('background_doors'):
            answer['door_refinement']=deepcopy(result['door_refinement'])
            for record in answer['door_refinement']['background_doors']:
                record['relation_before_handle_rule']=record['relation']
                record['relation']='image_containment_with_closed_foreground_entry_unverified'
    return answer


def finish_handle_future(result,future):
    # Never wait for a late CPU job or let one failed optional cue stop VLM output.
    if future is None or not future.done():return apply_handle_evidence(result,None)
    try:evidence=future.result()
    except Exception:return apply_handle_evidence(result,None)
    return apply_handle_evidence(result,evidence)


def apply_handle_result(jpeg,result):
    """Synchronous convenience for saved-image tests; live inference uses futures."""
    if result.get('status')!='ok' or result.get('is_final') is False:return result
    if not any(d.get('label')=='door' for d in result.get('detections',[])):
        return dict(result,handle_rule={'status':'no_door_prediction','changed_count':0,'added_vlm_requests':0})
    # Tests without transport headers still bind their evidence to exact bytes.
    source=dict(result);source.setdefault('input_sha256',hashlib.sha256(jpeg).hexdigest())
    return apply_handle_evidence(source,scene_handle_evidence(jpeg))


def joined_handle_correction(jpeg,detections,final=True):
    result=apply_handle_result(jpeg,{'status':'ok','is_final':final,'detections':detections})
    return result['detections'],result.get('handle_rule',{'status':'waiting_for_final_result','changed_count':0})
