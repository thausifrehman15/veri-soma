"""Same-image doorway-frame refinement; never changes furniture/person labels."""
from copy import deepcopy
import json

from go2_vlm_recognition import visual_position
from qwen3_fourclass import request
from qwen3_door_layout import consolidate_door_fragments


FRAME_PROMPT=(
    'Locate the complete ROOM ENTRANCE FRAME nearest to the camera. '
    'Box the ENTIRE doorway opening between its left and right outer jambs, from the visible top down to its floor threshold. '
    'Include the whole opening even if its door leaf is open, off to the side or outside the image. '
    'Choose the larger foreground entrance surrounding the view into the next room, NOT a smaller door visible farther inside it. '
    'Both leaves of a double door in one frame count as one entrance. Do not box one leaf, handle or narrow vertical strip. '
    'This task is only doorway FRAME localization, not open/closed classification. '
    'Return one JSON row [["door",x1,y1,x2,y2]] with integer coordinates normalized to 0-1000, or [] if no room entrance frame is visible.')


def frame_request(jpeg_b64):
    payload=request(jpeg_b64,'array_four',1,64)
    payload['grammar']='\n'.join('label ::= '+json.dumps(json.dumps('door')) if line.startswith('label ::=') else line
                                 for line in payload['grammar'].splitlines())+'\n'
    payload['messages'][0]['content'][1]['text']=FRAME_PROMPT
    return payload


def refinement_reason(detections,width,height):
    doors=[d for d in detections if d.get('label')=='door' and d.get('bbox_normalized')]
    if any(d.get('door_state')=='open' for d in doors):return 'open_entry_or_conflicting_state'
    _,meta=consolidate_door_fragments(detections,width,height)
    if meta['group_count']:return 'adjacent_frame_fragments'
    return None


def _area(b):return (b[2]-b[0])*(b[3]-b[1])


def _covered(box,frame):
    intersection=max(0,min(box[2],frame[2])-max(box[0],frame[0]))*max(0,min(box[3],frame[3])-max(box[1],frame[1]))
    return intersection/_area(box) if _area(box)>0 else 0


def _interior(box,frame):
    height=frame[3]-frame[1]
    return (_covered(box,frame)>=.95 and box[3]-box[1]<.8*height and
            box[1]-frame[1]>.1*height and frame[3]-box[3]>.05*height)


def apply_frame_refinement(result,refined,width,height):
    answer=dict(result)
    evidence={'status':'not_applied','source':'same_image_vlm_frame_localization',
              'input_sha256':refined.get('input_sha256'),'raw_reply':refined.get('raw_reply'),
              'extra_inference_s':refined.get('inference_s',0),'background_doors':[],
              'timings':refined.get('timings'),'error':refined.get('error') or refined.get('parse_error'),
              'metric_depth_available':False,'navigation_valid':False}
    answer['door_refinement']=evidence
    answer['general_inference_s']=result.get('inference_s',0)
    answer['inference_s']=result.get('inference_s',0)+refined.get('inference_s',0)
    answer['backend_breakdown_scope']='general_request_only'
    def reject(reason):
        evidence['reason']=reason
        return answer
    if result.get('input_sha256')!=refined.get('input_sha256'):return reject('input_image_mismatch')
    if result.get('status')!='ok' or refined.get('status')!='ok':return reject('invalid_model_result')
    frames=refined.get('detections',[])
    if len(frames)!=1 or frames[0].get('label')!='door' or not frames[0].get('bbox_normalized'):
        return reject('no_single_valid_frame')
    frame=list(frames[0]['bbox_normalized']);original=result['detections']
    members={i for i,d in enumerate(original) if d.get('label')=='door' and d.get('bbox_normalized') and _covered(d['bbox_normalized'],frame)>=.6}
    _,groups=consolidate_door_fragments(original,width,height)
    for group in groups['groups']:
        if members.intersection(group['member_raw_indices']):members.update(group['member_raw_indices'])
    if not members:return reject('frame_does_not_match_existing_doors')
    largest=max(_area(original[i]['bbox_normalized']) for i in members)
    if _area(frame)>6*largest or _area(frame)<.5*largest:return reject('implausible_frame_expansion')
    boundary=[i for i in members if not _interior(original[i]['bbox_normalized'],frame)]
    # A closed leaf aligned with the outer frame (including transparent glass)
    # remains closed. Seeing another room through it is not open-door evidence.
    if boundary:chosen=max(boundary,key=lambda i:_area(original[i]['bbox_normalized']))
    else:
        opened=[i for i in members if original[i].get('door_state')=='open']
        if not opened:return reject('only_background_doors_no_open_entry_evidence')
        chosen=max(opened,key=lambda i:_area(original[i]['bbox_normalized']))
    current=deepcopy(original[chosen])
    if current.get('door_state') not in ('open','closed'):return reject('no_existing_state_evidence')
    # Retain fragments outside the frame estimate without extrapolating beyond
    # either model prediction; never union a far interior door into the outline.
    for group in groups['groups']:
        if chosen in group['member_raw_indices']:
            b=group['bbox_normalized'];frame=[min(frame[0],b[0]),min(frame[1],b[1]),max(frame[2],b[2]),max(frame[3],b[3])]
    current.update(bbox_normalized=frame,bbox_1000=[round(v*1000) for v in frame],
                   bbox_xyxy=[frame[0]*width,frame[1]*height,frame[2]*width,frame[3]*height],
                   position=visual_position(frame),box_verified=False,geometry_kind='same_image_vlm_entry_frame',
                   door_role='foreground_entry',door_state_source='vlm_state_with_image_frame_association')
    for i in members:
        if original[i].get('door_state')=='closed' and current['door_state']=='open' and _interior(original[i]['bbox_normalized'],frame):
            evidence['background_doors'].append({'raw_index':i,'detection':deepcopy(original[i]),
                                                 'relation':'inside_foreground_opening','metric_depth_verified':False})
    first=min(members)
    answer['general_detections']=deepcopy(original)
    answer['detections']=[current if i==first else d for i,d in enumerate(original) if i==first or i not in members]
    answer['general_inference_s']=result.get('inference_s',0)
    answer['inference_s']=result.get('inference_s',0)+refined.get('inference_s',0)
    answer['door_scope']='foreground_entry_with_background_relation'
    evidence.update(status='applied',reason='full_frame_associated_to_existing_door_states',
                    member_raw_indices=sorted(members),state_raw_index=chosen,frame_bbox_1000=current['bbox_1000'])
    return answer
