"""Qwen2-VL recognition, model-predicted boxes and non-executable door proposals."""
import colorsys
from copy import deepcopy
import hashlib
import json
import math
import re

SOURCE='qwen2vl_grounding'
ALIASES={'dining table':'table','desk':'table','office chair':'chair',
    'closed door':'door','open door':'door','doorway':'door'}
REQUIRES=['camera_calibration','registered_depth_or_lidar','capture_time_synchronization',
    'slam_pose_and_map','open_door_and_clearance','space_beyond_threshold','navigation_controller']

def native_grammar(max_objects=2):
    """Keep the model's familiar object keys while avoiding whitespace tokens."""
    if not 1<=max_objects<=8: raise ValueError('Invalid object limit')
    # Explicit alternatives preserve the instance limit, including repeated classes.
    arrays=['item'+(' "," item'*(count-1)) for count in range(1,max_objects+1)]
    return ('root ::= "[" ('+' | '.join(arrays)+')? "]"\n'
        'item ::= "{\\\"bbox_2d\\\":[" n "," n "," n "," n "],\\\"label\\\":" label "}"\n'
        'label ::= "\\\"" [a-z] [a-z0-9 -]{0,39} "\\\""\n'
        'n ::= "1000" | [1-9] [0-9]{0,2} | "0"\n')

def build_native_request(jpeg_b64,max_tokens=160,max_objects=2,task='',constrain=True):
    prompt=(f'Detect up to {max_objects} clearly visible objects in this image. '
        'Output only a minified JSON array with each object having keys "bbox_2d" and "label". '
        'bbox_2d is [x1,y1,x2,y2] normalized to 0-1000. Enclose the full visible object. '
        'Return [] when no object is present.')
    if task: prompt+=' Focus: '+task
    payload={'model':'qwen2vl-2b','messages':[{'role':'user','content':[
        {'type':'text','text':prompt},{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+jpeg_b64}}]}],
        'temperature':0,'max_tokens':max_tokens}
    if constrain: payload['grammar']=native_grammar(max_objects)
    return payload

def parse_native(raw,width,height,sequence,finish_reason='stop',max_objects=2,labels_only=False):
    """Validate declared 0..1000 coordinates; never rescale guessed units."""
    if not isinstance(raw,str) or len(raw)>65536: raise ValueError('Invalid response text')
    text=raw.strip();fence=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',text,re.S|re.I)
    if fence: text=fence.group(1)
    def unique(pairs):
        item={}
        for key,value in pairs:
            if key in item: raise ValueError('Duplicate JSON field')
            item[key]=value
        return item
    data=json.loads(text,object_pairs_hook=unique)
    if not isinstance(data,list) or len(data)>max_objects: raise ValueError('Expected native object array')
    objects=[]
    for item in data:
        if not isinstance(item,dict) or set(item)!={'label','bbox_2d'}: raise ValueError('Invalid native object fields')
        objects.append({'label':item['label'],'bbox_1000':item['bbox_2d']})
    items,steps=parse_recognition(json.dumps({'coordinate_system':'normalized_0_1000','objects':objects}),
        width,height,sequence,finish_reason,max_objects,labels_only)
    return items,['native_bbox_2d_wire_format',*steps]

def image_quality(jpeg):
    """Reject featureless input as unobservable, not as an empty detected scene."""
    import io
    from PIL import Image,ImageStat
    with Image.open(io.BytesIO(jpeg)) as image:
        image=image.convert('RGB');image.thumbnail((64,64))
        stats=ImageStat.Stat(image);ranges=[hi-lo for lo,hi in image.getextrema()]
        usable=max(stats.stddev)>=2 or max(ranges)>=8
        return {'usable':usable,'reason':None if usable else 'insufficient_visual_detail',
            'thumbnail_stddev_rgb':[round(v,3) for v in stats.stddev],'thumbnail_range_rgb':ranges,
            'meaning':'Input quality check only; not object detection or confidence'}

def compact_schema(max_objects=2,labels_only=False):
    label={'type':'string','pattern':'^[a-z][a-z0-9 -]{0,39}$'}
    if labels_only: key='labels';item=label
    else:
        key='detections';number={'type':'integer','minimum':0,'maximum':1000}
        item={'anyOf':[
            {'type':'array','minItems':5,'maxItems':5,'prefixItems':[label,number,number,number,number]},
            {'type':'array','minItems':2,'maxItems':2,'prefixItems':[label,{'type':'null'}]}]}
    return {'type':'object','additionalProperties':False,'required':[key],
        'properties':{key:{'type':'array','maxItems':max_objects,'items':item}}}

def parse_compact(raw,width,height,sequence,finish_reason='stop',max_objects=2,labels_only=False):
    if finish_reason!='stop': raise ValueError('Model response incomplete; reduce --max-objects or increase --max-tokens')
    def no_duplicates(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError('Duplicate JSON field')
            result[key]=value
        return result
    data=json.loads(raw,object_pairs_hook=no_duplicates)
    key='labels' if labels_only else 'detections'
    if not isinstance(data,dict) or set(data)!={key} or not isinstance(data[key],list) or len(data[key])>max_objects:
        raise ValueError('Invalid compact VLM response')
    objects=[]
    for entry in data[key]:
        if labels_only: objects.append({'label':entry,'bbox_1000':None})
        elif isinstance(entry,list) and len(entry)==5:
            objects.append({'label':entry[0],'bbox_1000':entry[1:]})
        elif isinstance(entry,list) and len(entry)==2 and entry[1] is None:
            objects.append({'label':entry[0],'bbox_1000':None})
        else: raise ValueError('Expected [name,x1,y1,x2,y2] or [name,null]')
    canonical=json.dumps({'coordinate_system':'normalized_0_1000','objects':objects})
    items,steps=parse_recognition(canonical,width,height,sequence,finish_reason,max_objects,labels_only)
    return items,['compact_wire_format',*steps]

def response_schema(max_objects=4,labels_only=False):
    box={'type':'array','minItems':4,'maxItems':4,
         'items':{'type':'integer','minimum':0,'maximum':1000}}
    return {'type':'object','additionalProperties':False,
        'required':['coordinate_system','objects'],'properties':{
        'coordinate_system':{'const':'normalized_0_1000'},
        'objects':{'type':'array','maxItems':max_objects,'items':{
            'type':'object','additionalProperties':False,'required':['label','bbox_1000'],
            'properties':{'label':{'type':'string','pattern':'^[a-z][a-z0-9 -]{0,39}$'},
                'bbox_1000':{'type':'null'} if labels_only else {'anyOf':[box,{'type':'null'}]}}}}}}

def instruction(max_objects=4,labels_only=False,task=''):
    text=('Find clearly visible objects, doors, and floor or road regions in this current image with grounding. '
        f'Return at most {max_objects} separate visible instances. Use short lowercase English labels. '
        'Include a door only if clearly visible. Do not infer hidden objects. '
        'Return only a JSON object with keys coordinate_system and objects. '
        'coordinate_system must be "normalized_0_1000". objects is an array. '
        'Each object has exactly two keys: label (an English string) and bbox_1000 (four integers or null). '
        'Predict each box from the actual image. '
        'Coordinates are x1,y1,x2,y2 normalized to 0..1000 over the entire image. '
        'If a box cannot be located, use null. If nothing is clearly identified, use an empty objects list. '
        'Do not report confidence, distance, physical coordinates, motion, or passability.')
    if labels_only: text+=' For this request, every bbox_1000 MUST be null; recognize names only.'
    if task: text+=' Recognition focus: '+task
    return text

def build_request(jpeg_b64,max_tokens=256,max_objects=4,labels_only=False,task='',constrain=True,compact=False):
    prompt=instruction(max_objects,labels_only,task)
    if compact:
        prompt=(f'Detect up to {max_objects} clearly visible main objects in this image. '
            'Prioritize doors, chairs, tables and distinct objects over background walls or floor. '
            'Use lowercase English names. Do not invent hidden objects. ')
        if labels_only: prompt+='Return JSON with key labels, an array of names. '
        else: prompt+=('Return JSON with key detections, an array of [name,x1,y1,x2,y2]. '
            'Coordinates are integers normalized 0..1000 over the entire image, top-left to bottom-right. '
            'Predict boxes from the image; use [name,null] when unlocated. ')
        prompt+='No explanation, confidence, distance or actions. Empty list if nothing is identified.'
        if task: prompt+=' Focus: '+task
    result={'model':'qwen2vl-2b','messages':[{'role':'user','content':[
        {'type':'text','text':prompt},
        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+jpeg_b64}}]}],
        'max_tokens':max_tokens,'temperature':0}
    if constrain: result['response_format']={'type':'json_object','schema':
        compact_schema(max_objects,labels_only) if compact else response_schema(max_objects,labels_only)}
    return result

def class_color(label):
    fixed={'chair':'#22c55e','table':'#3b82f6','door':'#f59e0b'}
    if label in fixed: return fixed[label]
    hue=int.from_bytes(hashlib.sha256(label.encode()).digest()[:4],'big')/2**32
    return '#'+''.join(f'{round(c*255):02x}' for c in colorsys.hsv_to_rgb(hue,.65,.95))

def visual_position(box):
    if box is None: direction=None;center=None;horizontal=vertical=None
    else:
        center=[(box[0]+box[2])/2,(box[1]+box[3])/2]
        direction='Visual front-left' if center[0]<1/3 else 'Visual front-right' if center[0]>2/3 else 'Visual front'
        horizontal='left' if center[0]<1/3 else 'right' if center[0]>2/3 else 'center'
        vertical='upper' if center[1]<1/3 else 'lower' if center[1]>2/3 else 'middle'
    return {'reference_frame':'camera_image','visual_direction':direction,'center_uv':center,
        'image_horizontal':horizontal,'image_vertical':vertical,'depth_order':None,
        'source':'vlm_predicted_image_box' if box is not None else 'unlocalized_label',
        'robot_alignment':'front_facing_camera_assumed_uncalibrated',
        'distance_m':None,'bearing_rad':None,'xyz_base_m':None,'xyz_map_m':None,
        'robot_frame_valid':False,'navigation_valid':False}

def parse_recognition(raw,width,height,sequence,finish_reason='stop',max_objects=4,labels_only=False):
    if finish_reason=='length': raise ValueError('Model response reached token limit; increase --max-tokens or reduce --max-objects')
    if finish_reason!='stop': raise ValueError('Unexpected model finish reason')
    if not isinstance(raw,str) or len(raw)>65536: raise ValueError('Invalid response text')
    if width<=0 or height<=0: raise ValueError('Invalid image dimensions')
    text=raw.strip();steps=[]
    fence=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',text,re.S|re.I)
    if fence: text=fence.group(1);steps.append('markdown_removed')
    def unique_keys(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError('Duplicate JSON field')
            result[key]=value
        return result
    data=json.loads(text,object_pairs_hook=unique_keys)
    if not isinstance(data,dict) or set(data)!={'coordinate_system','objects'}:
        raise ValueError('Expected coordinate_system and objects; no fallback geometry is generated')
    if data['coordinate_system']!='normalized_0_1000': raise ValueError('Unsupported coordinate system')
    if not isinstance(data['objects'],list) or len(data['objects'])>max_objects: raise ValueError('Invalid object count')
    items=[];counts={}
    for item in data['objects']:
        if not isinstance(item,dict) or set(item)!={'label','bbox_1000'}: raise ValueError('Invalid object fields')
        label=item['label']
        if not isinstance(label,str) or not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9 -]{0,39}',label):
            raise ValueError('Object labels must be short English names')
        label=' '.join(label.lower().split());label=ALIASES.get(label,label)
        box=item['bbox_1000']
        normalized=pixels=None;localization_status='unlocalized'
        if box is not None:
            if labels_only: raise ValueError('Labels-only response unexpectedly included coordinates')
            if not isinstance(box,list) or len(box)!=4 or any(type(v) is not int or not 0<=v<=1000 for v in box):
                raise ValueError('Box must contain four integers in 0..1000')
            if box[0]>=box[2] or box[1]>=box[3]: raise ValueError('Box corners are not ordered')
            normalized=[v/1000 for v in box]
            pixels=[round(box[0]*width/1000,2),round(box[1]*height/1000,2),
                    round(box[2]*width/1000,2),round(box[3]*height/1000,2)]
            localization_status='model_prediction_unverified'
            if pixels[2]-pixels[0]<2 or pixels[3]-pixels[1]<2:
                steps.append('tiny_box_unlocalized');normalized=pixels=None;box=None
                localization_status='tiny_model_box_rejected'
        counts[label]=counts.get(label,0)+1
        key=label+'#'+str(counts[label])
        items.append({'label':label,'instance_key':key,'observation_id':str(sequence)+':'+key,
            'persistent_landmark_id':None,'source':SOURCE,'confidence':None,
            'bbox_1000':deepcopy(box),'bbox_normalized':normalized,'bbox_xyxy':pixels,
            'geometry_kind':'vlm_predicted_box' if box else 'unlocalized_label',
            'box_verified':False,'color':class_color(label),'position':visual_position(normalized)})
        items[-1]['localization_status']=localization_status
    return items,steps

def image_iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda box:max(0,box[2]-box[0])*max(0,box[3]-box[1])
    return intersection/max(area(a)+area(b)-intersection,1e-12)

class DoorObserver:
    """Image continuity only. No model confidence or traversability is fabricated."""
    def __init__(self,confirm_frames=3,max_gap_s=8):
        if confirm_frames<2 or not math.isfinite(max_gap_s) or max_gap_s<=0: raise ValueError('Invalid door confirmation settings')
        self.required=confirm_frames;self.max_gap=int(max_gap_s*1e9)
        self.box=None;self.streak=0;self.sequence=None;self.stamp=None
    def update(self,items,sequence,stamp_ns,valid=True):
        answer={'schema':'vlm_door_exit/v1','state':'searching_for_door','consecutive_observations':0,
            'required_observations':self.required,'target_observation_id':None,'action_proposal':None,
            'door_open':None,'opening_width_m':None,'is_exit':None,'goal_pose_map':None,
            'navigation_valid':False,'motion_enabled':False,'command_issued':False,'exit_confirmed':False,
            'requirements':REQUIRES.copy()}
        fresh=self.sequence is None or (sequence>self.sequence and stamp_ns>self.stamp)
        if not valid or not fresh:
            self.box=None;self.streak=0
            if fresh: self.sequence=sequence;self.stamp=stamp_ns
            answer['state']='observation_unavailable';return answer
        doors=[d for d in items if d['source']==SOURCE and d['label']=='door']
        candidates=[d for d in doors if d['bbox_normalized'] is not None]
        match=None
        if self.box is not None and stamp_ns-self.stamp<=self.max_gap and candidates:
            nearest=max(candidates,key=lambda d:image_iou(self.box,d['bbox_normalized']))
            if image_iou(self.box,nearest['bbox_normalized'])>=.3: match=nearest
        self.sequence=sequence;self.stamp=stamp_ns
        if not candidates:
            self.box=None;self.streak=0
            if doors: answer['state']='door_unlocalized'
            return answer
        target=match or candidates[0]
        self.streak=min(self.required,self.streak+1) if match else 1
        self.box=list(target['bbox_normalized'])
        confirmed=self.streak>=self.required
        answer.update(state='awaiting_navigation' if confirmed else 'door_candidate',
            consecutive_observations=self.streak,target_observation_id=target['observation_id'])
        if confirmed: answer['action_proposal']={'action':'exit_through_door','executable':False,
            'target_observation_id':target['observation_id'],'goal_pose_map':None}
        return answer

def annotate(jpeg,items):
    """Pillow draws model predictions only; it does not detect objects."""
    import io
    from PIL import Image,ImageDraw,ImageFont
    with Image.open(io.BytesIO(jpeg)) as source: image=source.convert('RGB')
    draw=ImageDraw.Draw(image)
    size=max(15,round(image.width/80))
    try: font=ImageFont.truetype('DejaVuSans.ttf',size)
    except OSError:
        try: font=ImageFont.load_default(size=size)
        except TypeError: font=ImageFont.load_default()
    for item in items:
        if item['bbox_xyxy'] is None: continue
        x1,y1,x2,y2=item['bbox_xyxy'];color=item['color']
        draw.rectangle((x1,y1,x2,y2),outline=color,width=max(2,round(image.width/640)))
        text=item['label']+' | '+item['position']['visual_direction']+' | range unknown'
        try: bounds=draw.textbbox((0,0),text,font=font)
        except (ValueError,AttributeError): bounds=font.getbbox(text)
        tw,th=bounds[2],bounds[3]
        x=min(x1,max(0,image.width-tw-8));y=max(0,y1-th-8)
        draw.rectangle((x,y,min(image.width,x+tw+8),y+th+8),fill=color)
        draw.text((x+4,y+2),text,font=font,fill='#101820')
    output=io.BytesIO();image.save(output,format='JPEG',quality=90)
    return output.getvalue()
