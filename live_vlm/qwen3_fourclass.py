"""Active four-class JSON contracts; predicted boxes remain unverified."""
import json
import re
from go2_vlm_recognition import build_native_request, native_grammar, parse_native, visual_position
from qwen3_path_geometry import floor_polygon, MIN_PATH_AREA

LABELS = ('door', 'table', 'chair', 'person')
SCENE_LABELS = (*LABELS, 'path')
# Stable wire IDs: 0=door, 1=table, 2=chair, 3=person.
CLASS_IDS = {label: index for index, label in enumerate(LABELS)}
DOOR_STATES = ('open','closed')
DOOR_COLORS = {'open':'#22c55e','closed':'#ef4444'}
GLASS_DOOR_LABELS = ('open glass door','closed glass door')
DOOR_LABEL_STATES = {'open door':'open','closed door':'closed',
                     'open glass door':'open','closed glass door':'closed'}
PROFILES = ('native_four', 'light_four', 'array_four', 'id_array_four', 'door_state_four', 'door_label_four', 'scene_path', 'scene_polygon')


def grammar(profile, max_objects=4, primary_entry=False):
    if primary_entry:
        if profile not in ('door_label_four','scene_path'):raise ValueError('Primary entry needs a state-label array profile')
        lines=[line for line in grammar(profile,max_objects).splitlines() if not line.startswith('root ::=')]
        # One complete foreground entrance, plus independent furniture/people/path.
        # This limits door instances, not all object classes to a single row.
        lines += ['root ::= "[" entries-'+str(max_objects)+'? "]"',
                  'entry-door ::= "[" entry-door-label "," n "," n "," n "," n "]"',
                  'entry-other ::= "[" entry-other-label "," n "," n "," n "," n "]"',
                  'entry-door-label ::= '+' | '.join(json.dumps(json.dumps(s)) for s in DOOR_LABEL_STATES),
                  'entry-other-label ::= '+' | '.join(json.dumps(json.dumps(s)) for s in ('chair','table','person',*(('path',) if profile=='scene_path' else ())))]
        for remaining in range(1,max_objects+1):
            suffix=' ("," entries-'+str(remaining-1)+')?' if remaining>1 else ''
            other_suffix=' ("," others-'+str(remaining-1)+')?' if remaining>1 else ''
            lines += ['entries-'+str(remaining)+' ::= entry-other'+suffix+' | entry-door'+other_suffix,
                      'others-'+str(remaining)+' ::= entry-other'+other_suffix]
        return '\n'.join(lines)+'\n'
    if profile not in PROFILES:
        raise ValueError('Unknown profile')
    if not 1 <= max_objects <= 8:
        raise ValueError('Invalid object limit')
    if profile=='scene_polygon':
        lines=grammar('door_label_four',max_objects).splitlines()
        limit=min(4,max_objects-1)
        body=('object-item ("," object-item){0,'+str(limit-1)+'} ("," path-item)? | path-item') if limit else 'path-item'
        lines=['root ::= "[" ('+body+')? "]"' if line.startswith('root ::=') else
               'item ::= object-item | path-item' if line.startswith('item ::=') else line for line in lines]
        lines += ['object-item ::= "[" label "," n "," n "," n "," n "]"',
                  'path-item ::= "[" '+json.dumps('"path"')+' ",[" point ("," point){3,7} "]]"',
                  'point ::= "[" n "," n "]"']
        return '\n'.join(lines)+'\n'
    lines = native_grammar(max_objects).splitlines()
    lines = [('label ::= ' + ' | '.join(json.dumps(json.dumps(s)) for s in LABELS))
             if line.startswith('label ::=') else line for line in lines]
    if profile == 'light_four':
        item = 'item ::= ' + json.dumps('{"label":') + ' label ' + json.dumps(',"bbox_2d":[') + ' n "," n "," n "," n "]}"'
        lines = [item if line.startswith('item ::=') else line for line in lines]
    elif profile in ('array_four','id_array_four','door_state_four','door_label_four','scene_path'):
        item = 'item ::= "[" label "," n "," n "," n "," n "]"'
        lines = [item if line.startswith('item ::=') else line for line in lines]
        if profile=='id_array_four':
            lines = ['label ::= "0" | "1" | "2" | "3"' if line.startswith('label ::=') else line for line in lines]
        elif profile in ('door_label_four','scene_path'):
            names=('chair','table','person',*DOOR_LABEL_STATES,*(('path',) if profile=='scene_path' else ()))
            lines=['label ::= '+' | '.join(json.dumps(json.dumps(s)) for s in names) if line.startswith('label ::=') else line for line in lines]
        elif profile=='door_state_four':
            lines=['item ::= door-item | other-item' if line.startswith('item ::=') else line for line in lines]
            coordinates=' n "," n "," n "," n'
            lines += ['door-item ::= "[" '+json.dumps(json.dumps('door'))+' ","'+coordinates+' "," door-state "]"',
                      'other-item ::= "[" other-label ","'+coordinates+' "]"',
                      'other-label ::= '+' | '.join(json.dumps(json.dumps(s)) for s in LABELS if s!='door'),
                      'door-state ::= '+' | '.join(json.dumps(json.dumps(s)) for s in DOOR_STATES)]
    return '\n'.join(lines) + '\n'


def request(jpeg_b64, profile, max_objects=4, max_tokens=160, primary_entry=False):
    if profile=='scene_polygon':
        payload=request(jpeg_b64,'door_label_four',max(1,min(4,max_objects-1)),max_tokens)
        payload['grammar']=grammar(profile,max_objects)
        text=payload['messages'][0]['content'][1]
        text['text']+=(
            f' First return up to {min(4,max_objects-1)} visible object boxes, then the optional path, at most {max_objects} rows total; do not replace people, furniture or doors with path. '
            'Then add at most one different row ["path",[[x,y],[x,y],...]] for the single largest visible connected floor area. '
            'Use 4-8 DISTINCT boundary vertices in clockwise perimeter order, without repeating the first vertex. '
            'Trace the actual irregular boundary and turns around large obstacles; concave contours are allowed. '
            'Do not use a bounding rectangle. Do not include walls, furniture or hidden floor. '
            'Keep large areas only (at least 4% of the image); ignore small islands, thin gaps and fine details. '
            'Omit path if no large clear floor region is visible. Do not infer a safe route, distance or movement.')
        return payload
    if profile=='scene_path':
        payload=request(jpeg_b64,'door_label_four',max_objects,max_tokens,primary_entry=primary_entry)
        payload['grammar']=grammar(profile,max_objects,primary_entry=primary_entry)
        text=payload['messages'][0]['content'][1]
        text['text']+=(
            ' Also locate at most one path: a clearly visible unobstructed floor or walkway region in front of the camera. '
            'Use label "path" with a tight rectangle over that visible floor region, excluding furniture and walls. '
            f'Keep at most {min(4,max_objects-1)} object instances and at most one path, {max_objects} rows total. '
            'Keep people, tables, chairs and doors correctly labelled; path is only a floor region. '
            'Omit path if no clear floor region is visible. Do not infer a safe route or hidden floor behind objects.')
        return payload
    payload = build_native_request(jpeg_b64, max_tokens, max_objects)
    if profile in ('light_four','array_four','id_array_four','door_state_four','door_label_four'):
        text = ('Locate the objects actually visible in the image. Allowed singular labels are chair, table, person, door. A door is a room entrance, not a cabinet or a wall. Omit absent classes. '
                +(f'Return at most {max_objects} objects as a minified JSON array with only label and bbox_2d. bbox_2d is [x1,y1,x2,y2], integers normalized to 0-1000. Return [] if none.'
                  if profile=='light_four' else
                  f'Return at most {max_objects} clearly visible real instances as a minified JSON array of arrays. Each object is [label,x1,y1,x2,y2], coordinates are integers normalized to 0-1000 and enclose the full visible object. '
                  'Valid format examples (structure only): [] or [["chair",100,200,500,800]]. Predict actual coordinates; do not copy the example values. '
                  'Do not invent objects to fill the list. Skip uncertain objects and do not repeat the same instance. '
                  'A cabinet, appliance or window is not a room-entry door. Pictures and posters are not real people. Return [] if no allowed real object is clearly visible.'))
        if profile=='door_label_four':
            text=text.replace('Allowed singular labels are chair, table, person, door.',
                              'Allowed labels are chair, table, person, open door, closed door, open glass door, closed glass door.')
            text+=(' Recognize people, chairs and tables as well as doors; keep the correct class for each object. '
                   'Use "open door" for a visible open room entrance or swung-away door, "closed door" for a door covering its entrance. '
                   'A room door needs a doorway/frame; cabinets, drawers, worktops and furniture panels are not room doors. Surface color alone is not door evidence. '
                   'An opaque door leaf is usually a single solid color without complex multicolored patterns; '
                   'this cue does not apply to people, chairs, tables, glass doors, or the room background visible through a genuinely open doorway. '
                   'Include transparent, tinted and frosted glass room-entry doors when a door frame, handle or hinges identify a door leaf. '
                   'Use "open glass door" or "closed glass door" for these doors. '
                   'For a closed glass door, the glass leaf covers the entrance even when the room beyond is visible through it. '
                   'For an open glass door, a swung-away leaf or a visible opening beside its edge exposes the entrance. '
                   'Transparency, reflections and background clutter through glass do not by themselves mean the door is open. '
                   'A window or fixed glass partition without door evidence is not a door. Enclose the entire visible door leaf or doorway, not only the handle.')
        if profile=='door_state_four':
            text=text.replace('Each object is [label,x1,y1,x2,y2],',
                              'Each chair, table or person is [label,x1,y1,x2,y2]. Each door is ["door",x1,y1,x2,y2,state],')
            text+=(' For each real room-entry door, state must be "open" or "closed". '
                   'Use "open" when the door frame contains a clearly open doorway or the door leaf is visibly swung away. '
                   'Use "closed" when the door leaf covers the doorway with no clearly open entrance. '
                   'Opaque door leaves are mostly a single solid color with a simple surface. '
                   'Do not treat complex multicolored patterns or clutter as door evidence; for glass doors these may be reflections or a view through the glass. '
                   'Normal door frames, handles and hinges are allowed. Apply this appearance rule to the door leaf, '
                   'not to glass doors or the room background visible through a genuinely open doorway. '
                   'Include glass entry doors with a visible frame, handle or hinges. A closed glass leaf still covers the doorway even when the room beyond is visible. '
                   'Glass transparency alone does not mean open; require a swung-away leaf or a visible gap at its edge. Windows and fixed glass partitions are not doors. '
                   'Locate the door first: an empty wall or floor area is not an open door. '
                   'Enclose the full visible door or doorway, not only its handle. '
                   'Append state only to door rows; keep other rows at five elements.')
        if profile=='id_array_four':
            text=(f'Detect at most {max_objects} clearly visible real objects: room-entry doors, tables, chairs, people. '
                  'Class IDs: 0=door, 1=table, 2=chair, 3=person. '
                  'A room-entry door MUST have class_id 0. A table MUST have class_id 1. '
                  'A chair MUST have class_id 2. A person MUST have class_id 3. '
                  'For each object, locate the full visible bounding box in the image, then encode its class using this mapping. '
                  'Return only a minified JSON array of rows [class_id,x1,y1,x2,y2]. '
                  'Each coordinate is an integer normalized to 0-1000: x grows left to right, y grows top to bottom. '
                  'The box must tightly enclose the actual object, with x1<x2 and y1<y2. '
                  'Only include objects you can actually see. Do not repeat an instance or invent objects to fill the list. '
                  'Cabinets, appliances and windows are not room-entry doors. Pictures and posters are not real people. '
                  'Return [] if none of these four classes is clearly visible.')
    elif profile == 'native_four':
        text = (f'Detect up to {max_objects} visible instances of room-entry doors, tables, chairs and people only. '
                'Exclude cabinet and appliance doors. Enclose the entire visible object, not just its handle. '
                'Multiple instances of one class are allowed. Return [] when none of these objects is visible. '
                'Output only a minified JSON array of objects with bbox_2d and label. Labels must be door, table, chair or person. bbox_2d is [x1,y1,x2,y2], integer coordinates normalized to 0-1000.')
    else:
        raise ValueError('Unknown profile')
    if primary_entry:
        if profile!='door_label_four':raise ValueError('Primary entry needs a state-label array profile')
        text=(
            'Locate real people, chairs and tables, plus at most ONE complete doorway assembly nearest to the camera. '
            'A double door is ONE doorway object including BOTH leaves inside the SAME outer frame. '
            'Give ONE bounding box of the ENTIRE doorway, spanning both left and right leaves, from the left outside frame edge to the right outside frame edge, and from visible top to bottom threshold. '
            'Do NOT box the central handle, frame strips, one leaf, separate panes, reflections, or the corridor seen through the glass. '
            'Allowed labels: person, chair, table, open glass door, closed glass door, open door, closed door. '
            'Use closed glass door when the glass leaves cover the entrance even though you can see through them; open glass door only for an actual entrance gap with a swung-away leaf. '
            'Cabinets, windows and fixed glass partitions are not doors. Keep people and furniture as their own classes. '
            f'Return at most {max_objects} rows as a minified JSON array [[label,x1,y1,x2,y2],...], integer coordinates normalized to 0-1000. '
            'Coordinates enclose the entire visible object. Omit absent objects. Return [] if none. No explanation or duplicate objects.')
    payload['messages'][0]['content'][0]['text'] = text
    if profile in ('light_four','array_four','id_array_four','door_state_four','door_label_four'):
        payload['messages'][0]['content'].reverse()
    payload.update(model='qwen3vl-4b', cache_prompt=False, seed=42,
                   grammar=grammar(profile, max_objects,primary_entry=primary_entry))
    return payload


def parse(raw, profile, width, height, sequence=1, finish_reason='stop', max_objects=4):
    if profile not in PROFILES:
        raise ValueError('Unknown profile')
    if not isinstance(raw, str) or len(raw) > 65536:
        raise ValueError('Invalid response text')
    if profile=='scene_polygon':
        text=raw.strip();fence=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',text,re.S|re.I)
        rows=json.loads(fence.group(1) if fence else text)
        if not isinstance(rows,list) or len(rows)>max_objects:raise ValueError('Invalid scene row count')
        canonical=[];polygons=[];path_count=0
        for row in rows:
            if isinstance(row,list) and row and row[0]=='path':
                path_count+=1
                if path_count>1 or len(row)!=2:raise ValueError('Expected one polygon path row')
                polygon=floor_polygon(row[1])
                if polygon['polygon_area_fraction']<MIN_PATH_AREA:continue
                canonical.append(['path',*polygon['bbox_1000']]);polygons.append(polygon)
            else:canonical.append(row);polygons.append(None)
        detections=parse(json.dumps(canonical),'scene_path',width,height,sequence,finish_reason,max_objects)
        for d,polygon in zip(detections,polygons):
            if polygon is None:continue
            d.update(polygon,geometry_kind='vlm_visible_floor_polygon',box_is_polygon_envelope=True)
            x,y=polygon['polygon_center_uv'];d['position']=visual_position([x,y,x,y])
            d['position']['source']='vlm_predicted_image_polygon'
        return detections
    states=[];materials=[]
    if profile in ('array_four','id_array_four','door_state_four','door_label_four','scene_path'):
        text=raw.strip();fence=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',text,re.S|re.I)
        if fence:text=fence.group(1)
        arrays=json.loads(text)
        if not isinstance(arrays,list) or len(arrays)>max_objects:raise ValueError('Invalid compact object count')
        objects=[]
        for entry in arrays:
            if not isinstance(entry,list) or len(entry) not in (5,6):raise ValueError('Invalid detection row length')
            if profile=='id_array_four':
                if type(entry[0]) is not int or not 0<=entry[0]<len(LABELS):raise ValueError('Unexpected class ID')
                label=LABELS[entry[0]]
            elif profile in ('door_label_four','scene_path'):
                allowed=('chair','table','person',*DOOR_LABEL_STATES,*(('path',) if profile=='scene_path' else ()))
                if not isinstance(entry[0],str) or entry[0] not in allowed:raise ValueError('Unexpected door-label class')
                label='door' if entry[0] in DOOR_LABEL_STATES else entry[0]
            else:
                if not isinstance(entry[0],str) or entry[0] not in LABELS:raise ValueError('Unexpected compact class')
                label=entry[0]
            if profile in ('door_label_four','scene_path'):
                if len(entry)!=5:raise ValueError('Expected five-element state-label array')
                states.append(DOOR_LABEL_STATES.get(entry[0]))
            elif profile=='door_state_four' and label=='door':
                if len(entry)!=6 or entry[5] not in DOOR_STATES:raise ValueError('Expected door state open or closed')
                states.append(entry[5])
            else:
                if len(entry)!=5:raise ValueError('State is allowed only on door rows in door_state_four')
                states.append(None)
            materials.append('glass' if entry[0] in GLASS_DOOR_LABELS else None)
            objects.append({'label':label,'bbox_2d':entry[1:5]})
        raw=json.dumps(objects,separators=(',',':'))
    detections = parse_native(raw, width, height, sequence, finish_reason, max_objects)[0]
    if any(d['label'] not in (SCENE_LABELS if profile=='scene_path' else LABELS) for d in detections):
        raise ValueError('Unexpected class')
    if profile=='scene_path' and sum(d['label']=='path' for d in detections)>1:
        raise ValueError('At most one visible path region is allowed')
    for index,detection in enumerate(detections):
        detection['source'] = 'qwen3vl_grounding'
        if profile in ('door_state_four','door_label_four','scene_path') and detection['label']=='door':
            detection['door_state']=states[index]
            detection['door_state_source']='vlm_single_frame'
            detection['color']=DOOR_COLORS[states[index]]
            if materials[index]=='glass':
                detection.update(door_material='glass',door_material_source='vlm_single_frame')
        if detection['label']=='path':
            detection.update(color='#06b6d4',geometry_kind='vlm_visible_floor_rectangle',
                             passability_verified=False,route_available=False)
    return detections
