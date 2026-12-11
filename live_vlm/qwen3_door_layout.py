"""User-specified image-space door layout prior; display only, no confidence."""
from copy import deepcopy
from go2_vlm_recognition import visual_position


def consolidate_door_fragments(detections,width,height):
    """Union tightly adjacent aligned strips, without changing model semantics.

    This is an image-space display heuristic, not evidence that glass exists or
    that an entrance is traversable. Full-size separate doors stay independent.
    """
    doors=sorted(((i,d) for i,d in enumerate(detections)
                  if d.get('label')=='door' and d.get('bbox_normalized')),key=lambda row:row[1]['bbox_normalized'][0])
    groups=[]
    def adjacent(left,right):
        a=left['bbox_normalized'];b=right['bbox_normalized']
        aw=a[2]-a[0];bw=b[2]-b[0];ah=a[3]-a[1];bh=b[3]-b[1]
        if min(aw,bw,ah,bh)<=0:return False
        gap=b[0]-a[2]
        # Significant overlap is handled by the existing NMS, never a bridge.
        return (0<=gap<=min(.025,.5*min(aw,bw)) and
                max(abs(a[1]-b[1]),abs(a[3]-b[3]))<=.1*min(ah,bh) and
                min(ah,bh)>=.8*max(ah,bh) and
                min(aw*width/(ah*height),bw*width/(bh*height))<=.33)
    for row in doors:
        if groups and adjacent(groups[-1][-1][1],row[1]):groups[-1].append(row)
        else:groups.append([row])
    replacements={};hidden=set();records=[]
    for group in groups:
        if len(group)<2:continue
        indices=sorted(i for i,_ in group);first=indices[0]
        box=[min(d['bbox_normalized'][0] for _,d in group),min(d['bbox_normalized'][1] for _,d in group),
             max(d['bbox_normalized'][2] for _,d in group),max(d['bbox_normalized'][3] for _,d in group)]
        item=deepcopy(detections[first])
        item.update(bbox_normalized=box,bbox_1000=[round(v*1000) for v in box],
                    bbox_xyxy=[box[0]*width,box[1]*height,box[2]*width,box[3]*height],
                    position=visual_position(box),geometry_kind='vlm_box_union_display_only',
                    box_verified=False,assembly_member_indices=indices,
                    assembly_geometry_source='union_of_adjacent_vlm_boxes')
        # Keep the first state/color. Never fabricate glass material from shape.
        conflict=len({d.get('door_state') for _,d in group})>1
        records.append({'member_raw_indices':indices,'output_raw_index':first,'bbox_normalized':box,
                        'state_conflict':conflict,'state_policy':'first_emitted_prediction',
                        'geometry_verified':False})
        replacements[first]=item;hidden.update(i for i in indices if i!=first)
    return [replacements.get(i,d) for i,d in enumerate(detections) if i not in hidden],{
        'policy':'union_tightly_adjacent_aligned_narrow_door_boxes','scope':'image_space_display_only',
        'group_count':len(records),'groups':records}


def non_overlapping_doors(detections):
    """Keep the first emitted door in a touching/overlapping region.

    Original instances, labels, states, coordinates and colors are not changed.
    Other classes can overlap each other or doors. No minimum gap is invented.
    """
    shown=[];doors=[];suppressed=[]
    for index,item in enumerate(detections):
        if item['label']!='door' or item.get('bbox_normalized') is None:
            shown.append(item);continue
        box=item['bbox_normalized'];conflict=None
        for prior_index,prior in doors:
            other=prior['bbox_normalized']
            if max(box[0],other[0])<=min(box[2],other[2]) and max(box[1],other[1])<=min(box[3],other[3]):
                conflict=(prior_index,prior);break
        if conflict is not None:
            prior_index,prior=conflict
            suppressed.append({'raw_index':index,'kept_raw_index':prior_index,
                               'reason':'touching_or_overlapping_door_boxes',
                               'state_conflict':item.get('door_state')!=prior.get('door_state')})
        else:
            shown.append(item);doors.append((index,item))
    return shown,{'policy':'first_emitted_non_touching_doors','scope':'door_display_only',
                  'kept_count':len(doors),'suppressed_count':len(suppressed),'suppressed':suppressed}
