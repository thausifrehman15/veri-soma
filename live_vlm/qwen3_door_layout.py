"""User-specified image-space door layout prior; display only, no confidence."""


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
