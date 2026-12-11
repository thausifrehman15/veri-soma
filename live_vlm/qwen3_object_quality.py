"""Conservative image-space deduplication; no semantic confidence is invented."""
from go2_vlm_recognition import image_iou


def distinct_furniture(detections):
    """Hide near-identical same-class boxes, preserving the first prediction.

    Only chair/table pairs with IoU >= 0.90 qualify. Ordinary overlaps between
    neighbouring chairs, different classes and doors are left untouched.
    """
    kept=[];candidates=[];suppressed=[]
    for index,item in enumerate(detections):
        box=item.get('bbox_normalized')
        duplicate=None
        if item.get('label') in ('chair','table') and box:
            for prior_index,prior in candidates:
                if prior['label']==item['label'] and image_iou(box,prior['bbox_normalized'])>=.90:
                    duplicate=(prior_index,prior);break
        if duplicate:
            prior_index,prior=duplicate
            suppressed.append({'raw_index':index,'kept_raw_index':prior_index,'label':item['label'],
                               'iou':image_iou(box,prior['bbox_normalized']),
                               'reason':'near_identical_same_class_boxes'})
        else:
            kept.append(item)
            if item.get('label') in ('chair','table') and box:candidates.append((index,item))
    return kept,{'policy':'first_furniture_prediction_at_iou_0.90','scope':'image_space_display_only',
                 'suppressed_count':len(suppressed),'suppressed':suppressed,
                 'semantic_verification':False}
