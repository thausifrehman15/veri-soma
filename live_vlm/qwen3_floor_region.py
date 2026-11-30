"""CPU appearance refinement inside a VLM floor ROI; no learned detector."""
from functools import lru_cache
import time
from go2_vlm_recognition import visual_position


@lru_cache(maxsize=1)
def _region(jpeg,roi,obstacles):
    import cv2
    import numpy as np
    started=time.perf_counter()
    cv2.setNumThreads(2)
    source=cv2.imdecode(np.frombuffer(jpeg,dtype=np.uint8),cv2.IMREAD_COLOR)
    if source is None:raise ValueError('Invalid camera JPEG')
    h,w=source.shape[:2];scale=min(1,320/w)
    image=cv2.resize(source,(max(1,round(w*scale)),max(1,round(h*scale))))
    h,w=image.shape[:2]
    def pixels(box):
        x1,y1,x2,y2=box
        return max(0,min(w-1,round(x1*w))),max(0,min(h-1,round(y1*h))),max(0,min(w,round(x2*w))),max(0,min(h,round(y2*h)))
    x1,y1,x2,y2=pixels(roi)
    mask=np.full((h,w),cv2.GC_BGD,np.uint8)
    mask[y1:y2,x1:x2]=cv2.GC_PR_FGD
    # Known object envelopes are conservatively excluded, not called ground.
    for box in obstacles:
        a,b,c,d=pixels(box);mask[b:d,a:c]=cv2.GC_BGD
    mask[[0,-1],:]=cv2.GC_BGD;mask[:,[0,-1]]=cv2.GC_BGD
    seed_top=max(y1,y2-max(3,round((y2-y1)*.15)))
    seeds=mask[seed_top:y2,x1:x2]
    if np.count_nonzero(seeds)<20:return None,{'status':'no_floor_seed'}
    seeds[seeds==cv2.GC_PR_FGD]=cv2.GC_FGD
    cv2.grabCut(image,mask,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),2,cv2.GC_INIT_WITH_MASK)
    binary=np.isin(mask,(cv2.GC_FGD,cv2.GC_PR_FGD)).astype(np.uint8)
    binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
    if count<=1:return None,{'status':'no_large_region'}
    largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));area=int(stats[largest,cv2.CC_STAT_AREA])/(w*h)
    if area<.04:return None,{'status':'small_region_omitted','area_fraction':area}
    main=(labels==largest).astype(np.uint8)
    contours,hierarchy=cv2.findContours(main,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    outer=max((i for i in range(len(contours)) if hierarchy[0,i,3]==-1),key=lambda i:cv2.contourArea(contours[i]))
    def polygon(contour):
        epsilon=.004*cv2.arcLength(contour,True)
        points=cv2.approxPolyDP(contour,epsilon,True)
        while len(points)>64:
            epsilon*=1.5;points=cv2.approxPolyDP(contour,epsilon,True)
        return [[round(float(p[0,0])/w*1000),round(float(p[0,1])/h*1000)] for p in points]
    points=polygon(contours[outer])
    if len(points)<3:return None,{'status':'degenerate_region'}
    holes=[polygon(c) for i,c in enumerate(contours) if hierarchy[0,i,3]==outer and cv2.contourArea(c)/(w*h)>=.002]
    holes=[p for p in holes if len(p)>=3]
    m=cv2.moments(main,True);center=[m['m10']/m['m00']/w,m['m01']/m['m00']/h]
    xs,ys=zip(*points)
    geometry={'polygon_1000':points,'polygon_normalized':[[x/1000,y/1000] for x,y in points],
              'polygon_holes_normalized':[[[x/1000,y/1000] for x,y in ring] for ring in holes],
              'polygon_area_fraction':area,'polygon_center_uv':center,
              'bbox_1000':[min(xs),min(ys),max(xs),max(ys)]}
    return geometry,{'status':'ok','method':'vlm_roi_cpu_grabcut','processing_ms':round((time.perf_counter()-started)*1000,2),
                     'working_size':[w,h],'components_before_filter':count-1,'min_area_fraction':.04}


def refine_floor(jpeg,detections):
    shown=[];meta={'status':'no_path_prediction'}
    obstacles=tuple(tuple(d['bbox_normalized']) for d in detections if d['label']!='path' and d.get('bbox_normalized'))
    for d in detections:
        if d['label']!='path':shown.append(d);continue
        if not d.get('bbox_normalized'):continue
        try:geometry,meta=_region(jpeg,tuple(d['bbox_normalized']),obstacles)
        except Exception as error:
            meta={'status':'refinement_unavailable','error':str(error)};continue
        if geometry is None:continue  # Never substitute a filled ROI rectangle.
        item=dict(d,**geometry,geometry_kind='image_refined_floor_region',
                  region_source='vlm_roi_cpu_grabcut',box_is_polygon_envelope=True,
                  floor_refinement=meta,passability_verified=False,route_available=False)
        b=geometry['bbox_1000'];item['bbox_normalized']=[v/1000 for v in b]
        # Pixel coordinates use original camera dimensions, not the small working image.
        width=d['bbox_xyxy'][2]/d['bbox_normalized'][2] if d['bbox_normalized'][2] else 0
        height=d['bbox_xyxy'][3]/d['bbox_normalized'][3] if d['bbox_normalized'][3] else 0
        item['bbox_xyxy']=[b[0]*width/1000,b[1]*height/1000,b[2]*width/1000,b[3]*height/1000]
        x,y=geometry['polygon_center_uv'];item['position']=visual_position([x,y,x,y])
        item['position']['source']='image_refined_floor_polygon'
        shown.append(item)
    return shown,dict(meta)
