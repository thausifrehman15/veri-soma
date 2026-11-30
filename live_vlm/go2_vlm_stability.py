"""Image-view display continuity only; never a world track or navigation input."""
from copy import deepcopy
import io,math,statistics
from PIL import Image,ImageStat
from go2_vlm_recognition import image_iou,class_color,visual_position

def fingerprint(jpeg):
    bilinear=getattr(getattr(Image,'Resampling',Image),'BILINEAR')
    with Image.open(io.BytesIO(jpeg)) as image:
        small=image.convert('RGB').resize((96,72),bilinear)
        return {'gray':small.convert('L').tobytes(),'rgb_mean':tuple(ImageStat.Stat(small).mean),'source_size':image.size}

def scene_difference(reference,current):
    if reference['source_size']!=current['source_size']:return {'changed':True,'view_changed':True,'reason':'image_size_changed'}
    differences=[b-a for a,b in zip(reference['gray'],current['gray'])]
    # Tolerate a small uniform exposure shift, while retaining local changes.
    exposure=max(-4,min(4,statistics.median(differences)))
    absolute=[abs(value-exposure) for value in differences]
    global_delta=sum(absolute)/len(absolute)
    tiles=[sum(absolute[y*96+x] for y in range(y0,y0+12) for x in range(x0,x0+12))/144
        for y0 in range(0,72,12) for x0 in range(0,96,12)]
    tile_delta=max(tiles);changed_tile_fraction=sum(v>9 for v in tiles)/len(tiles)
    color_delta=max(abs(a-b) for a,b in zip(reference['rgb_mean'],current['rgb_mean']))
    return {'changed':global_delta>3 or tile_delta>9 or color_delta>8,
        'view_changed':global_delta>10 or changed_tile_fraction>.5,
        'global_gray_delta':round(global_delta,3),'max_tile_delta':round(tile_delta,3),'color_mean_delta':round(color_delta,3)}

class SceneGate:
    def __init__(self,refresh_s=6):
        if not math.isfinite(refresh_s) or refresh_s<=0:raise ValueError('Invalid refresh interval')
        self.refresh=refresh_s;self.reference=None;self.dispatched_at=None;self.burst=0
    def inspect(self,jpeg,now,needs_confirmation=False):
        current=fingerprint(jpeg)
        change=scene_difference(self.reference,current) if self.reference else {'changed':True,'view_changed':True,'reason':'initial_view'}
        remaining=max(0,self.refresh-(now-self.dispatched_at)) if self.dispatched_at is not None else 0
        return current,dict(change,skip=self.reference is not None and not change['changed'] and remaining>0 and not (needs_confirmation and self.burst<3),
            recheck_in_s=round(remaining,2),confirmation_burst=self.burst)
    def dispatched(self,current,now):
        self.burst=1 if self.reference is None or scene_difference(self.reference,current)['changed'] else min(3,self.burst+1)
        self.reference=current;self.dispatched_at=now


class StaticInferenceGate:
    """Compare against the last successful input, without periodic inference."""
    def __init__(self):self.reference=None
    def inspect(self,jpeg):
        current=fingerprint(jpeg)
        change=scene_difference(self.reference,current) if self.reference else {'changed':True,'reason':'initial_view'}
        return current,dict(change,skip=self.reference is not None and not change['changed'])
    def accepted(self,current):self.reference=current
    def reset(self):self.reference=None

class DisplayStabilizer:
    def __init__(self,confirm_frames=2,label_confirm_frames=3,max_gap_s=10,show_tentative=False):
        if confirm_frames<2 or label_confirm_frames<2 or not math.isfinite(max_gap_s) or max_gap_s<=0:raise ValueError('Invalid stability settings')
        self.required=confirm_frames;self.label_required=label_confirm_frames;self.max_gap=max_gap_s;self.show_tentative=show_tentative
        self.tracks=[];self.next_id=1;self.sequence=None;self.stamp=None;self.pending=False
    def update(self,items,sequence,stamp,width,height,valid=True,view_changed=False):
        reset=None
        if self.sequence is not None and (sequence<=self.sequence or stamp<=self.stamp):
            self.tracks=[];self.pending=True
            return [],{'state':'out_of_order','pending':True,'reset':'out_of_order','navigation_valid':False}
        if not valid or view_changed or (self.stamp is not None and stamp-self.stamp>self.max_gap):
            reset='invalid_observation' if not valid else 'view_changed' if view_changed else 'time_gap'
            self.tracks=[]
        self.sequence=sequence;self.stamp=stamp
        if not valid:
            self.pending=True
            return [],{'state':'unavailable','pending':True,'reset':reset,'navigation_valid':False}
        self.tracks=[t for t in self.tracks if stamp-t['last_seen']<=self.max_gap]
        unique=[];duplicates=0
        for item in items:
            box=item['bbox_normalized']
            if box and any(other['bbox_normalized'] and other['label']==item['label'] and image_iou(box,other['bbox_normalized'])>.9 for other in unique):
                duplicates+=1;continue
            unique.append(item)
        # Associate one-to-one by geometry. Model list order is not an identity.
        pairs=[]
        for i,item in enumerate(unique):
            if item['bbox_normalized'] is None:continue
            for j,track in enumerate(self.tracks):
                overlap=image_iou(item['bbox_normalized'],track['raw_box'])
                if overlap>=.45:pairs.append((overlap,i,j))
        matched={};used_tracks=set()
        for overlap,i,j in sorted(pairs,reverse=True):
            if i not in matched and j not in used_tracks:matched[i]=j;used_tracks.add(j)
        displays=[];pending=0
        for i,item in enumerate(unique):
            if item['bbox_normalized'] is None:
                display=deepcopy(item);display.update(display_track_id=None,display_state='unlocalized_raw')
                displays.append(display);continue
            current=list(item['bbox_normalized'])
            if i in matched:track=self.tracks[matched[i]]
            else:
                track={'id':self.next_id,'raw_box':current,'box':current,'label':None,'candidate':None,'streak':0,
                    'pending_label':None,'pending_streak':0,'last_seen':stamp,'hits':0,'last_raw_label':item['label']}
                self.next_id+=1;self.tracks.append(track)
            track['last_seen']=stamp;track['hits']+=1;raw_label=item['label'];label_state='confirmed'
            if track['label'] is None:
                track['streak']=track['streak']+1 if track['candidate']==raw_label else 1;track['candidate']=raw_label
                if track['streak']>=self.required:track['label']=raw_label
                else:pending+=1
            elif raw_label==track['label']:
                track['pending_label']=None;track['pending_streak']=0
            else:
                track['pending_streak']=track['pending_streak']+1 if track['pending_label']==raw_label else 1
                track['pending_label']=raw_label
                if track['pending_streak']>=self.label_required:
                    track['label']=raw_label;track['pending_label']=None;track['pending_streak']=0
                else:label_state='label_change_pending';pending+=1
            prior=track['box'];overlap=image_iou(prior,current)
            smooth=not view_changed and track.get('last_raw_label')==raw_label and overlap>=.5 and max(abs(a-b) for a,b in zip(prior,current))<=.06
            if smooth:
                track['box']=[a if abs(a-b)<.004 else .7*a+.3*b for a,b in zip(prior,current)]
            else:track['box']=current
            track['raw_box']=current
            track['last_raw_label']=raw_label
            if track['label'] is None and not self.show_tentative:continue
            display=deepcopy(item);box=track['box'];label=track['label']
            if self.show_tentative:
                label=raw_label
                if track['label'] is None:label_state='tentative'
                elif track['label']!=raw_label:label_state='label_inconsistent'
            display.update(label=label,raw_label=raw_label,color=class_color(label),instance_key=f'{label}@{track["id"]}',
                display_track_id=f'view-{track["id"]}',display_state=label_state,display_box_smoothed=smooth,
                bbox_normalized=list(box),bbox_1000=[round(v*1000) for v in box],
                bbox_xyxy=[round(box[0]*width,2),round(box[1]*height,2),round(box[2]*width,2),round(box[3]*height,2)],
                position=visual_position(box),geometry_kind='temporal_display_estimate',box_verified=False,
                raw_bbox_normalized=list(item['bbox_normalized']),navigation_valid=False,consensus_label=track['label'])
            display['position']['source']='temporal_display_box'
            displays.append(display)
        # Missing objects are never painted from history on the current image.
        for track in self.tracks:
            if track['last_seen']!=stamp:track['streak']=0;track['pending_streak']=0
        displays.sort(key=lambda d:d.get('display_track_id') or d['instance_key'])
        self.pending=pending>0
        return displays,{'state':('tentative' if self.show_tentative else 'confirming') if self.pending else 'stable','pending':self.pending,
            'pending_candidates':pending,'duplicate_predictions_hidden':duplicates,'reset':reset,
            'new_object_confirm_frames':self.required,'label_switch_confirm_frames':self.label_required,
            'navigation_valid':False,'show_tentative':self.show_tentative,
            'note':'Current valid predictions stay visible in light mode. Temporal agreement is not accuracy.'}
