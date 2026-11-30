"""Display continuity and scene gates, not a recognition-accuracy benchmark."""
from copy import deepcopy
import io,json,sys,unittest
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'live_vlm'))
from go2_vlm_recognition import parse_native
from go2_vlm_stability import DisplayStabilizer,SceneGate,fingerprint,scene_difference

def item(label='chair',box=(100,100,400,800),seq=1):
    return parse_native(json.dumps([{'bbox_2d':list(box),'label':label}]),1000,1000,seq)[0][0]

class ContinuityTests(unittest.TestCase):
    def test_light_mode_shows_candidates_immediately_even_when_view_changes(self):
        stable=DisplayStabilizer(show_tentative=True)
        for seq,stamp,box in ((1,1,(100,100,400,800)),(2,3,(500,200,950,900))):
            raw=[item(box=box,seq=seq)];before=deepcopy(raw)
            shown,state=stable.update(raw,seq,stamp,1000,1000,view_changed=True)
            self.assertEqual(len(shown),1);self.assertEqual(shown[0]['bbox_1000'],list(box))
            self.assertEqual(shown[0]['display_state'],'tentative');self.assertEqual(raw,before)

    def test_light_mode_uses_current_label_instead_of_locking_in_old_class(self):
        stable=DisplayStabilizer(show_tentative=True)
        stable.update([item()],1,1,1000,1000);stable.update([item()],2,3,1000,1000)
        shown,_=stable.update([item('table')],3,5,1000,1000)
        self.assertEqual(shown[0]['label'],'table');self.assertEqual(shown[0]['consensus_label'],'chair')
        self.assertEqual(shown[0]['display_state'],'label_inconsistent')
        self.assertFalse(shown[0]['display_box_smoothed'])

    def test_light_mode_never_reuses_missing_or_invalid_boxes(self):
        for valid in (True,False):
            stable=DisplayStabilizer(show_tentative=True);stable.update([item()],1,1,1000,1000)
            self.assertEqual(stable.update([],2,3,1000,1000,valid=valid)[0],[])

    def test_new_object_requires_two_observations_without_mutating_raw(self):
        stable=DisplayStabilizer();raw=[item()];before=deepcopy(raw)
        shown,state=stable.update(raw,1,1,1000,1000)
        self.assertEqual(shown,[]);self.assertTrue(state['pending'])
        shown,state=stable.update(raw,2,3,1000,1000)
        self.assertEqual(shown[0]['label'],'chair');self.assertFalse(state['pending'])
        self.assertEqual(raw,before);self.assertIsNone(shown[0]['persistent_landmark_id'])
        self.assertFalse(shown[0]['navigation_valid']);self.assertFalse(shown[0]['box_verified'])

    def test_model_order_does_not_change_same_class_track_identity(self):
        stable=DisplayStabilizer();a=item(box=(0,100,300,800));b=item(box=(700,100,1000,800))
        stable.update([a,b],1,1,1000,1000)
        left,_=stable.update([a,b],2,3,1000,1000)
        reversed_items,_=stable.update([b,a],3,5,1000,1000)
        self.assertEqual([(d['display_track_id'],d['bbox_xyxy']) for d in left],[(d['display_track_id'],d['bbox_xyxy']) for d in reversed_items])
        self.assertEqual(left[0]['color'],left[1]['color'])

    def test_one_bad_label_cannot_flip_confirmed_label_but_repeated_evidence_can(self):
        stable=DisplayStabilizer();chair=item();table=item('table')
        stable.update([chair],1,1,1000,1000);stable.update([chair],2,3,1000,1000)
        shown,_=stable.update([table],3,5,1000,1000)
        self.assertEqual(shown[0]['label'],'chair');self.assertEqual(shown[0]['raw_label'],'table')
        self.assertEqual(shown[0]['display_state'],'label_change_pending')
        shown,_=stable.update([table],4,7,1000,1000);self.assertEqual(shown[0]['label'],'chair')
        shown,_=stable.update([table],5,9,1000,1000);self.assertEqual(shown[0]['label'],'table')

    def test_small_box_jitter_is_smoothed_but_large_displacement_is_not_hidden(self):
        stable=DisplayStabilizer();raw=item();stable.update([raw],1,1,1000,1000);stable.update([raw],2,3,1000,1000)
        shown,_=stable.update([item(box=(120,110,420,810))],3,5,1000,1000)
        self.assertGreater(shown[0]['bbox_1000'][0],100);self.assertLess(shown[0]['bbox_1000'][0],120)
        shown,state=stable.update([item(box=(650,100,950,800))],4,7,1000,1000)
        self.assertEqual(shown,[]);self.assertTrue(state['pending'])

    def test_missing_object_is_never_drawn_from_history(self):
        stable=DisplayStabilizer();stable.update([item()],1,1,1000,1000);stable.update([item()],2,3,1000,1000)
        shown,_=stable.update([],3,5,1000,1000);self.assertEqual(shown,[])

    def test_view_change_invalid_time_gap_or_replay_clears_confirmed_display(self):
        for mode in ('view','invalid','gap','replay'):
            stable=DisplayStabilizer();stable.update([item()],1,1,1000,1000);stable.update([item()],2,3,1000,1000)
            shown,state=stable.update([item()],2 if mode=='replay' else 3,20 if mode=='gap' else 5,1000,1000,
                valid=mode!='invalid',view_changed=mode=='view')
            self.assertEqual(shown,[],mode);self.assertIsNotNone(state['reset'],mode)

    def test_duplicate_predictions_are_hidden_only_in_display(self):
        stable=DisplayStabilizer();raw=[item(),item()]
        stable.update(raw,1,1,1000,1000);shown,state=stable.update(raw,2,3,1000,1000)
        self.assertEqual(len(shown),1);self.assertEqual(len(raw),2);self.assertEqual(state['duplicate_predictions_hidden'],1)

class GateTests(unittest.TestCase):
    def jpeg(self,offset=0,patch=False):
        image=Image.new('RGB',(192,144),(80+offset,80+offset,80+offset))
        draw=ImageDraw.Draw(image);draw.rectangle((10,20,70,100),fill=(140+offset,140+offset,140+offset))
        if patch:draw.rectangle((140,100,180,135),fill='white')
        encoded=io.BytesIO();image.save(encoded,'JPEG',quality=92);return encoded.getvalue()

    def test_quiet_view_waits_but_periodic_recheck_and_pending_confirmation_bypass(self):
        gate=SceneGate(6);jpeg=self.jpeg();fp,state=gate.inspect(jpeg,1);self.assertFalse(state['skip'])
        gate.dispatched(fp,1)
        self.assertTrue(gate.inspect(self.jpeg(2),2)[1]['skip'])
        self.assertFalse(gate.inspect(jpeg,7.1)[1]['skip'])
        self.assertFalse(gate.inspect(jpeg,2,True)[1]['skip'])
        self.assertEqual(gate.dispatched_at,1) # Waiting must not renew observation age.

    def test_local_object_entry_and_resolution_change_invalidate_view(self):
        a=fingerprint(self.jpeg());b=fingerprint(self.jpeg(patch=True))
        self.assertTrue(scene_difference(a,b)['changed'])
        self.assertFalse(scene_difference(a,b)['view_changed'])
        b=deepcopy(a);b['source_size']=(300,200)
        self.assertTrue(scene_difference(a,b)['changed'])

    def test_unconfirmed_predictions_cannot_cause_unlimited_retries(self):
        gate=SceneGate(6);jpeg=self.jpeg()
        for now in (1,3,5):
            fp,state=gate.inspect(jpeg,now,True);self.assertFalse(state['skip']);gate.dispatched(fp,now)
        self.assertTrue(gate.inspect(jpeg,6,True)[1]['skip'])
        self.assertFalse(gate.inspect(jpeg,11.1,True)[1]['skip'])

if __name__=='__main__':unittest.main()
