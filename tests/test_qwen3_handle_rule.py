"""CPU paired-handle relation, fallback, image identity, and zero HTTP requests."""
import copy,hashlib,io,json,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'live_vlm'))
import cv2,numpy as np
from qwen3_fourclass import parse
from qwen3_handle_rule import ASSETS,apply_handle_result,joined_handle_correction,_measure,warm_handle_rule,scene_handle_evidence,apply_handle_evidence,finish_handle_future
from qwen3_entry_refinement import refinement_reason


class HandleRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template=cv2.imdecode(np.frombuffer((ASSETS/'round_pair_far.png').read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
        warm_handle_rule()

    def setUp(self):_measure.cache_clear()

    def image(self,joined=True,occluded=False,scale=1.):
        template=cv2.resize(self.template,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        image=np.full((1080,1920),200,np.uint8);h,w=template.shape;x=805;y=155
        if joined:image[y:y+h,x:x+w]=template
        else:
            mid=w//2;image[y:y+h,x-180:x-180+mid]=template[:,:mid]
            image[y:y+h,x+mid+180:x+w+180]=template[:,mid:]
        if occluded:image[y:y+h,x:x+w//2]=200
        return cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes()

    def result(self,state='open'):
        rows=[[state+' glass door',260,0,740,650],['person',800,100,950,900],['chair',750,500,900,900],['table',0,400,200,800]]
        return {'status':'ok','is_final':True,'raw_reply':json.dumps(rows),'inference_s':3.,
                'detections':parse(json.dumps(rows),'scene_path',1920,1080,max_objects=5)}

    def test_complete_joined_pair_corrects_false_open_without_network_or_mutation(self):
        raw=self.result();before=copy.deepcopy(raw)
        with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('No model calls allowed')):
            answer=apply_handle_result(self.image(),raw)
        door=answer['detections'][0]
        self.assertEqual(door['door_state'],'closed');self.assertEqual(door['color'],'#ef4444')
        self.assertEqual(door['door_state_before_handle_rule'],'open')
        self.assertEqual(door['door_state_source'],'cpu_joined_handle_pair_rule')
        self.assertFalse(door['door_state_verified']);self.assertFalse(door['position']['navigation_valid'])
        self.assertEqual(answer['detections'][1:],raw['detections'][1:])
        self.assertEqual(answer['raw_reply'],raw['raw_reply']);self.assertEqual(answer['inference_s'],3.)
        self.assertEqual(answer['handle_rule']['added_vlm_requests'],0);self.assertEqual(raw,before)
        self.assertEqual(answer['vlm_detections_before_handle_rule'],raw['detections'])
        self.assertIsNone(refinement_reason(answer['detections'],1920,1080))

    def test_separated_or_occluded_handles_never_force_a_closed_prediction(self):
        for jpeg in (self.image(joined=False),self.image(occluded=True)):
            with self.subTest():
                raw=self.result();answer=apply_handle_result(jpeg,raw)
                self.assertEqual(answer['detections'],raw['detections'])
                self.assertEqual(answer['handle_rule']['changed_count'],0)
        # A missing match does not invent an OPEN state either.
        raw=self.result('closed');self.assertEqual(apply_handle_result(self.image(False),raw)['detections'],raw['detections'])

    def test_cache_is_bounded_and_never_reused_across_different_images(self):
        closed=self.image();raw=self.result()
        first=apply_handle_result(closed,raw);second=apply_handle_result(closed,raw)
        self.assertFalse(first['handle_rule']['cache_hit']);self.assertTrue(second['handle_rule']['cache_hit'])
        opened=apply_handle_result(self.image(False),raw)
        self.assertEqual(opened['detections'][0]['door_state'],'open');self.assertFalse(opened['handle_rule']['cache_hit'])
        self.assertEqual(_measure.cache_info().maxsize,4)

    def test_no_door_no_final_disabled_and_failed_decode_preserve_predictions(self):
        raw=self.result();raw['detections']=raw['detections'][1:]
        with patch('qwen3_handle_rule._measure',side_effect=AssertionError('No image processing expected')):
            self.assertEqual(apply_handle_result(b'',raw)['handle_rule']['status'],'no_door_prediction')
        raw=self.result();raw['is_final']=False
        self.assertIs(apply_handle_result(b'',raw),raw)
        raw=self.result()
        with patch.dict('os.environ',{'VLM_HANDLE_RULE':'0'}):
            self.assertEqual(apply_handle_result(b'',raw)['detections'],raw['detections'])
        answer=apply_handle_result(b'invalid jpeg',raw)
        self.assertEqual(answer['detections'],raw['detections']);self.assertEqual(answer['handle_rule']['status'],'unavailable')

    def test_unfinished_or_failed_cpu_job_never_waits_or_blocks_output(self):
        class Late:
            def done(self):return False
            def result(self):raise AssertionError('Must never wait for a late CPU job')
        raw=self.result();answer=finish_handle_future(raw,Late())
        self.assertEqual(answer['detections'],raw['detections']);self.assertEqual(answer['inference_s'],raw['inference_s'])
        self.assertEqual(answer['handle_rule']['status'],'not_ready_no_wait');self.assertFalse(answer['handle_rule']['waited_for_cpu'])
        class Failed:
            def done(self):return True
            def result(self):raise RuntimeError('Optional checker failed')
        self.assertEqual(finish_handle_future(raw,Failed())['detections'],raw['detections'])

    def test_ready_evidence_is_bound_to_exact_input_and_never_uses_a_background_pair(self):
        jpeg=self.image();evidence=scene_handle_evidence(jpeg);raw=self.result()
        raw['input_sha256']=hashlib.sha256(jpeg).hexdigest()
        class Ready:
            def done(self):return True
            def result(self):return evidence
        self.assertEqual(finish_handle_future(raw,Ready())['detections'][0]['door_state'],'closed')
        mismatch=dict(raw,input_sha256='another frame')
        self.assertEqual(apply_handle_evidence(mismatch,evidence)['detections'],raw['detections'])
        self.assertEqual(apply_handle_evidence(mismatch,evidence)['handle_rule']['status'],'input_image_mismatch')
        # A handle pair belonging to a much smaller inner doorway must not
        # close the larger enclosing foreground entrance.
        small=copy.deepcopy(evidence);small['records'][0]['matched_region_normalized']=[.44,.2,.48,.26]
        self.assertEqual(apply_handle_evidence(raw,small)['detections'],raw['detections'])

    def test_rule_never_creates_a_missing_door_or_changes_box_geometry(self):
        raw=self.result();answer=apply_handle_result(self.image(),raw)
        self.assertEqual(answer['detections'][0]['bbox_1000'],raw['detections'][0]['bbox_1000'])
        self.assertEqual(answer['detections'][0]['position'],raw['detections'][0]['position'])
        raw['detections']=raw['detections'][1:]
        raw['input_sha256']=hashlib.sha256(self.image()).hexdigest()
        self.assertEqual(apply_handle_evidence(raw,scene_handle_evidence(self.image()))['detections'],raw['detections'])

    def test_intermediate_distance_step_matches_without_lowering_threshold(self):
        answer=apply_handle_result(self.image(scale=1.1),self.result())
        self.assertEqual(answer['detections'][0]['door_state'],'closed')
        records=answer['handle_rule']['records']
        self.assertTrue(any(r.get('pair_similarity',0)>=.86 and min(r.get('half_similarities',[0]))>=.78 for r in records))


if __name__=='__main__':unittest.main()
