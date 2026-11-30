"""Stationary skips and honest cached-frame display, not recognition accuracy."""
import io,sys,unittest
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'live_vlm'),str(ROOT/'camera_sdk')]
from go2_vlm_stability import StaticInferenceGate
from go2_qwen3_fast import display_update,static_snapshot


def jpeg(offset=0,patch=False,shift=0,size=(192,144)):
    image=Image.new('RGB',size,(80+offset,)*3);draw=ImageDraw.Draw(image)
    draw.rectangle((10+shift,20,70+shift,100),fill=(140+offset,)*3)
    if patch:draw.rectangle((140,100,180,135),fill='white')
    out=io.BytesIO();image.save(out,'JPEG',quality=92);return out.getvalue()


class StaticTests(unittest.TestCase):
    def test_unchanged_view_skips_without_a_periodic_inference_deadline(self):
        gate=StaticInferenceGate();current,state=gate.inspect(jpeg())
        self.assertFalse(state['skip']);gate.accepted(current)
        for _ in range(100):self.assertTrue(gate.inspect(jpeg(offset=2))[1]['skip'])

    def test_local_object_entry_and_view_motion_resume_inference(self):
        gate=StaticInferenceGate();gate.accepted(gate.inspect(jpeg())[0])
        self.assertFalse(gate.inspect(jpeg(patch=True))[1]['skip'])
        self.assertFalse(gate.inspect(jpeg(shift=30))[1]['skip'])
        self.assertFalse(gate.inspect(jpeg(size=(384,288)))[1]['skip'])

    def test_skips_do_not_move_the_reference_and_hide_slow_motion(self):
        gate=StaticInferenceGate();reference=gate.inspect(jpeg())[0];gate.accepted(reference)
        decisions=[gate.inspect(jpeg(shift=shift))[1]['skip'] for shift in range(1,31)]
        self.assertIn(False,decisions);self.assertIs(gate.reference,reference)
        gate.reset();self.assertFalse(gate.inspect(jpeg())[1]['skip'])

    def test_new_frame_start_retains_door_on_original_image(self):
        previous={'status':'ok','is_final':True,'detections':[{'label':'door'}],
                  'input_sequence':1,'input_sha256':'old','raw_reply':'old reply','input_received_monotonic_ns':100}
        start={'status':'processing','is_final':False,'detections':[],'input_sequence':2,'input_sha256':'new'}
        shown,image=display_update(start,b'new jpeg',(previous,b'old jpeg'))
        self.assertEqual(image,b'old jpeg');self.assertEqual(shown['input_sha256'],'old')
        self.assertTrue(shown['awaiting_new_result']);self.assertEqual(shown['pending_input_sequence'],2)
        self.assertEqual(shown['detections'],[{'label':'door'}]);self.assertNotIn('awaiting_new_result',previous)
        first=dict(start,status='streaming',detections=[{'label':'door'}])
        shown,image=display_update(first,b'new jpeg',(shown,image))
        self.assertEqual(image,b'new jpeg');self.assertEqual(shown['input_sha256'],'new')
        self.assertFalse(shown['awaiting_new_result'])

    def test_final_empty_and_error_remove_prior_door(self):
        old=({'status':'ok','detections':[{'label':'door'}]},b'old')
        for status in ('ok','invalid_response'):
            result={'status':status,'is_final':True,'detections':[]}
            shown,image=display_update(result,b'new',old)
            self.assertEqual(shown['detections'],[]);self.assertEqual(image,b'new')

    def test_held_scene_heartbeat_does_not_forge_new_model_observation(self):
        result={'status':'ok','is_final':True,'detections':[{'label':'door'}],
                'input_sequence':1,'input_received_monotonic_ns':100,'input_sha256':'old','inference_s':2.3}
        held=static_snapshot(result,{'sequence':99,'received_monotonic_ns':999},42)
        self.assertEqual(held['input_sequence'],1);self.assertEqual(held['input_received_monotonic_ns'],100)
        self.assertEqual(held['input_sha256'],'old');self.assertEqual(held['inference_s'],2.3)
        self.assertEqual(held['scene_checked_sequence'],99);self.assertEqual(held['scene_checked_monotonic_ns'],999)
        self.assertTrue(held['inference_paused']);self.assertNotIn('inference_paused',result)


if __name__=='__main__':unittest.main()
