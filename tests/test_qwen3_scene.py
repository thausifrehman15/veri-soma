"""Scene contract: visible floor candidates and image-only positions."""
import base64
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'live_vlm'),str(ROOT/'camera_sdk')]
from qwen3_fourclass import parse,request
from qwen3_stream import WholeItems
from go2_qwen3_fast import publish


class SceneTests(unittest.TestCase):
    def test_path_preserves_other_classes_states_and_unverified_geometry(self):
        raw='[["person",0,0,200,900],["chair",700,0,1000,900],["open door",200,0,400,900],["table",500,0,650,700],["path",200,700,500,1000]]'
        rows=parse(raw,'scene_path',1000,1000,max_objects=5)
        self.assertEqual([d['label'] for d in rows],['person','chair','door','table','path'])
        self.assertEqual(rows[2]['door_state'],'open')
        self.assertEqual(rows[-1]['color'],'#06b6d4')
        self.assertFalse(rows[-1]['passability_verified']);self.assertFalse(rows[-1]['route_available'])
        self.assertFalse(rows[-1]['position']['navigation_valid'])
        self.assertEqual(rows[0]['position']['image_horizontal'],'left')
        self.assertEqual(rows[1]['position']['image_horizontal'],'right')
        self.assertEqual(rows[-1]['position']['image_vertical'],'lower')
        self.assertIsNone(rows[-1]['position']['depth_order'])

    def test_old_profiles_do_not_silently_accept_path(self):
        with self.assertRaises(ValueError):parse('[["path",0,500,1000,1000]]','door_label_four',1000,1000)

    def test_duplicate_paths_invalid_coordinates_and_truncation_rejected(self):
        for raw in ('[["path",0,500,1000,1000],["path",0,400,800,900]]',
                    '[["path",1000,500,0,1000]]','[["path",0,500,1001,1000]]',
                    '[["path",0,500,true,1000]]'):
            with self.subTest(raw=raw),self.assertRaises(ValueError):parse(raw,'scene_path',1000,1000,max_objects=5)
        with self.assertRaises(ValueError):parse('[]','scene_path',1000,1000,finish_reason='length')

    def test_floor_request_retains_image_and_does_not_call_a_route_safe(self):
        payload=request('jpeg','scene_path',5)
        content=payload['messages'][0]['content']
        self.assertEqual([c['type'] for c in content],['image_url','text'])
        self.assertIn('at most one path',content[1]['text'])
        self.assertIn('Do not infer a safe route',content[1]['text'])
        self.assertIn('\\"path\\"',payload['grammar'])
        self.assertEqual(payload['max_tokens'],160)

    def test_path_stream_waits_for_whole_row_and_publish_keeps_original(self):
        items=WholeItems('scene_path',1000,1000,5)
        self.assertEqual(items.feed('[["path",100,700,900,'),[])
        rows=items.feed('1000]')[0]
        result={'detections':rows,'raw_reply':'[["path",100,700,900,1000]]','status':'ok'}
        before=copy.deepcopy(result)
        data=io.BytesIO();Image.new('RGB',(1000,1000),'gray').save(data,format='JPEG')
        with tempfile.TemporaryDirectory() as tmp:
            publish(Path(tmp),result,data.getvalue())
            snapshot=json.loads((Path(tmp)/'analysis.json').read_text())
        self.assertEqual(snapshot['result']['detections'],rows)
        self.assertEqual(base64.b64decode(snapshot['jpeg']),data.getvalue())
        self.assertEqual(result,before)


if __name__=='__main__':unittest.main()
