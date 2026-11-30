"""Image-space door-display constraint, not model recognition accuracy."""
import base64,copy,hashlib,io,json,sys,tempfile,unittest
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'live_vlm'),str(ROOT/'camera_sdk')]
from qwen3_door_layout import non_overlapping_doors
from qwen3_fourclass import parse
from go2_qwen3_fast import publish


def door(box,state='open'):
    return {'label':'door','door_state':state,'color':'#22c55e' if state=='open' else '#ef4444','bbox_normalized':list(box)}


class DoorLayoutTests(unittest.TestCase):
    def test_two_separated_doors_are_kept_with_unchanged_geometry(self):
        raw=[door((0,0,.4,1)),door((.401,0,1,1),'closed')];before=copy.deepcopy(raw)
        shown,meta=non_overlapping_doors(raw)
        self.assertEqual(shown,raw);self.assertEqual(raw,before)
        self.assertEqual(meta['suppressed_count'],0)

    def test_overlap_keeps_first_without_merging_or_ranking_confidence(self):
        raw=[door((.2,.1,.5,.8)),door((.1,0,.6,.9))]
        shown,meta=non_overlapping_doors(raw)
        self.assertEqual(shown,[raw[0]])
        self.assertEqual(meta['suppressed'][0]['raw_index'],1)
        self.assertEqual(meta['suppressed'][0]['kept_raw_index'],0)
        self.assertNotIn('confidence',shown[0])

    def test_edge_and_corner_touching_are_suppressed(self):
        for second in ((.4,0,.8,.5),(.4,.5,.8,1)):
            with self.subTest(second=second):
                shown,meta=non_overlapping_doors([door((0,0,.4,.5)),door(second)])
                self.assertEqual(len(shown),1);self.assertEqual(meta['suppressed_count'],1)

    def test_conflicting_states_do_not_flip_the_first_state_or_color(self):
        for state in ('open','closed'):
            raw=[door((0,0,.5,1),state),door((0,0,.5,1),'closed' if state=='open' else 'open')]
            shown,meta=non_overlapping_doors(raw)
            self.assertEqual(shown,[raw[0]]);self.assertTrue(meta['suppressed'][0]['state_conflict'])

    def test_furniture_and_people_are_not_suppressed_or_relabelled(self):
        raw=[door((0,0,1,1)),*[{'label':label,'bbox_normalized':[0,0,1,1],'color':'original'} for label in ('person','table','chair','chair')]]
        before=copy.deepcopy(raw);shown,meta=non_overlapping_doors(raw)
        self.assertEqual(shown,raw);self.assertEqual(raw,before)
        self.assertEqual(meta['suppressed_count'],0)

    def test_false_bridge_does_not_merge_two_separate_kept_doors(self):
        raw=[door((0,0,.3,1)),door((.2,0,.7,1)),door((.6,0,1,1))]
        shown,meta=non_overlapping_doors(raw)
        self.assertEqual(shown,[raw[0],raw[2]]);self.assertEqual(meta['suppressed_count'],1)

    def test_progressive_prefixes_keep_the_first_box_and_add_independent_door(self):
        raw=[door((0,0,.3,1)),door((0,0,.3,1)),door((.5,0,.8,1),'closed')]
        self.assertEqual([len(non_overlapping_doors(raw[:n])[0]) for n in (1,2,3)],[1,1,2])

    def test_published_snapshot_is_filtered_but_raw_model_output_is_preserved(self):
        raw='[["open door",0,0,500,900],["closed door",100,0,500,900],["person",100,0,500,900],["chair",100,0,500,900]]'
        result={'detections':parse(raw,'door_label_four',1000,1000),'raw_reply':raw,'status':'ok'}
        before=copy.deepcopy(result)
        encoded=io.BytesIO();Image.new('RGB',(1000,1000),'gray').save(encoded,format='JPEG');jpeg=encoded.getvalue()
        result['input_sha256']=hashlib.sha256(jpeg).hexdigest();before['input_sha256']=result['input_sha256']
        with tempfile.TemporaryDirectory() as tmp:
            publish(Path(tmp),result,jpeg)
            snapshot=json.loads((Path(tmp)/'analysis.json').read_text())
        shown=snapshot['result']
        self.assertEqual([d['label'] for d in shown['detections']],['door','person','chair'])
        self.assertEqual(shown['door_layout']['suppressed_count'],1)
        self.assertEqual(shown['raw_reply'],raw);self.assertEqual(shown['raw_detection_count'],4)
        self.assertEqual(result,before)
        self.assertEqual(hashlib.sha256(base64.b64decode(snapshot['jpeg'])).hexdigest(),shown['input_sha256'])


if __name__=='__main__':unittest.main()
