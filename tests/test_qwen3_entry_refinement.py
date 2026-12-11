"""Foreground frame association, state evidence, image identity, other classes."""
import copy,json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'live_vlm'))
from qwen3_fourclass import parse
from qwen3_entry_refinement import frame_request,refinement_reason,apply_frame_refinement


def result(rows,profile='scene_path',seconds=3):
    return {'status':'ok','input_sha256':'same-image','inference_s':seconds,'raw_reply':json.dumps(rows),
            'is_final':True,'detections':parse(json.dumps(rows),profile,1920,1080,max_objects=5)}


def frame(box):return result([['door',*box]],'array_four',2)


class EntryRefinementTests(unittest.TestCase):
    def test_conflicting_inner_boxes_are_not_current_closed_door(self):
        raw=result([['closed door',444,175,555,545],['open door',444,175,555,545],['path',0,585,1000,999]])
        original=copy.deepcopy(raw);answer=apply_frame_refinement(raw,frame([288,0,675,630]),1920,1080)
        door=answer['detections'][0]
        self.assertEqual(door['door_state'],'open');self.assertEqual(door['color'],'#22c55e')
        self.assertEqual(door['bbox_1000'],[288,0,675,630]);self.assertEqual(door['door_role'],'foreground_entry')
        self.assertFalse(door['position']['navigation_valid']);self.assertFalse(door['box_verified'])
        self.assertEqual(answer['door_refinement']['background_doors'][0]['detection']['door_state'],'closed')
        self.assertEqual(raw,original);self.assertEqual(answer['raw_reply'],raw['raw_reply'])
        self.assertEqual(answer['inference_s'],5)

    def test_open_leaf_expands_to_full_entry_while_background_stays_separate(self):
        raw=result([['closed door',444,174,555,500],['open door',555,0,680,620]])
        answer=apply_frame_refinement(raw,frame([288,0,675,630]),1920,1080)
        self.assertEqual(len(answer['detections']),1)
        self.assertEqual(answer['detections'][0]['bbox_1000'],[288,0,675,630])
        self.assertEqual(answer['detections'][0]['door_state'],'open')
        self.assertEqual(len(answer['door_refinement']['background_doors']),1)

    def test_closed_glass_boundary_is_not_open_because_background_is_visible(self):
        raw=result([['closed glass door',100,0,350,600],['open door',0,0,100,600]])
        answer=apply_frame_refinement(raw,frame([100,0,370,600]),1920,1080)
        self.assertEqual(answer['detections'][0]['door_state'],'closed')
        self.assertEqual(answer['detections'][0]['door_material'],'glass')
        self.assertEqual(answer['detections'][0]['color'],'#ef4444')
        self.assertEqual(answer['detections'][0]['bbox_1000'],[0,0,370,600])
        self.assertEqual(answer['door_refinement']['background_doors'],[])

    def test_people_tables_chairs_paths_and_independent_doors_unchanged(self):
        raw=result([['person',750,100,950,900],['chair',750,400,900,900],['table',800,300,1000,700],
                    ['open door',200,0,450,650],['closed door',850,0,1000,650]])
        before=copy.deepcopy(raw)
        answer=apply_frame_refinement(raw,frame([150,0,500,680]),1920,1080)
        self.assertEqual(answer['detections'][:3],raw['detections'][:3])
        self.assertEqual(answer['detections'][-1],raw['detections'][-1])
        self.assertEqual(raw,before)

    def test_no_extra_call_for_person_table_chair_only_or_single_closed_door(self):
        for rows in ([['person',350,0,500,900],['chair',300,200,500,900],['table',500,0,1000,900]],
                     [['closed door',600,0,1000,650]]):
            self.assertIsNone(refinement_reason(result(rows)['detections'],1920,1080))
        self.assertIsNotNone(refinement_reason(result([['open door',300,0,600,650]])['detections'],1920,1080))
        self.assertIsNotNone(refinement_reason(result([['closed door',0,0,50,600],['closed door',50,0,300,600]])['detections'],1920,1080))

    def test_failed_mismatched_or_unrelated_frame_never_changes_labels(self):
        raw=result([['open door',200,0,500,650]])
        cases=[dict(frame([200,0,500,650]),input_sha256='different-image'),
               dict(frame([200,0,500,650]),status='invalid_response'),
               frame([800,0,1000,650]),result([],'array_four'),frame([0,0,1000,1000])]
        # A full image is rejected when disproportionate to the original box.
        small=result([['open door',444,175,555,545]])
        for focused in cases[:-1]:
            answer=apply_frame_refinement(raw,focused,1920,1080)
            self.assertEqual(answer['detections'],raw['detections'])
            self.assertEqual(answer['door_refinement']['status'],'not_applied')
        answer=apply_frame_refinement(small,cases[-1],1920,1080)
        self.assertEqual(answer['door_refinement']['reason'],'implausible_frame_expansion')

    def test_closed_background_only_does_not_invent_an_open_state(self):
        raw=result([['closed door',444,175,555,545]])
        answer=apply_frame_refinement(raw,frame([288,0,675,630]),1920,1080)
        self.assertEqual(answer['detections'],raw['detections'])
        self.assertEqual(answer['door_refinement']['reason'],'only_background_doors_no_open_entry_evidence')

    def test_frame_request_is_localization_only_and_single_door(self):
        payload=frame_request('jpeg')
        prompt=payload['messages'][0]['content'][1]['text']
        self.assertIn('not open/closed classification',prompt)
        self.assertIn('NOT a smaller door visible farther inside it',prompt)
        self.assertEqual(payload['max_tokens'],64)
        labels=next(l for l in payload['grammar'].splitlines() if l.startswith('label ::='))
        self.assertNotIn('chair',labels);self.assertNotIn('open',labels)
        self.assertEqual([x['type'] for x in payload['messages'][0]['content']],['image_url','text'])


if __name__=='__main__':unittest.main()
