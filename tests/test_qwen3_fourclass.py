import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'live_vlm'))
from qwen3_fourclass import parse, request, grammar, PROFILES, CLASS_IDS


class FourClassProtocolTests(unittest.TestCase):
    def wire(self,text,profile):
        if profile not in ('array_four','id_array_four','door_state_four','door_label_four','scene_path','scene_polygon'):return text
        return json.dumps([[(CLASS_IDS.get(item['label'],99) if profile=='id_array_four' else ('closed door' if profile in ('door_label_four','scene_path','scene_polygon') and item['label']=='door' else item['label'])),*item['bbox_2d'],
                            *(['closed'] if profile=='door_state_four' and item['label']=='door' else [])] for item in json.loads(text)])
    def test_two_chairs_keep_independent_boxes_and_same_color(self):
        text = '[{"label":"chair","bbox_2d":[0,0,100,700]},{"label":"chair","bbox_2d":[200,0,300,700]}]'
        for profile in PROFILES:
            d = parse(self.wire(text,profile), profile, 1920, 1080)
            self.assertEqual(len(d), 2)
            self.assertEqual(d[0]['color'], d[1]['color'])
            self.assertNotEqual(d[0]['instance_key'], d[1]['instance_key'])
            self.assertEqual(d[0]['source'], 'qwen3vl_grounding')
            self.assertFalse(d[0]['position']['navigation_valid'])

    def test_empty_output_is_allowed(self):
        for profile in PROFILES:
            self.assertEqual(parse('[]', profile, 100, 100), [])

    def test_unknown_class_is_not_relabelled_as_door(self):
        for profile in PROFILES:
            with self.assertRaises(ValueError):
                parse(self.wire('[{"label":"cabinet","bbox_2d":[0,0,100,100]}]',profile), profile, 100, 100)

    def test_invalid_geometry_is_not_repaired(self):
        for box in ([800,0,100,900], [0,0,1001,900], [0,0,100], [0,0,100.0,900], [False,0,100,900]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                parse(json.dumps([{'label':'door','bbox_2d':box}]), 'light_four', 100, 100)

    def test_truncated_response_is_rejected(self):
        with self.assertRaises(ValueError):
            parse('[{"label":"door","bbox_2d":[0,0,100,100]}]', 'light_four', 100, 100, finish_reason='length')

    def test_object_limit_counts_instances(self):
        text = '[{"label":"chair","bbox_2d":[0,0,100,100]},{"label":"chair","bbox_2d":[200,0,300,100]}]'
        with self.assertRaises(ValueError):
            parse(text, 'light_four', 100, 100, max_objects=1)

    def test_light_request_keeps_image_first_and_label_first(self):
        payload = request('', 'light_four')
        content = payload['messages'][0]['content']
        self.assertEqual([c['type'] for c in content], ['image_url','text'])
        self.assertIn('Omit absent classes', content[1]['text'])
        rule = next(line for line in payload['grammar'].splitlines() if line.startswith('item ::='))
        self.assertLess(rule.index('label'), rule.index('bbox_2d'))
        self.assertEqual(payload['max_tokens'], 160)
        self.assertFalse(payload['cache_prompt'])
        self.assertEqual(payload['seed'], 42)

    def test_native_request_keeps_text_first(self):
        content = request('', 'native_four')['messages'][0]['content']
        self.assertEqual([c['type'] for c in content], ['text','image_url'])
        self.assertIn('Return []', content[0]['text'])

    def test_only_whole_json_fence_is_accepted(self):
        self.assertEqual(parse('```json\n[]\n```', 'light_four', 100, 100), [])
        with self.assertRaises(ValueError):
            parse('Text ```json\n[]\n```', 'light_four', 100, 100)

    def test_removed_experiment_profiles_are_rejected(self):
        for profile in ('compact_id','compact_name','lines'):
            with self.assertRaises(ValueError):grammar(profile)
            with self.assertRaises(ValueError):request('', profile)
            with self.assertRaises(ValueError):parse('[]', profile, 100, 100)

    def test_compact_array_preserves_public_detection_interface(self):
        native='[{"label":"door","bbox_2d":[100,200,500,800]},{"label":"chair","bbox_2d":[650,100,900,800]}]'
        self.assertEqual(parse(native,'light_four',1920,1080),
                         parse(self.wire(native,'array_four'),'array_four',1920,1080))

    def test_compact_array_rejects_invalid_entries_and_truncation(self):
        for value in ([['chair',0,0,100]], [['chair',0,0,100,100,999]],
                      [['cabinet',0,0,100,100]], [[None,0,0,100,100]],
                      [['door',0,0,1001,100]], [['door',800,0,100,100]],
                      [['door',0,0,100.0,100]], [['door',False,0,100,100]],
                      [{'label':'door','bbox_2d':[0,0,100,100]}]):
            with self.subTest(value=value),self.assertRaises(ValueError):
                parse(json.dumps(value),'array_four',100,100)
        with self.assertRaises(ValueError):parse('[["door",0,0,100,100]]','array_four',100,100,finish_reason='length')
        with self.assertRaises(ValueError):parse('[["chair",0,0,100,100],["chair",200,0,300,100]]','array_four',100,100,max_objects=1)

    def test_compact_array_request_retains_budget_and_image_order(self):
        payload=request('jpeg','array_four')
        self.assertEqual([c['type'] for c in payload['messages'][0]['content']],['image_url','text'])
        self.assertEqual(payload['max_tokens'],160)
        self.assertIn('[label,x1,y1,x2,y2]',payload['messages'][0]['content'][1]['text'])
        item=next(line for line in payload['grammar'].splitlines() if line.startswith('item ::='))
        self.assertNotIn('bbox_2d',item)
        self.assertEqual(parse('```json\n[["door",0,0,100,100]]\n```','array_four',100,100)[0]['label'],'door')

    def test_numeric_ids_preserve_each_class_and_public_interface(self):
        self.assertEqual(CLASS_IDS,{'door':0,'table':1,'chair':2,'person':3})
        for label,class_id in CLASS_IDS.items():
            old=json.dumps([[label,100,200,500,800]])
            new=json.dumps([[class_id,100,200,500,800]])
            self.assertEqual(parse(old,'array_four',1280,720),parse(new,'id_array_four',1280,720))

    def test_numeric_ids_reject_wrong_types_invalid_ids_and_geometry(self):
        for class_id in (True,False,2.0,'2',None,-1,4,999):
            with self.subTest(class_id=class_id),self.assertRaises(ValueError):
                parse(json.dumps([[class_id,100,200,500,800]]),'id_array_four',1280,720)
        for box in ([800,0,100,900],[0,0,1001,900],[0,0,100.0,900],[False,0,100,900]):
            with self.subTest(box=box),self.assertRaises(ValueError):
                parse(json.dumps([[2,*box]]),'id_array_four',1280,720)
        with self.assertRaises(ValueError):parse('[[2,100,200,500,800]]','id_array_four',1280,720,finish_reason='length')
        with self.assertRaises(ValueError):parse('[[2,0,0,100,100],[2,200,0,300,100]]','id_array_four',1280,720,max_objects=1)
        self.assertEqual(parse('```json\n[[2,100,200,500,800]]\n```','id_array_four',1280,720)[0]['label'],'chair')

    def test_numeric_id_request_declares_mapping_without_changing_budgets(self):
        payload=request('jpeg','id_array_four')
        self.assertEqual([c['type'] for c in payload['messages'][0]['content']],['image_url','text'])
        self.assertEqual(payload['max_tokens'],160)
        self.assertFalse(payload['cache_prompt'])
        prompt=payload['messages'][0]['content'][1]['text']
        self.assertIn('0=door, 1=table, 2=chair, 3=person',prompt)
        self.assertIn('[class_id,x1,y1,x2,y2]',prompt)
        self.assertIn('A room-entry door MUST have class_id 0.',prompt)
        self.assertIn('A chair MUST have class_id 2.',prompt)
        self.assertIn('label ::= "0" | "1" | "2" | "3"',payload['grammar'])

    def test_open_and_closed_doors_keep_class_with_state_colors(self):
        detections=parse('[["door",0,0,400,900,"open"],["door",600,0,1000,900,"closed"]]',
                         'door_state_four',1000,1000)
        self.assertEqual([d['label'] for d in detections],['door','door'])
        self.assertEqual([d['door_state'] for d in detections],['open','closed'])
        self.assertEqual(detections[0]['color'],'#22c55e')
        self.assertEqual(detections[1]['color'],'#ef4444')
        self.assertEqual(detections[0]['door_state_source'],'vlm_single_frame')
        self.assertFalse(detections[0]['position']['navigation_valid'])

    def test_door_state_is_required_only_for_door_rows(self):
        for raw in ('[["door",0,0,100,900]]','[["door",0,0,100,900,"unknown"]]',
                    '[["door",0,0,100,900,"OPEN"]]','[["door",0,0,100,900,false]]',
                    '[["chair",0,0,100,900,"closed"]]','[["door",800,0,100,900,"closed"]]'):
            with self.subTest(raw=raw),self.assertRaises(ValueError):parse(raw,'door_state_four',1000,1000)
        mixed=parse('[["chair",0,0,100,900],["door",200,0,500,900,"closed"]]','door_state_four',1000,1000)
        self.assertNotIn('door_state',mixed[0]);self.assertEqual(mixed[1]['door_state'],'closed')
        baseline=parse('[["chair",0,0,100,900]]','array_four',1000,1000)
        self.assertEqual(mixed[0]['color'],baseline[0]['color'])
        with self.assertRaises(ValueError):parse('[["door",0,0,100,900,"closed"]]','array_four',1000,1000)

    def test_door_prompt_keeps_binary_states_and_environment_cue(self):
        payload=request('jpeg','door_state_four');prompt=payload['messages'][0]['content'][1]['text']
        self.assertIn('state must be "open" or "closed"',prompt)
        self.assertIn('single solid color',prompt);self.assertIn('complex multicolored patterns',prompt)
        self.assertIn('room background visible through a genuinely open doorway',prompt)
        self.assertNotIn('unknown',prompt)
        self.assertEqual(payload['max_tokens'],160)
        self.assertIn('door-item ::= ',payload['grammar'])
        self.assertIn('door-state ::= "\\\"open\\\"" | "\\\"closed\\\""',payload['grammar'])

    def test_four_class_prompt_and_mixed_output_do_not_turn_furniture_into_doors(self):
        prompt=request('jpeg','door_label_four')['messages'][0]['content'][1]['text']
        self.assertIn('Recognize people, chairs and tables as well as doors',prompt)
        self.assertIn('this cue does not apply to people, chairs, tables',prompt)
        raw='[["person",0,0,100,900],["table",200,100,400,700],["chair",450,100,600,900],["door",700,0,1000,900,"open"]]'
        rows=parse(raw,'door_state_four',1000,1000)
        self.assertEqual([d['label'] for d in rows],['person','table','chair','door'])
        legacy=parse(raw.replace(',["door",700,0,1000,900,"open"]',''),'array_four',1000,1000)
        self.assertEqual(rows[:3],legacy)

    def test_natural_door_labels_preserve_public_states_and_furniture(self):
        raw='[["person",0,0,100,900],["table",200,100,400,700],["chair",450,100,600,900],["open door",700,0,1000,900]]'
        rows=parse(raw,'door_label_four',1000,1000)
        self.assertEqual([d['label'] for d in rows],['person','table','chair','door'])
        self.assertEqual(rows[-1]['door_state'],'open');self.assertEqual(rows[-1]['color'],'#22c55e')
        closed=parse('[["closed door",700,0,1000,900]]','door_label_four',1000,1000)[0]
        self.assertEqual(closed['door_state'],'closed');self.assertEqual(closed['color'],'#ef4444')
        self.assertEqual(rows[:3],parse(raw.replace(',["open door",700,0,1000,900]',''),'array_four',1000,1000))
        for invalid in ('[["door",0,0,100,900]]','[["open door",0,0,100,900,"open"]]'):
            with self.assertRaises(ValueError):parse(invalid,'door_label_four',1000,1000)


if __name__ == '__main__':
    unittest.main()
