"""Glass door wire labels retain the existing door/state/navigation contract."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'live_vlm'))
from qwen3_fourclass import grammar, parse, request
from qwen3_stream import WholeItems
from qwen3_door_layout import non_overlapping_doors,consolidate_door_fragments


class GlassDoorTests(unittest.TestCase):
    def test_fragment_union_preserves_raw_boxes_and_other_classes(self):
        raw='[["closed door",100,0,350,600],["open door",0,0,100,600],["person",500,0,700,800],["chair",600,400,900,900],["path",0,600,1000,1000]]'
        detections=parse(raw,'scene_path',1920,1080,max_objects=5);before=copy.deepcopy(detections)
        shown,meta=consolidate_door_fragments(detections,1920,1080)
        self.assertEqual([d['label'] for d in shown],['door','person','chair','path'])
        self.assertEqual(shown[0]['bbox_1000'],[0,0,350,600])
        self.assertEqual(shown[0]['door_state'],'closed')
        self.assertEqual(shown[0]['color'],'#ef4444')
        self.assertNotIn('door_material',shown[0])
        self.assertFalse(shown[0]['box_verified']);self.assertFalse(shown[0]['position']['navigation_valid'])
        self.assertEqual(shown[1:],detections[2:]);self.assertEqual(detections,before)
        self.assertEqual(meta['group_count'],1);self.assertTrue(meta['groups'][0]['state_conflict'])

    def test_four_parallel_strips_become_one_without_expanding_past_predictions(self):
        raw=json.dumps([['closed glass door',x,0,x+60,600] for x in (200,280,360,440)])
        rows=parse(raw,'scene_path',1920,1080,max_objects=5)
        shown,meta=consolidate_door_fragments(rows,1920,1080)
        self.assertEqual(len(shown),1);self.assertEqual(shown[0]['bbox_1000'],[200,0,500,600])
        self.assertEqual(shown[0]['door_material'],'glass');self.assertEqual(meta['group_count'],1)

    def test_grouping_keeps_full_doors_and_different_depths_separate(self):
        examples=[
            [['closed door',0,0,400,600],['open door',400,0,800,600]],
            [['closed door',444,174,555,500],['open door',555,0,680,620]],
            [['closed door',0,0,60,600],['closed door',110,0,170,600]],
            [['closed door',0,0,300,600],['open door',200,0,350,600]]]
        for entries in examples:
            with self.subTest(entries=entries):
                rows=parse(json.dumps(entries),'scene_path',1920,1080,max_objects=5)
                shown,meta=consolidate_door_fragments(rows,1920,1080)
                self.assertEqual(shown,rows);self.assertEqual(meta['group_count'],0)

    def test_primary_entry_limits_doors_but_keeps_furniture_and_path(self):
        payload=request('jpeg','scene_path',5,primary_entry=True)
        prompt=payload['messages'][0]['content'][1]['text']
        self.assertIn('at most ONE complete doorway assembly',prompt)
        self.assertIn('including BOTH leaves',prompt)
        self.assertIn('left outside frame edge to the right outside frame edge',prompt)
        self.assertIn('Keep people and furniture as their own classes',prompt)
        self.assertIn('entry-door',payload['grammar'])
        self.assertIn('entry-door'+ ' ("," others-4)?',payload['grammar'])
        self.assertNotIn('entry-door ("," entries-',payload['grammar'])
        self.assertEqual(payload['max_tokens'],160)
        rows=parse('[["closed glass door",0,0,400,900],["chair",450,100,550,900],["person",600,0,700,900],["table",750,200,950,900],["path",400,900,1000,1000]]',
                   'scene_path',1920,1080,max_objects=5)
        self.assertEqual([d['label'] for d in rows],['door','chair','person','table','path'])
        self.assertEqual(rows[0]['door_material'],'glass')

    def test_all_entries_mode_is_still_available(self):
        self.assertNotIn('entry-door ::= ',grammar('scene_path',5))
        for profile in ('native_four','array_four'):
            with self.assertRaises(ValueError):grammar(profile,4,primary_entry=True)

    def test_open_closed_glass_keeps_door_class_and_state_colors(self):
        raw='[["open glass door",10,20,400,900],["closed glass door",550,10,950,950]]'
        for profile in ('door_label_four','scene_path','scene_polygon'):
            rows=parse(raw,profile,1920,1080)
            self.assertEqual([d['label'] for d in rows],['door','door'])
            self.assertEqual([d['door_material'] for d in rows],['glass','glass'])
            self.assertEqual([d['door_state'] for d in rows],['open','closed'])
            self.assertEqual([d['color'] for d in rows],['#22c55e','#ef4444'])
            self.assertTrue(all(d['door_material_source']=='vlm_single_frame' for d in rows))
            self.assertTrue(all(not d['box_verified'] and not d['position']['navigation_valid'] for d in rows))

    def test_no_glass_material_inferred_for_ordinary_door_or_furniture(self):
        raw='[["closed door",0,0,200,900],["chair",300,200,450,900],["person",500,0,650,900],["table",700,400,1000,900]]'
        rows=parse(raw,'door_label_four',1000,1000)
        self.assertEqual([d['label'] for d in rows],['door','chair','person','table'])
        self.assertTrue(all('door_material' not in d for d in rows))

    def test_scene_keeps_glass_door_and_floor_without_extra_model_calls(self):
        rows=parse('[["closed glass door",0,0,400,900],["person",500,0,700,800],["path",400,800,900,1000]]',
                   'scene_path',1000,1000,max_objects=5)
        self.assertEqual([d['label'] for d in rows],['door','person','path'])
        self.assertEqual(rows[0]['door_material'],'glass')
        self.assertFalse(rows[-1]['passability_verified'])
        for profile in ('door_label_four','scene_path','scene_polygon'):
            payload=request('jpeg',profile,5)
            prompt=payload['messages'][0]['content'][1]['text']
            self.assertIn('open glass door',prompt);self.assertIn('closed glass door',prompt)
            self.assertIn('Transparency, reflections and background clutter',prompt)
            self.assertIn('A window or fixed glass partition',prompt)
            self.assertIn('glass doors, or the room background',prompt)
            self.assertIn('open glass door',grammar(profile,5))
            self.assertIn('closed glass door',grammar(profile,5))
            self.assertEqual(payload['max_tokens'],160)

    def test_glass_still_requires_valid_geometry_and_an_explicit_binary_state(self):
        for raw in ('[["glass door",0,0,500,900]]','[["unknown glass door",0,0,500,900]]',
                    '[["closed glass door",500,0,0,900]]','[["open glass door",0,0,true,900]]',
                    '[["closed glass door",0,0,500,900,"closed"]]'):
            with self.subTest(raw=raw),self.assertRaises(ValueError):parse(raw,'door_label_four',1000,1000)

    def test_stream_waits_for_complete_glass_box_and_keeps_material(self):
        stream=WholeItems('scene_path',1000,1000,5)
        self.assertEqual(stream.feed('[["closed glass door",0,0,400,'),[])
        rows=stream.feed('900]')[0]
        self.assertEqual(rows[0]['door_material'],'glass')
        self.assertEqual(rows[0]['door_state'],'closed')
        self.assertEqual(rows[0]['color'],'#ef4444')

    def test_layout_suppresses_duplicate_glass_and_ordinary_door_boxes(self):
        rows=parse('[["closed glass door",0,0,400,900],["open door",10,10,390,880],["chair",20,20,300,800]]',
                   'door_label_four',1000,1000)
        before=copy.deepcopy(rows);shown,layout=non_overlapping_doors(rows)
        self.assertEqual([d['label'] for d in shown],['door','chair'])
        self.assertEqual(shown[0]['door_material'],'glass')
        self.assertEqual(layout['suppressed_count'],1)
        self.assertEqual(rows,before)


if __name__=='__main__':unittest.main()
