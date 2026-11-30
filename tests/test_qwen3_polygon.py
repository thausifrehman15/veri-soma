"""Irregular floor geometry, small-region suppression and progressive decoding."""
import copy
import json
from pathlib import Path
import sys
import unittest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'live_vlm')]
from qwen3_path_geometry import floor_polygon
from qwen3_fourclass import parse,request
from qwen3_stream import WholeItems

CONCAVE=[[100,1000],[250,600],[450,400],[500,800],[750,600],[950,1000]]


class PolygonTests(unittest.TestCase):
    def test_concave_vertices_preserved_and_envelope_is_not_a_mask(self):
        points=copy.deepcopy(CONCAVE)
        d=parse(json.dumps([['path',points]]),'scene_polygon',1000,1000)[0]
        self.assertEqual(d['polygon_1000'],points)
        self.assertEqual(d['bbox_1000'],[100,400,950,1000])
        self.assertEqual(d['geometry_kind'],'vlm_visible_floor_polygon')
        self.assertTrue(d['box_is_polygon_envelope'])
        self.assertFalse(d['passability_verified']);self.assertFalse(d['route_available'])
        self.assertEqual(points,CONCAVE)
        self.assertEqual(d['position']['center_uv'],d['polygon_center_uv'])
        self.assertFalse(d['position']['robot_frame_valid'])

    def test_clockwise_and_counterclockwise_have_same_area_and_center(self):
        a=floor_polygon(CONCAVE);b=floor_polygon(list(reversed(CONCAVE)))
        self.assertAlmostEqual(a['polygon_area_fraction'],b['polygon_area_fraction'])
        for x,y in zip(a['polygon_center_uv'],b['polygon_center_uv']):self.assertAlmostEqual(x,y)
        self.assertEqual(floor_polygon(CONCAVE+[CONCAVE[0]]),a)

    def test_small_island_is_omitted_without_dropping_people(self):
        raw=json.dumps([['person',0,0,100,900],['path',[[0,900],[100,900],[100,1000],[0,1000]]]])
        rows=parse(raw,'scene_polygon',1000,1000)
        self.assertEqual([d['label'] for d in rows],['person'])

    def test_bad_vertices_crossing_and_degenerate_shapes_rejected(self):
        bad=[[[0,0],[1000,1000],[1000,0],[0,1000]],
             [[0,0],[0,0],[1000,1000],[0,1000]],
             [[0,0],[100,100],[200,200],[300,300]],
             [[False,0],[1000,0],[1000,1000],[0,1000]],
             [[0,0],[1001,0],[1000,1000],[0,1000]],
             [[0,0],[1000.,0],[1000,1000],[0,1000]],CONCAVE[:3],CONCAVE+CONCAVE[:3]]
        for points in bad:
            with self.subTest(points=points),self.assertRaises(ValueError):floor_polygon(points)

    def test_rectangle_wire_cannot_be_faked_into_polygon(self):
        with self.assertRaises(ValueError):parse('[["path",0,500,1000,1000]]','scene_polygon',1000,1000)
        with self.assertRaises(ValueError):parse(json.dumps([['path',CONCAVE]]*2),'scene_polygon',1000,1000)

    def test_furniture_and_open_closed_doors_keep_existing_interface(self):
        raw='[["chair",0,0,200,900],["closed door",300,0,500,900],["open door",600,0,900,900]]'
        self.assertEqual(parse(raw,'scene_polygon',1000,1000),parse(raw,'door_label_four',1000,1000))

    def test_only_whole_polygon_can_stream_and_truncation_is_rejected(self):
        text=json.dumps([['path',CONCAVE]],separators=(',',':'))
        reader=WholeItems('scene_polygon',1000,1000,5)
        for c in text[:-2]:self.assertEqual(reader.feed(c),[])
        update=reader.feed(text[-2:]);self.assertEqual(len(update),1)
        self.assertEqual(update[0][0]['polygon_1000'],CONCAVE)
        with self.assertRaises(ValueError):parse(text,'scene_polygon',1000,1000,finish_reason='length')

    def test_prompt_and_grammar_require_boundary_points(self):
        payload=request('jpeg','scene_polygon',5,192)
        prompt=payload['messages'][0]['content'][1]['text']
        self.assertIn('single largest',prompt);self.assertIn('actual irregular boundary',prompt)
        self.assertIn('small islands',prompt);self.assertIn('point ("," point){3,7}',payload['grammar'])
        self.assertEqual(payload['max_tokens'],192)


if __name__=='__main__':unittest.main()
