"""Appearance-refined main region: concavities, holes and conservative failure."""
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from PIL import Image,ImageDraw
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'live_vlm')]
from qwen3_fourclass import parse
from qwen3_floor_region import refine_floor


def scene(obstacle):
    image=Image.new('RGB',(320,180),'white');draw=ImageDraw.Draw(image)
    draw.rectangle((0,36,319,179),fill='#697780')
    box=[round(obstacle[i]*[320,180,320,180][i]) for i in range(4)]
    draw.rectangle(box,fill='#a13b2c')
    stream=io.BytesIO();image.save(stream,format='JPEG')
    raw=json.dumps([['table',*[round(v*1000) for v in obstacle]],['path',0,200,1000,1000]])
    return stream.getvalue(),parse(raw,'scene_path',320,180)


class FloorRegionTests(unittest.TestCase):
    def test_large_notch_and_object_boxes_preserved_without_rectangle_fallback(self):
        jpeg,rows=scene([.6,.4,1,.8]);before=copy.deepcopy(rows)
        shown,meta=refine_floor(jpeg,rows)
        self.assertEqual(meta['status'],'ok');self.assertEqual(rows,before)
        self.assertEqual(shown[0],rows[0])
        path=shown[-1];self.assertGreater(len(path['polygon_1000']),4)
        self.assertEqual(path['region_source'],'vlm_roi_cpu_grabcut')
        self.assertFalse(path['passability_verified']);self.assertFalse(path['position']['navigation_valid'])
        self.assertGreater(path['polygon_area_fraction'],.04)

    def test_large_obstacle_hole_kept_open(self):
        jpeg,rows=scene([.4,.4,.6,.65]);shown,meta=refine_floor(jpeg,rows)
        self.assertEqual(meta['status'],'ok')
        self.assertTrue(shown[-1]['polygon_holes_normalized'])

    def test_invalid_image_drops_only_floor_and_keeps_objects(self):
        _,rows=scene([.4,.4,.6,.65]);shown,meta=refine_floor(b'bad jpeg',rows)
        self.assertEqual(shown,[rows[0]])
        self.assertEqual(meta['status'],'refinement_unavailable')

    def test_no_available_main_area_does_not_fabricate_a_polygon(self):
        jpeg,rows=scene([0,.2,1,1]);shown,meta=refine_floor(jpeg,rows)
        self.assertEqual(shown,[rows[0]])
        self.assertEqual(meta['status'],'no_floor_seed')


if __name__=='__main__':unittest.main()
