"""Reject unsafe geometry before automatic suggestions reach the editor."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('local_vlm_batch',Path(__file__).resolve().parents[1]/'tools/dataset/local_vlm_batch.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


class ParseTests(unittest.TestCase):
    def test_normalized_coordinates_map_to_original_image(self):
        boxes,changes=worker.parse('[{"label":"door_open","bbox_2d":[100,200,900,800]}]',1920,1080)
        self.assertEqual(boxes,[['door_open',192,216,1728,864]])
        self.assertFalse(changes)

    def test_empty_result_is_distinct_from_invalid_response(self):
        self.assertEqual(worker.parse('[]',1920,1080)[0],[])
        for raw in ('invalid','{}','[{"label":"door","bbox_2d":[0,0,100,100]}]',
                    '[{"label":"chair","bbox_2d":[0,0,1001,100]}]',
                    '[{"label":"chair","bbox_2d":[100,0,50,100]}]',
                    '[{"label":"chair","bbox_2d":[false,0,100,100]}]'):
            with self.assertRaises(ValueError):worker.parse(raw,1920,1080)

    def test_alias_and_markdown_corrections_are_disclosed(self):
        boxes,changes=worker.parse('```json\n[{"label":"closed_door","bbox_2d":[0,0,500,500]}]\n```',80,40)
        self.assertEqual(boxes,[['door_closed',0,0,40,20]])
        self.assertIn('removed_markdown',changes)


if __name__=='__main__':unittest.main()
