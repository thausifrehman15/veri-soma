"""Data integrity and collector lifecycle checks; no real camera or movement."""
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('go2_collect', ROOT / 'data_collection/collect.py')
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)
from go2_camera_reader import CameraFrame, CameraError
import cv2
import numpy as np


def frame(level):
    ok, encoded = cv2.imencode('.jpg', np.full((48, 64, 3), level, dtype=np.uint8))
    assert ok
    return CameraFrame(encoded.tobytes(), 64, 48, 1000000000, 1100000000, 100)


class CollectionTests(unittest.TestCase):
    def test_paths_reject_traversal_and_unsafe_names(self):
        for name in ('../escape', '/tmp/escape', '', 'a/b', '..', 'x y'):
            with self.assertRaises(ValueError):
                collect.session_path(ROOT, name)
        self.assertEqual(collect.session_path(ROOT, 'lab01_02').name, 'lab01_02')

    def test_filter_compares_last_saved_frame_and_manual_override(self):
        sampler = collect.Sampler(1, 4)
        self.assertTrue(sampler.consider(frame(10), 0)[0])
        self.assertFalse(sampler.consider(frame(80), .5)[0])
        self.assertFalse(sampler.consider(frame(12), 1)[0])
        self.assertTrue(sampler.consider(frame(16), 2)[0])
        self.assertTrue(sampler.consider(frame(16), 2.1, forced=True)[0])

    def test_native_jpeg_and_archive_offsets_are_lossless(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'runtime') as temporary:
            directory = Path(temporary) / 'lab01'
            recorder = collect.Recorder(directory, {'scene': 'main_lab'}, video=True)
            originals = [frame(10), frame(100)]
            for i, original in enumerate(originals):
                recorder.write(original, i * 1000000000, i == 0, 'difference', None)
            recorder.close('complete', 0, 2)
            rows = [json.loads(line) for line in (directory / 'frames.jsonl').read_text().splitlines()]
            archive = (directory / 'camera.mjpg').read_bytes()
            for row, original in zip(rows, originals):
                offset = row['mjpeg_offset']
                self.assertEqual(archive[offset:offset + row['jpeg_bytes']], original.jpeg)
                self.assertIsNone(row['camera_exposure_unix_ns'])
            self.assertEqual((directory / rows[0]['image']).read_bytes(), originals[0].jpeg)
            self.assertIsNone(rows[1]['image'])
            with self.assertRaises(FileExistsError):
                collect.Recorder(directory, {}, video=True)

    def test_no_video_does_not_create_archive(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'runtime') as temporary:
            directory = Path(temporary) / 'lab01'
            recorder = collect.Recorder(directory, {}, video=False)
            recorder.write(frame(30), 1, True, 'manual', None)
            recorder.close('stopped', 0, 1)
            self.assertFalse((directory / 'camera.mjpg').exists())
            self.assertEqual(json.loads((directory / 'RESULT.json').read_text())['images'], 1)

    def test_camera_failure_writes_result_and_does_not_report_success(self):
        class BrokenReader:
            sdk_file = 'fake_sdk'
            def __init__(self, *args): pass
            def capture(self): raise CameraError('simulated timeout')
        with tempfile.TemporaryDirectory(dir=ROOT / 'runtime') as temporary:
            root = Path(temporary)
            with patch.object(collect, 'ROOT', root), \
                 patch.object(collect.sys, 'platform', 'linux'), \
                 patch.object(collect, 'active_inference', return_value=[]), \
                 patch.object(collect, 'camera_lock', return_value=nullcontext()), \
                 patch.object(collect, 'keyboard', return_value=nullcontext(lambda: '')), \
                 patch.object(collect, 'temperatures', return_value={}), \
                 patch.object(collect, 'Go2CameraReader', BrokenReader):
                result = collect.main(['--session', 'broken', '--max-errors', '1',
                                       '--diff-threshold', '0', '--min-free-gb', '.0001'])
            self.assertEqual(result, 1)
            saved = json.loads((root / 'data_collection/dataset/raw/broken/RESULT.json').read_text())
            self.assertEqual(saved['status'], 'capture_failed')
            self.assertEqual(saved['errors'], 1)

    def test_pause_manual_shot_and_quit(self):
        class Reader:
            sdk_file = 'fake_sdk'
            def __init__(self, *args): pass
            def capture(self): return frame(40)
        keys = iter(['s', 'q'])
        with tempfile.TemporaryDirectory(dir=ROOT / 'runtime') as temporary:
            root = Path(temporary)
            with patch.object(collect, 'ROOT', root), \
                 patch.object(collect.sys, 'platform', 'linux'), \
                 patch.object(collect, 'active_inference', return_value=[]), \
                 patch.object(collect, 'camera_lock', return_value=nullcontext()), \
                 patch.object(collect, 'keyboard', return_value=nullcontext(lambda: next(keys))), \
                 patch.object(collect, 'temperatures', return_value={}), \
                 patch.object(collect, 'Go2CameraReader', Reader):
                result = collect.main(['--session', 'manual', '--paused', '--fps', '100',
                                       '--diff-threshold', '0', '--min-free-gb', '.0001'])
            self.assertEqual(result, 0)
            saved = json.loads((root / 'data_collection/dataset/raw/manual/RESULT.json').read_text())
            self.assertEqual(saved['images'], 1)
            self.assertEqual(saved['frames'], 1)
            self.assertEqual(saved['status'], 'stopped')


if __name__ == '__main__':
    unittest.main()
