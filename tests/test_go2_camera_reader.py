"""Offline error/boundary tests; these do not represent a robot camera test."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

spec=importlib.util.spec_from_file_location('go2_camera_reader',Path(__file__).resolve().parents[1]/'camera_sdk/go2_camera_reader.py')
camera=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=camera
spec.loader.exec_module(camera)

# Minimal SOF envelope exercises header parsing only, not JPEG decoding.
HEADER=b'\xff\xd8\xff\xc0\x00\x0b\x08\x00\xf0\x01\x40\x01\x01\x11\x00\xff\xd9'
TEST_ROOT=Path(__file__).resolve().parents[1]/'results'

class CameraReaderTests(unittest.TestCase):
    def test_failed_rpc_cannot_publish_its_payload(self):
        reader=camera.Go2CameraReader.__new__(camera.Go2CameraReader)
        reader._client=Mock()
        reader._client.GetImageSample.return_value=(3102,HEADER)
        with self.assertRaisesRegex(camera.CameraError,'3102'): reader.capture()

    def test_malformed_success_payload_is_rejected(self):
        reader=camera.Go2CameraReader.__new__(camera.Go2CameraReader)
        reader._client=Mock()
        reader._client.GetImageSample.return_value=(0,b'not an image')
        with self.assertRaises(camera.CameraError): reader.capture()

    def test_output_cannot_escape_project(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            root=Path(temporary)
            with self.assertRaises(ValueError): camera.project_path(root,Path('../outside'))
            with self.assertRaises(ValueError): camera.project_path(root,root)

    def test_saved_frame_keeps_actual_dimensions_and_unknown_exposure(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            root=Path(temporary)
            width,height=camera.jpeg_dimensions(HEADER)
            frame=camera.CameraFrame(HEADER,width,height,1000,2000,0.001)
            record=camera.store_frame(root,frame,1,'eth0',0,'sdk.py')
            self.assertEqual((record['width'],record['height']),(320,240))
            self.assertIsNone(record['camera_exposure_unix_ns'])
            self.assertEqual(record['request_start_unix_ns'],1000)
            self.assertEqual(record['response_received_unix_ns'],2000)
            self.assertEqual((root/'latest.jpg').read_bytes(),HEADER)
            self.assertEqual(json.loads((root/'latest.json').read_text())['jpeg_sha256'],record['jpeg_sha256'])

if __name__=='__main__': unittest.main()
