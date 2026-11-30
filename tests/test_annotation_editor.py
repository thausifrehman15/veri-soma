import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request
import urllib.error

from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/dataset'))
from annotation_editor import Dataset,revision,server_for


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        for name in ('images','annotations','metadata'):(self.root/name).mkdir()
        rows=[]
        for frame in (1,2):
            path=self.root/f'images/frame_{frame:06d}.jpg'
            Image.new('RGB',(80,40),'gray').save(path)
            rows.append({'image':f'images/{path.name}','frame_index':frame,'width':80,'height':40,
                         'header_stamp_ns':str(frame*10**9),'bag_receive_ns':str(frame*10**9+1),
                         'video_pts_ns':str(frame*10**9),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        for name in ('frames.csv','candidates_1hz.csv'):
            with (self.root/'metadata'/name).open('w',newline='') as stream:
                w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        sample={'id':'frame_000001','image':rows[0]['image'],'source_frame':1,'width':80,'height':40,
                'boxes':[['door_closed',10,0,50,30]],'note':'','negative':False,
                'human_reviewed':False,'video_pts_ns':str(10**9),'header_stamp_ns':str(10**9),
                'bag_receive_ns':str(10**9+1)}
        (self.root/'annotations/seed_samples.json').write_text(json.dumps([sample]))
        self.ds=Dataset(self.root)

    def tearDown(self):self.temp.cleanup()

    def test_save_updates_all_formats_and_preserves_original(self):
        old=self.ds.get('frame_000001');before=(self.root/old['image']).read_bytes()
        changed=self.ds.save({'id':old['id'],'revision':revision(old),'boxes':[['door_open',4,2,60,36]],'human_reviewed':True})
        self.assertEqual(changed['boxes'][0][0],'door_open')
        self.assertEqual((self.root/old['image']).read_bytes(),before)
        label=json.loads((self.root/'annotations/labelme/frame_000001.json').read_text())
        self.assertEqual(label['shapes'][0]['points'],[[4,2],[60,36]])
        sft=json.loads((self.root/'annotations/seed_sft_local.jsonl').read_text())
        target=json.loads(sft['messages'][1]['content'])
        self.assertEqual(target,[{'label':'door_open','bbox_2d':[50,50,750,900]}])
        coco=json.loads((self.root/'annotations/seed_grounding_coco.json').read_text())
        self.assertEqual(coco['annotations'][0]['bbox'],[4,2,56,34])
        with self.assertRaises(RuntimeError):self.ds.save({'id':old['id'],'revision':revision(old),'boxes':[]})

    def test_invalid_box_rejected_without_changing_labels(self):
        old=self.ds.get('frame_000001')
        for box in (['door',1,1,10,10],['chair',-1,0,10,10],['chair',10,0,5,20],['chair',0,0,float('nan'),20]):
            with self.assertRaises(ValueError):self.ds.save({'id':old['id'],'revision':revision(old),'boxes':[box]})
        self.assertEqual(self.ds.get(old['id']),old)

    def test_unlabeled_can_be_added_and_excluded(self):
        old=self.ds.get('frame_000002');self.assertTrue(old['unlabeled'])
        self.ds.save({'id':old['id'],'revision':revision(old),'boxes':[],'exclude_from_training':True,'note':'unclear state'})
        report=json.loads((self.root/'annotation_report.json').read_text())
        self.assertEqual(report['annotated_samples'],2);self.assertEqual(report['training_samples'],1)

    def test_http_requires_token_and_blocks_unknown_image(self):
        server=server_for(self.ds,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));url=f'http://127.0.0.1:{server.server_port}'
        try:
            with opener.open(url+'/api/index') as response:listing=json.load(response)
            self.assertEqual(len(listing['items']),2)
            request=urllib.request.Request(url+'/api/save',data=b'{}',headers={'Content-Type':'application/json'})
            with self.assertRaises(urllib.error.HTTPError) as failed:opener.open(request)
            self.assertEqual(failed.exception.code,403)
            with self.assertRaises(urllib.error.HTTPError):opener.open(url+'/image?id=../../secrets')
        finally:server.shutdown();server.server_close();thread.join(timeout=2)

    def test_import_is_pending_and_never_overwrites_existing_labels(self):
        before=self.ds.get('frame_000001')
        result=self.ds.import_predictions([
            {'id':'frame_000001','boxes':[['chair',1,1,20,20]],'model':'test'},
            {'id':'frame_000002','boxes':[['door_open',2,0,60,35]],'model':'test'}])
        self.assertEqual(result['added'],1)
        self.assertEqual(self.ds.get('frame_000001'),before)
        pending=self.ds.get('frame_000002')
        self.assertTrue(pending['pending_review']);self.assertTrue(pending['exclude_from_training'])
        self.assertFalse(pending['human_reviewed'])
        report=json.loads((self.root/'annotation_report.json').read_text())
        self.assertEqual(report['training_samples'],1)

    def test_model_suggestion_requires_review_before_training_export(self):
        self.ds.import_predictions([{'id':'frame_000002','boxes':[['door_open',2,0,60,35]],'model':'test'}])
        pending=self.ds.get('frame_000002')
        saved=self.ds.save({'id':pending['id'],'revision':revision(pending),'boxes':pending['boxes'],
                            'human_reviewed':False,'exclude_from_training':False})
        self.assertTrue(saved['exclude_from_training']);self.assertTrue(saved['pending_review'])
        confirmed=self.ds.save({'id':saved['id'],'revision':revision(saved),'boxes':saved['boxes'],
                                'human_reviewed':True,'exclude_from_training':False})
        self.assertFalse(confirmed['pending_review']);self.assertFalse(confirmed['exclude_from_training'])
        report=json.loads((self.root/'annotation_report.json').read_text())
        self.assertEqual(report['training_samples'],2);self.assertEqual(report['human_reviewed_samples'],1)


if __name__=='__main__':unittest.main()
