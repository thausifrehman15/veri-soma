import base64,copy,io,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'live_vlm'))
from qwen3_fourclass import parse
from qwen3_object_quality import distinct_furniture
from PIL import Image


class ObjectQualityTests(unittest.TestCase):
    def rows(self,rows):return parse(json.dumps(rows),'scene_path',1920,1080,max_objects=5)

    def test_recorded_duplicate_table_and_identical_chairs_are_suppressed(self):
        rows=self.rows([['table',400,100,970,780],['table',380,100,970,780],
                        ['chair',0,250,140,700],['chair',0,250,140,700]])
        original=copy.deepcopy(rows);shown,meta=distinct_furniture(rows)
        self.assertEqual(shown,[rows[0],rows[2]])
        self.assertEqual(meta['suppressed_count'],2)
        self.assertFalse(meta['semantic_verification']);self.assertEqual(rows,original)

    def test_neighbouring_overlapping_chairs_and_different_classes_survive(self):
        rows=self.rows([['chair',100,200,400,800],['chair',150,200,450,800],
                        ['table',100,200,400,800],['person',100,200,400,800],['open door',100,200,400,800]])
        shown,meta=distinct_furniture(rows)
        self.assertEqual(shown,rows);self.assertEqual(meta['suppressed_count'],0)

    def test_nonduplicates_empty_and_unlocalized_rows_unchanged(self):
        rows=[{'label':'chair','bbox_normalized':None},{'label':'chair','bbox_normalized':None}]
        self.assertEqual(distinct_furniture(rows)[0],rows)
        self.assertEqual(distinct_furniture([])[0],[])

    def test_published_snapshot_keeps_original_evidence_and_other_classes(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'camera_sdk'))
        from go2_qwen3_fast import publish
        rows=self.rows([['person',450,240,640,640],['table',400,100,970,780],['table',380,100,970,780]])
        result={'detections':rows,'raw_reply':'original response','status':'ok'};before=copy.deepcopy(result)
        data=io.BytesIO();Image.new('RGB',(192,108),'gray').save(data,'JPEG');jpeg=data.getvalue()
        with tempfile.TemporaryDirectory() as folder:
            publish(Path(folder),result,jpeg)
            snapshot=json.loads((Path(folder)/'analysis.json').read_text())
        self.assertEqual(snapshot['result']['detections'],rows[:2])
        self.assertEqual(snapshot['result']['object_quality']['suppressed_count'],1)
        self.assertEqual(snapshot['result']['raw_reply'],result['raw_reply'])
        self.assertEqual(base64.b64decode(snapshot['jpeg']),jpeg);self.assertEqual(result,before)


if __name__=='__main__':unittest.main()
