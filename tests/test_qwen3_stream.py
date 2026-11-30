"""Whole-item/SSE regressions and a real HTTP progressive-delivery test."""
import base64
import hashlib
import io
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'live_vlm'),str(ROOT/'camera_sdk')]
from qwen3_stream import WholeItems,sse_data,stream_completion
from qwen3_fourclass import parse
from go2_qwen3_fast import Qwen3Server,publish


def event(value):
    return b'data: '+json.dumps(value,ensure_ascii=False).encode()+b'\r\n\r\n'


def delta(text='',finish=None):
    return event({'choices':[{'index':0,'delta':{'content':text},'finish_reason':finish}]})


def completed(raw,finish='stop',done=True):
    return delta(raw)+delta(finish=finish)+(b'data: [DONE]\n\n' if done else b'')


class Opener:
    def __init__(self,body):self.body=body;self.payload=None
    def open(self,message,timeout):
        self.payload=json.loads(message.data)
        return io.BytesIO(self.body)


class StreamTests(unittest.TestCase):
    def run_stream(self,body,profile='array_four',limit=4):
        updates=[];opener=Opener(body)
        result=stream_completion(opener,'http://127.0.0.1/fake',{'max_tokens':160},profile,1280,720,updates.append,max_objects=limit)
        return result,updates,opener

    def test_character_boundaries_never_publish_half_a_box(self):
        reader=WholeItems('array_four',1000,1000,4)
        first='["chair",100,200,500,800]'
        for c in '['+first[:-1]:self.assertEqual(reader.feed(c),[])
        update=reader.feed(']')
        self.assertEqual(len(update),1);self.assertEqual(len(update[0]),1)
        self.assertEqual(update[0][0]['bbox_xyxy'],[100.,200.,500.,800.])
        for c in ',["chair",600,200,900,800':self.assertEqual(reader.feed(c),[])
        both=reader.feed(']]')[0]
        self.assertEqual(len(both),2);self.assertEqual(both[0]['color'],both[1]['color'])
        self.assertNotEqual(both[0]['instance_key'],both[1]['instance_key'])

    def test_all_profiles_keep_exact_public_interface(self):
        for profile,raw in (
            ('array_four','[["door",100,200,500,800]]'),
            ('id_array_four','[[0,100,200,500,800]]'),
            ('light_four','[{"label":"door","bbox_2d":[100,200,500,800]}]'),
            ('native_four','[{"bbox_2d":[100,200,500,800],"label":"door"}]')):
            with self.subTest(profile=profile):
                result,updates,_=self.run_stream(completed(raw),profile)
                self.assertEqual(result['status'],'ok')
                self.assertEqual(result['detections'],parse(raw,profile,1280,720))
                self.assertEqual([len(r['detections']) for r in updates],[0,1])
                self.assertFalse(updates[1]['is_final']);self.assertTrue(result['is_final'])
                self.assertLessEqual(result['first_box_s'],result['inference_s'])

    def test_empty_reply_is_final_empty_without_fake_first_box(self):
        result,updates,opener=self.run_stream(completed('[]'))
        self.assertEqual(result['status'],'ok');self.assertEqual(result['detections'],[])
        self.assertIsNone(result['first_box_s']);self.assertEqual(len(updates),1)
        self.assertTrue(opener.payload['stream']);self.assertEqual(opener.payload['max_tokens'],160)

    def test_door_waits_for_state_before_streaming_the_whole_row(self):
        reader=WholeItems('door_state_four',1000,1000,4)
        self.assertEqual(reader.feed('[["door",0,0,400,900,'),[])
        self.assertEqual(reader.feed('"clo'),[])
        detections=reader.feed('sed"]')[0]
        self.assertEqual(detections[0]['door_state'],'closed')
        result,updates,_=self.run_stream(completed('[["door",0,0,400,900,"open"]]'),'door_state_four')
        self.assertEqual(result['status'],'ok');self.assertEqual(result['detections'][0]['door_state'],'open')
        self.assertEqual(updates[-1]['detections'][0]['door_state'],'open')
        result,updates,_=self.run_stream(completed('[["closed door",0,0,400,900],["person",500,0,800,900]]'),'door_label_four')
        self.assertEqual(result['status'],'ok');self.assertEqual(result['detections'][0]['door_state'],'closed')
        self.assertEqual([len(r['detections']) for r in updates],[0,1,2])

    def test_invalid_row_or_duplicate_keys_are_not_published(self):
        cases=[('array_four','[["door",800,0,100,900]]'),
               ('array_four','[["door",false,0,100,900]]'),
               ('id_array_four','[[true,0,0,100,900]]'),
               ('native_four','[{"label":"chair","label":"door","bbox_2d":[0,0,100,900]}]')]
        for profile,raw in cases:
            with self.subTest(raw=raw):
                result,updates,_=self.run_stream(completed(raw),profile)
                self.assertEqual(result['status'],'invalid_response');self.assertEqual(result['detections'],[])
                self.assertTrue(all(not r['detections'] for r in updates))

    def test_late_invalid_row_clears_provisional_boxes(self):
        raw='[["chair",0,0,100,900],["door",800,0,100,900]]'
        # Separate chunks ensure the valid first row reached the UI before failure.
        body=delta(raw[:raw.index(',["door"')])+delta(raw[raw.index(',["door"'):])+delta(finish='stop')+b'data: [DONE]\n\n'
        result,updates,_=self.run_stream(body)
        self.assertEqual(len(updates[-1]['detections']),1)
        self.assertTrue(result['is_final']);self.assertEqual(result['detections'],[])
        self.assertEqual(result['status'],'invalid_response')

    def test_truncation_or_missing_terminal_marker_clears_boxes(self):
        raw='[["chair",0,0,100,900]]'
        for body in (completed(raw,finish='length'),completed(raw,finish='content_filter'),completed(raw,done=False),delta(raw)+b'data: [DONE]\n\n',
                     delta(raw),delta(raw[:-1])+delta(finish='stop')+b'data: [DONE]\n\n'):
            with self.subTest(body=body):
                result,updates,_=self.run_stream(body)
                self.assertTrue(any(r['detections'] for r in updates))
                self.assertEqual(result['status'],'invalid_response');self.assertEqual(result['detections'],[])

    def test_usage_timings_comments_and_utf8_events_are_supported(self):
        body=b': keepalive\r\n\r\n'+event({'model':'模型','choices':[]})+delta('[["chair",0,0,100,900]]')
        body+=event({'choices':[{'index':0,'delta':{},'finish_reason':'stop'}],'timings':{'predicted_n':19}})
        body+=event({'choices':[],'usage':{'completion_tokens':19}})+b'data: [DONE]\n\n'
        result,_,_=self.run_stream(body)
        self.assertEqual(result['status'],'ok');self.assertEqual(result['timings'],{'predicted_n':19})
        self.assertEqual(result['usage'],{'completion_tokens':19})

    def test_bounds_and_non_json_events_fail_closed(self):
        for body in (b'data: bad JSON\n\n',event({'error':{'message':'failed'}}),b'data: {}',
                     completed('[["chair",0,0,100,900],["chair",200,0,300,900]]')):
            result,_,_=self.run_stream(body,limit=1)
            self.assertEqual(result['status'],'invalid_response');self.assertEqual(result['detections'],[])
        with self.assertRaises(ValueError):WholeItems('array_four',100,100,4).feed(' '*65537)

    def test_rows_in_one_chunk_are_reported_in_order(self):
        result,updates,_=self.run_stream(completed('[["chair",0,0,100,900],["table",200,0,800,900]]'))
        self.assertEqual([len(r['detections']) for r in updates],[0,1,2])
        self.assertEqual(len(result['detections']),2)

    def test_worker_publishes_matching_jpeg_and_metadata(self):
        from PIL import Image
        source=io.BytesIO();Image.new('RGB',(320,180),'blue').save(source,format='JPEG');jpeg=source.getvalue()
        with tempfile.TemporaryDirectory() as tmp:
            server=Qwen3Server(tmp,512,'2b','Q8_0')
            server.opener=Opener(completed('[["chair",0,0,500,900]]'));server.url='http://127.0.0.1/fake'
            hashes=[]
            def update(record):
                publish(Path(tmp),record,jpeg)
                snapshot=json.loads((Path(tmp)/'analysis.json').read_text())
                self.assertEqual(snapshot['result']['input_sha256'],hashlib.sha256(base64.b64decode(snapshot['jpeg'])).hexdigest())
                hashes.append(snapshot['result']['input_sha256'])
            result=server.infer(jpeg,'array_four',on_update=update)
            update(result)
            self.assertEqual(len(hashes),3);self.assertEqual(len(set(hashes)),1)
            self.assertEqual(result['model'],'Qwen3-VL-2B-Instruct-Q8_0')

    def test_real_http_first_box_arrives_before_server_finishes(self):
        first_seen=threading.Event();owner=self;owner.saw_first_before_finish=False
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                owner.sent=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                self.wfile.write(delta('[["chair",0,0,100,900]'));self.wfile.flush()
                owner.saw_first_before_finish=first_seen.wait(2)
                self.wfile.write(delta(',["table",200,0,800,900]]')+delta(finish='stop')+b'data: [DONE]\n\n');self.wfile.flush()
        http=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
        updates=[]
        try:
            def update(r):
                updates.append(r)
                if len(r['detections'])==1:first_seen.set()
            result=stream_completion(urllib.request.build_opener(urllib.request.ProxyHandler({})),
                f'http://127.0.0.1:{http.server_port}/v1/chat/completions',{},'array_four',1000,1000,update)
            self.assertTrue(owner.saw_first_before_finish)
            self.assertEqual([len(r['detections']) for r in updates],[0,1,2])
            self.assertEqual(result['status'],'ok');self.assertTrue(self.sent['stream'])
        finally:first_seen.set();http.shutdown();http.server_close();thread.join(timeout=2)


if __name__=='__main__':unittest.main()
