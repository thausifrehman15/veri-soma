"""Loopback-only, read-only camera and telemetry monitor. Never starts recording."""
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / 'runtime/dataset_monitor/status.json'
SERVICE = 'go2_dataset_monitor_v1'
PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Go2 Dataset Monitor</title>
<style>body{background:#101827;color:#e5e7eb;font:16px system-ui;margin:22px}h1{font-size:25px}.panel{background:#1f2937;border-radius:12px;padding:16px;margin-bottom:16px}.grid{display:grid;grid-template-columns:2fr 1fr;gap:16px}img{width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:9px 5px;border-bottom:1px solid #374151;text-align:left}.note{color:#fbbf24}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}#phase{font-size:21px;font-weight:bold;color:#fbbf24}@media(max-width:1000px){.grid{display:block}}</style>
<h1>Go2 Dataset Monitor</h1><div class="panel"><div id="phase">Connecting...</div><p id="recording"></p><pre id="session"></pre></div>
<div class="grid"><section class="panel"><h2>Live camera</h2><img id="camera" src="/stream.mjpg"><p id="camera_status">Waiting for camera...</p><pre id="stamps"></pre></section>
<section class="panel"><h2>Sensor activity</h2><table><thead><tr><th>Source</th><th>Observed</th><th>Hz</th><th>Age</th></tr></thead><tbody id="topics"></tbody></table><pre id="errors"></pre></section></div>
<p class="note">Observed counts are monitor subscriptions, not confirmed bag writes. Original timestamps stay in the bag. Camera header time is publish time, not verified exposure time. SLAM pose is reference only, not ground truth. No robot controls.</p>
<script>async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error();const s=await r.json(),c=s.capture;
document.querySelector('#phase').textContent=c.phase;document.querySelector('#phase').style.color=c.phase==='Recording'?'#34d399':'#fbbf24';
document.querySelector('#recording').textContent='Elapsed '+(c.elapsed_s||0).toFixed(1)+' s | Bag '+((c.bag_bytes||0)/1048576).toFixed(1)+' MiB | Free '+(c.free_gb==null?'—':c.free_gb.toFixed(1))+' GiB';
document.querySelector('#session').textContent=c.session||'VIEW ONLY — no recording has been started by this page.';
let cam=s.topics[s.camera_topic]||{};let fresh=s.jpeg_ready&&cam.age_s!=null&&cam.age_s<2;
document.querySelector('#camera_status').textContent='Preview: '+s.camera_topic+' | '+(fresh?'Live':s.jpeg_ready?'STALE — waiting for a fresh camera frame':'Waiting for camera frames')+' | Bag camera: '+(c.record_camera_topic||'not recording');
document.querySelector('#camera_status').style.color=fresh?'#93c5fd':'#fbbf24';
document.querySelector('#stamps').textContent='Camera source header (ns): '+(s.camera_header_ns||'waiting')+'\nPreview receive time (ns): '+(s.camera_receive_ns||'waiting')+'\nMonitor frame age: '+(cam.age_s==null?'waiting':cam.age_s.toFixed(2)+' s');
const rows=document.querySelector('#topics');rows.replaceChildren();for(const [name,t] of Object.entries(s.topics)){const row=document.createElement('tr');for(const text of [name,String(t.count),t.hz.toFixed(1),t.age_s==null?'waiting':t.age_s.toFixed(2)+' s']){const cell=document.createElement('td');cell.textContent=text;row.appendChild(cell);}rows.appendChild(row);}
document.querySelector('#errors').textContent=[s.error,c.error].filter(Boolean).join('\n');}catch(e){document.querySelector('#phase').textContent='Monitor disconnected';}setTimeout(refresh,750)}refresh();
document.querySelector('#camera').addEventListener('error',()=>setTimeout(()=>{document.querySelector('#camera').src='/stream.mjpg?t='+Date.now()},1500));</script></html>'''


def capture_status():
    try:
        status = json.loads(STATUS.read_text())
        active = ('Preparing', 'Recording', 'Exporting MP4 and timestamps', 'Verifying recorded files')
        if status.get('phase') in active:
            try:
                arguments = (Path('/proc') / str(status['pid']) / 'cmdline').read_bytes().split(b'\0')
                if str(ROOT / 'tools/dataset/capture_dataset.py').encode() not in arguments:
                    status['phase'] = 'Inactive — check the last recorder session'
            except OSError:
                status['phase'] = 'Inactive — check the last recorder session'
        if status.get('phase') == 'Recording' and time.time_ns() - int(status['updated_unix_ns']) > 5_000_000_000:
            status['phase'] = 'Recording status stale — check recorder terminal'
        return status
    except (OSError, ValueError, KeyError):
        return {'phase': 'VIEW ONLY — not recording', 'elapsed_s': 0}


class State:
    def __init__(self, camera):
        self.camera = camera
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.stop = threading.Event()
        self.topics = {name: {'count': 0, 'times': deque(maxlen=4000)}
                       for name in (camera, '/utlidar/imu', '/utlidar/cloud', '/go2/odom')}
        self.raw = None
        self.jpeg = None
        self.jpeg_sequence = 0
        self.camera_header_ns = None
        self.camera_receive_ns = None
        self.error = None

    def received(self, name, raw=None):
        now = time.monotonic()
        with self.lock:
            topic = self.topics[name]
            topic['count'] += 1
            topic['times'].append(now)
            if raw is not None:
                self.raw = (raw, time.time_ns(), topic['count'])

    def status(self):
        now = time.monotonic()
        with self.lock:
            topics = {}
            for name, value in self.topics.items():
                points = [t for t in value['times'] if t >= now - 3]
                topics[name] = {'count': value['count'],
                                'hz': (len(points) - 1) / (points[-1] - points[0]) if len(points) > 1 and points[-1] > points[0] else 0,
                                'age_s': now - value['times'][-1] if value['times'] else None}
            return {'service': SERVICE, 'camera_topic': self.camera, 'topics': topics,
                    'jpeg_ready': self.jpeg is not None, 'camera_header_ns': self.camera_header_ns,
                    'camera_receive_ns': self.camera_receive_ns, 'error': self.error,
                    'capture': capture_status()}


def web_server(state, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *unused):
            pass

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path in ('/', '/api/status'):
                body = PAGE.encode() if path == '/' else json.dumps(state.status()).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8' if path == '/' else 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
            elif path == '/stream.mjpg':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                last = -1
                try:
                    while not state.stop.is_set():
                        with state.condition:
                            state.condition.wait_for(lambda: state.stop.is_set() or (state.jpeg is not None and state.jpeg_sequence != last), timeout=2)
                            if state.stop.is_set():
                                break
                            if state.jpeg is None or state.jpeg_sequence == last:
                                continue
                            jpeg, last = state.jpeg, state.jpeg_sequence
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                        self.wfile.flush()
                except (OSError, ConnectionError):
                    pass
            else:
                self.send_error(404)
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    return server


def main(port=18766, camera='/go2/camera/image_raw/compressed'):
    import cv2
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from capture_dataset import image_array, stamp_ns
    state = State(camera)
    server = web_server(state, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    rclpy.init(args=[])
    node = Node('vlm_dataset_monitor', enable_rosout=False)
    camera_type = get_message('sensor_msgs/msg/CompressedImage' if camera.endswith('/compressed') else 'sensor_msgs/msg/Image')
    node.create_subscription(camera_type, camera, lambda raw: state.received(camera, raw), qos_profile_sensor_data, raw=True)
    for name, kind in (('/utlidar/imu', 'sensor_msgs/msg/Imu'), ('/utlidar/cloud', 'sensor_msgs/msg/PointCloud2'), ('/go2/odom', 'nav_msgs/msg/Odometry')):
        node.create_subscription(get_message(kind), name, lambda raw, topic=name: state.received(topic), qos_profile_sensor_data, raw=True)

    def encode():
        last = None
        while not state.stop.wait(.2):
            with state.lock:
                latest = state.raw
            if latest is None or latest[2] == last:
                continue
            try:
                raw, received_ns, sequence = latest
                message = deserialize_message(raw, camera_type)
                array, fmt = image_array(message, camera.endswith('/compressed'))
                if fmt == 'rgb24':
                    array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
                if array.shape[1] > 960:
                    array = cv2.resize(array, (960, max(1, round(array.shape[0] * 960 / array.shape[1]))))
                ok, jpeg = cv2.imencode('.jpg', array, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    raise ValueError('Preview JPEG encoding failed')
                with state.condition:
                    state.jpeg, state.jpeg_sequence = jpeg.tobytes(), sequence
                    state.camera_header_ns = str(stamp_ns(message.header.stamp))
                    state.camera_receive_ns = str(received_ns)
                    state.error = None
                    state.condition.notify_all()
                last = sequence
            except Exception as error:
                with state.lock:
                    state.error = str(error)
    encoder = threading.Thread(target=encode, daemon=True)
    encoder.start()
    directory = ROOT / 'runtime/dataset_monitor'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'monitor.pid').write_text(str(os.getpid()) + '\n')
    def finish(*unused):
        state.stop.set()
        with state.condition:
            state.condition.notify_all()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, finish)
    print(f'DATASET_MONITOR=http://127.0.0.1:{server.server_port}/', flush=True)
    print('VIEW ONLY: opening this page never starts recording.', flush=True)
    try:
        while not state.stop.is_set():
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        finish()
        server.shutdown()
        server.server_close()
        encoder.join(timeout=3)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18766)
    parser.add_argument('--camera-topic', default='/go2/camera/image_raw/compressed', choices=('/go2/camera/image_raw', '/go2/camera/image_raw/compressed'))
    args = parser.parse_args()
    main(args.port, args.camera_topic)
