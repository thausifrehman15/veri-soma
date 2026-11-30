"""Read-only sensor subscriber: rosbag first, continuous MP4 and reference pose export.

Never launches the other project's scripts or publishes movement/localization commands.
Only record explicitly records sensors; inspect discovers publishers without subscribing.
"""
import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = Path('/home/unitree/go2_slam_vlm')
CAMERA = '/go2/camera/image_raw'
TOPICS = {
    '/utlidar/imu': ('sensor_msgs/msg/Imu', True),
    '/utlidar/cloud': ('sensor_msgs/msg/PointCloud2', True),
    '/utlidar/cloud_deskewed': ('sensor_msgs/msg/PointCloud2', False),
    '/utlidar/robot_odom': ('nav_msgs/msg/Odometry', False),
    '/utlidar/robot_pose': ('geometry_msgs/msg/PoseStamped', False),
    '/lf/lowstate': ('unitree_go/msg/LowState', False),
    '/lf/sportmodestate': ('unitree_go/msg/SportModeState', False),
    '/go2/lidar/points': ('sensor_msgs/msg/PointCloud2', False),
    '/scan': ('sensor_msgs/msg/LaserScan', False),
    '/go2/odom': ('nav_msgs/msg/Odometry', True),
    '/tf': ('tf2_msgs/msg/TFMessage', True),
    '/tf_static': ('tf2_msgs/msg/TFMessage', True),
    '/map': ('nav_msgs/msg/OccupancyGrid', False),
    '/amcl_pose': ('geometry_msgs/msg/PoseWithCovarianceStamped', False),
    '/go2/aruco_detections': ('std_msgs/msg/String', False),
    '/go2/camera/camera_info': ('sensor_msgs/msg/CameraInfo', False),
    '/camera/camera_info': ('sensor_msgs/msg/CameraInfo', False),
}


def save(path, value):
    path = Path(path)
    if path.suffix != '.json' or 'bag' in path.parts:
        raise ValueError('Application JSON must never overwrite rosbag storage or metadata: ' + str(path))
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def seconds_text(ns):
    return f'{ns // 1_000_000_000}.{ns % 1_000_000_000:09d}'


def message_times(topic, index, msg, receipt):
    """Preserve header and receiver clocks separately; never invent a missing header."""
    headers = [(msg.header, getattr(msg, 'child_frame_id', ''), '')] if hasattr(msg, 'header') else []
    if topic in ('/tf', '/tf_static'):
        headers = [(t.header, t.child_frame_id, i) for i, t in enumerate(msg.transforms)]
    if not headers:
        headers = [(None, '', '')]
    return [[topic, index, receipt, stamp_ns(h.stamp) if h is not None else '',
             h.frame_id if h is not None else '', child, sub_index,
             'source_header_unverified_clock' if h is not None else 'no_source_header',
             getattr(msg, 'tick', '')] for h, child, sub_index in headers]


def inside_dataset(value):
    path = Path(value).resolve()
    if not path.is_relative_to(ROOT / 'datasets') or path == ROOT / 'datasets':
        raise ValueError('Session must be inside ' + str(ROOT / 'datasets'))
    return path


def topic_config(camera):
    result = dict(TOPICS)
    if camera not in (CAMERA, CAMERA + '/compressed', CAMERA + '/full/compressed'):
        raise ValueError('Unsupported camera topic')
    result[camera] = ('sensor_msgs/msg/CompressedImage' if camera.endswith('/compressed') else 'sensor_msgs/msg/Image', True)
    return result


def inspect(camera=CAMERA):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import ReliabilityPolicy, DurabilityPolicy
    rclpy.init(args=[])
    node = Node('vlm_dataset_inspector', enable_rosout=False)
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
        graph = dict(node.get_topic_names_and_types())
        rows, qos = [], {}
        for name, (expected, required) in topic_config(camera).items():
            pubs = node.get_publishers_info_by_topic(name)
            available = expected in graph.get(name, []) and bool(pubs)
            reliability = 'reliable' if pubs and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in pubs) else 'best_effort'
            transient = bool(pubs) and all(p.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL for p in pubs)
            rows.append({'topic': name, 'type': expected, 'required': required, 'available': available,
                         'publishers': [p.node_name for p in pubs]})
            if available:
                qos[name] = {'history': 'keep_last', 'depth': 1000 if ('imu' in name or '/lf/' in name) else 100,
                             'reliability': reliability, 'durability': 'transient_local' if transient else 'volatile'}
        return {'topics': rows, 'missing_required': [r['topic'] for r in rows if r['required'] and not r['available']],
                'qos': qos, 'ground_truth': {'available': False, 'pose_kind': 'slam_reference', 'independent': False},
                'camera_timestamp': 'bridge publish timestamp, not verified exposure time',
                'camera_calibration': 'approximate intrinsics in existing ArUco code; no verified CameraInfo',
                'message_capture_started': False}
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def snapshot(session):
    destination = session / 'source_snapshot'
    destination.mkdir()
    selected = ['README.md', 'maps/stations.yaml', 'maps/room.yaml', 'maps/lab_corridor.yaml',
                'ros2_rviz/go2_robot.urdf', 'ros2_rviz/slam_toolbox_params.yaml',
                'ros2_rviz/nav2_go2_params.yaml', 'backend/aruco_navigation.py']
    import yaml
    for name in list(selected):
        path = PROTECTED / name
        if path.is_file() and name.startswith('maps/'):
            image = (yaml.safe_load(path.read_text()) or {}).get('image')
            if image:
                image_path = (path.parent / image).resolve()
                if image_path.is_relative_to(PROTECTED) and image_path.is_file():
                    selected.append(str(image_path.relative_to(PROTECTED)))
    files = {}
    for name in dict.fromkeys(selected):
        path = (PROTECTED / name).resolve()
        if path.is_relative_to(PROTECTED) and path.is_file():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Custom telemetry schemas are needed to interpret unitree_go messages on another host.
    from ament_index_python.packages import get_package_share_directory
    try:
        package = Path(get_package_share_directory('unitree_go'))
        for folder in ('msg',):
            if (package / folder).is_dir():
                shutil.copytree(package / folder, destination / 'unitree_go' / folder)
    except LookupError:
        pass
    save(destination / 'source_hashes.json', files)
    # Keep the actual isolated recording stack distinct from the older project snapshot.
    stack = ROOT / 'runtime/dataset_sensor_stack'
    provenance = stack / 'source.json'
    if provenance.is_file():
        active = destination / 'active_sensor_stack'
        active.mkdir()
        shutil.copyfile(provenance, active / 'source.json')
        shutil.copyfile(stack / 'slam_params.yaml', active / 'slam_params.yaml')
        for name in ('go2_rviz_bridge.py', 'go2_camera_worker.py', 'go2_robot.urdf'):
            path = ROOT / 'runtime/dataset_sensor_source/ros2_rviz' / name
            shutil.copyfile(path, active / name)
    return files


def record(args):
    import fcntl
    directory = ROOT / 'runtime/dataset_monitor'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'capture.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(directory / 'status.json', {'phase': 'Preparing', 'pid': os.getpid(), 'elapsed_s': 0,
                                        'updated_unix_ns': str(time.time_ns())})
        try:
            _record(args)
        except BaseException as error:
            progress('Interrupted / failed — check recorder terminal', error=str(error))
            raise


def progress(phase, session=None, error=None):
    directory = ROOT / 'runtime/dataset_monitor'
    status_path = directory / 'status.json'
    data = json.loads(status_path.read_text()) if status_path.exists() else {}
    now = time.monotonic_ns()
    if phase == 'Recording' or data.get('phase') == 'Recording':
        if not data.get('start_monotonic_ns'):
            data['start_monotonic_ns'] = str(now)
        data['elapsed_s'] = (now - int(data['start_monotonic_ns'])) / 1e9
    if session:
        data['session'] = str(session)
        manifest_path = session / 'manifest.json'
        if manifest_path.exists():
            data['record_camera_topic'] = json.loads(manifest_path.read_text()).get('camera_topic')
        size = 0
        for bag_file in (session / 'bag').glob('*'):
            try:
                if bag_file.is_file():
                    size += bag_file.stat().st_size
                    # Only stat live storage. Never open/query a database being written.
                    # SQLite headers and contents are checked after the writer exits.
            except FileNotFoundError:
                pass
        data['bag_bytes'] = size
        data['free_gb'] = shutil.disk_usage(session).free / 1024**3
    data.update(phase=phase, pid=os.getpid(), updated_unix_ns=str(time.time_ns()), error=error)
    directory.mkdir(parents=True, exist_ok=True)
    save(status_path, data)


def bag_metadata(session):
    """Validate storage headers without repairing or rewriting any bag file."""
    import yaml
    document = yaml.safe_load((session / 'bag/metadata.yaml').read_text())
    if not isinstance(document, dict):
        raise RuntimeError('Invalid rosbag metadata: expected a mapping')
    info = document.get('rosbag2_bagfile_information')
    if not isinstance(info, dict) or 'version' not in info:
        raise RuntimeError('Invalid rosbag metadata: missing rosbag2_bagfile_information.version')
    databases = list((session / 'bag').glob('*.db3'))
    if not databases:
        raise RuntimeError('No rosbag database files found')
    for database in databases:
        with database.open('rb') as stream:
            if stream.read(16) != b'SQLite format 3\x00':
                raise RuntimeError('Invalid SQLite header: ' + str(database))
    return info


def ensure_monitor(port, camera):
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f'http://127.0.0.1:{port}/api/status'
    def state():
        try:
            with opener.open(url, timeout=1) as stream:
                data = json.load(stream)
            if data.get('service') != 'go2_dataset_monitor_v1' or data.get('camera_topic') != camera:
                raise ValueError('Monitor port is occupied or uses a different camera topic')
            return data
        except OSError:
            return None
    process = None
    data = state()
    if data is None:
        directory = ROOT / 'runtime/dataset_monitor'
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'monitor.log').open('w') as log:
            process = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'tools/dataset/monitor.py'),
                                        '--port', str(port), '--camera-topic', camera], cwd=ROOT,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
    print(f'MONITOR=http://127.0.0.1:{port}/', flush=True)
    deadline = time.monotonic() + 20
    while True:
        data = state()
        camera_state = data.get('topics', {}).get(camera, {}) if data else {}
        age = camera_state.get('age_s')
        if data and data.get('jpeg_ready') and age is not None and age < 2:
            break
        if process is not None and process.poll() is not None:
            raise RuntimeError((directory / 'monitor.log').read_text()[-2000:])
        if time.monotonic() > deadline:
            raise TimeoutError('No fresh preview frame; monitor kept open and recording was not started')
        time.sleep(.2)


def _record(args):
    import yaml
    report = inspect(args.camera_topic)
    if report['missing_required']:
        raise RuntimeError('Missing publishers: ' + ', '.join(report['missing_required']))
    if not args.no_monitor:
        ensure_monitor(args.monitor_port, CAMERA + '/compressed')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        raise ValueError('Use letters, digits, underscores or hyphens for --name')
    if args.duration < 0 or args.min_free_gb <= 0:
        raise ValueError('Duration must be nonnegative and storage reserve positive')
    parent = ROOT / 'datasets'
    parent.mkdir(exist_ok=True)
    if shutil.disk_usage(parent).free < args.min_free_gb * 1024**3:
        raise RuntimeError('Insufficient free storage before recording')
    session = parent / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ_') + args.name)
    session.mkdir(exist_ok=False)
    save(session / 'preflight.json', report)
    (session / 'qos.yaml').write_text(yaml.safe_dump(report['qos'], sort_keys=False))
    (session / 'storage.yaml').write_text(yaml.safe_dump({
        'write': {'pragmas': ['journal_mode = WAL', 'synchronous = NORMAL',
                              'busy_timeout = 5000']},
        'read': {'pragmas': ['busy_timeout = 5000']},
    }, sort_keys=False))
    source_hashes = snapshot(session)
    manifest = {'schema': 'go2_sensor_dataset_v1', 'status': 'starting', 'camera_topic': args.camera_topic,
                'start_host_unix_ns': time.time_ns(), 'start_host_monotonic_ns': time.monotonic_ns(),
                'started_utc': datetime.now(timezone.utc).isoformat(), 'duration_limit_s': args.duration,
                'required_topics': [r['topic'] for r in report['topics'] if r['required']],
                'topics': [r for r in report['topics'] if r['available']], 'ground_truth': report['ground_truth'],
                'timestamp_notes': report['camera_timestamp'], 'calibration_notes': report['camera_calibration'],
                'bag_timestamp': 'recorder system receive time; source headers preserved separately',
                'video': 'derived continuous MP4 plus timestamps.csv, no per-frame image files',
                'source_hashes': source_hashes, 'min_free_gb': args.min_free_gb}
    save(session / 'manifest.json', manifest)
    command = ['/opt/ros/humble/bin/ros2', 'bag', 'record', '-s', 'sqlite3', '-o', str(session / 'bag'),
               '--max-bag-size', str(1024**3), '--max-cache-size', str(256 * 1024**2),
               '--storage-config-file', str(session / 'storage.yaml'),
               '--qos-profile-overrides-path', str(session / 'qos.yaml'), *report['qos']]
    save(session / 'command.json', command)
    requested = {'stop': False}
    old = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        old[sig] = signal.signal(sig, lambda *unused: requested.update(stop=True))
    process = None
    reason = 'recorder_exited'
    try:
        with (session / 'recorder.log').open('w') as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        manifest['status'] = 'recording'
        save(session / 'manifest.json', manifest)
        progress('Recording', session)
        print('SESSION=' + str(session), flush=True)
        start = time.monotonic()
        next_progress = start
        while process.poll() is None:
            if time.monotonic() >= next_progress:
                progress('Recording', session)
                next_progress = time.monotonic() + 1
            if requested['stop']:
                reason = 'user_stop'
                break
            if args.duration and time.monotonic() - start >= args.duration:
                reason = 'duration_limit'
                break
            if shutil.disk_usage(session).free < args.min_free_gb * 1024**3:
                reason = 'storage_reserve_reached'
                break
            time.sleep(.2)
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
        manifest.update(status='bag_closed' if process.returncode in (0, 130, -2) else 'recorder_error',
                        recorder_exit_code=process.returncode, stop_reason=reason,
                        stop_host_unix_ns=time.time_ns(), stop_host_monotonic_ns=time.monotonic_ns(),
                        stopped_utc=datetime.now(timezone.utc).isoformat())
        manifest['source_snapshot_still_matches'] = all(
            (PROTECTED / name).is_file() and hashlib.sha256((PROTECTED / name).read_bytes()).hexdigest() == digest
            for name, digest in source_hashes.items())
        save(session / 'manifest.json', manifest)
        progress('Bag closed', session)
        if manifest['status'] == 'recorder_error':
            raise RuntimeError('Recorder failed; see recorder.log')
        bag_metadata(session)
    finally:
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=45)
        for sig, handler in old.items():
            signal.signal(sig, handler)
    # Export after recording closes; encoding cannot block live sensor acquisition.
    if not args.no_export:
        progress('Exporting MP4 and timestamps', session)
        export(session, 'derived')
    progress('Verifying recorded files', session)
    verify(session, require_video=not args.no_export)
    progress('Complete' if not args.no_export else 'Bag closed — video export pending', session)


class Video:
    """VFR MP4 uses bag receive time; retain original header and receipt times in CSV."""
    def __init__(self, destination):
        import av
        self.av = av
        self.path = destination
        self.container = None
        self.index = 0
        self.first_ns = None
        self.last_pts = -1
        self.adjustments = 0
        self.closed = False
        self.file = (destination.parent / 'timestamps.csv').open('w', newline='')
        self.csv = csv.writer(self.file)
        self.csv.writerow(['frame_index', 'header_stamp_ns', 'bag_receive_ns', 'video_pts_ns', 'frame_id', 'pts_adjusted'])

    def add(self, array, pixel_format, header_ns, receipt_ns, frame_id):
        if self.container is None:
            self.container = self.av.open(str(self.path), mode='w')
            self.stream = self.container.add_stream('libx264', rate=12)
            self.stream.width, self.stream.height = array.shape[1], array.shape[0]
            if self.stream.width % 2 or self.stream.height % 2:
                raise ValueError('MP4 requires even image dimensions; original bag is preserved')
            self.stream.pix_fmt = 'yuv420p'
            self.stream.time_base = Fraction(1, 1_000_000)
            self.stream.codec_context.time_base = self.stream.time_base
            self.stream.codec_context.max_b_frames = 0
            self.stream.options = {'preset': 'ultrafast', 'crf': '18', 'tune': 'zerolatency'}
            self.first_ns = receipt_ns
        if array.shape[1] != self.stream.width or array.shape[0] != self.stream.height:
            raise ValueError('Camera resolution changed; original messages remain in the bag')
        pts = (receipt_ns - self.first_ns) // 1000
        adjusted = pts <= self.last_pts
        if adjusted:
            pts = self.last_pts + 1
            self.adjustments += 1
        frame = self.av.VideoFrame.from_ndarray(array, format=pixel_format)
        frame.pts, frame.time_base = pts, Fraction(1, 1_000_000)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.csv.writerow([self.index, header_ns, receipt_ns, pts * 1000, frame_id, int(adjusted)])
        self.index += 1
        self.last_pts = pts

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.container:
                try:
                    for packet in self.stream.encode():
                        self.container.mux(packet)
                finally:
                    self.container.close()
        finally:
            self.file.close()


def image_array(msg, compressed):
    import numpy as np
    if compressed:
        import cv2
        array = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if array is None:
            raise ValueError('Invalid compressed image')
        return array, 'bgr24'
    if msg.encoding not in ('bgr8', 'rgb8', 'mono8'):
        raise ValueError('Unsupported camera encoding: ' + msg.encoding)
    channels = 1 if msg.encoding == 'mono8' else 3
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    array = rows[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    if channels == 1:
        array = np.repeat(array, 3, axis=2)
    return np.ascontiguousarray(array), 'rgb24' if msg.encoding == 'rgb8' else 'bgr24'


def export(session, output_name):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rclpy.duration import Duration
    from rclpy.time import Time
    from rosidl_runtime_py.utilities import get_message
    import tf2_ros
    session = inside_dataset(session)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', output_name):
        raise ValueError('Invalid derived output name')
    output = session / output_name
    output.mkdir(exist_ok=False)
    manifest = json.loads((session / 'manifest.json').read_text())
    camera = manifest['camera_topic']
    bag_info = bag_metadata(session)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(session / 'bag'), storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    classes = {name: get_message(kind) for name, kind in types.items()}
    duration = max(60, int(bag_info['duration']['nanoseconds']) // 1_000_000_000 + 30)
    buffer = tf2_ros.Buffer(cache_time=Duration(seconds=duration))
    poses, counts = [], {}
    video = Video(output / 'camera.mp4')
    imu_file = (output / 'lidar_imu.csv').open('w', newline='')
    imu = csv.writer(imu_file)
    imu.writerow(['header_stamp_ns', 'bag_receive_ns', 'frame_id', 'qx', 'qy', 'qz', 'qw', 'gx_rad_s', 'gy_rad_s', 'gz_rad_s', 'ax_m_s2', 'ay_m_s2', 'az_m_s2'])
    index_file = (output / 'message_timestamps.csv').open('w', newline='')
    time_index = csv.writer(index_file)
    time_index.writerow(['topic', 'topic_message_index', 'bag_receive_ns', 'source_header_stamp_ns',
                         'frame_id', 'child_frame_id', 'transform_index', 'header_clock_status', 'device_tick_unscaled'])
    index_rows = 0
    result = {'status': 'exporting', 'ground_truth_available': False, 'pose_kind': 'slam_reference',
              'camera_timebase': 'bag_receive_time', 'video_is_lossy_derived': True,
              'original_camera_pixels_retained_in_bag': not camera.endswith('/compressed')}
    save(output / 'export.json', result)
    next_export_status = time.monotonic() + 3
    try:
        while reader.has_next():
            name, raw, receipt = reader.read_next()
            counts[name] = counts.get(name, 0) + 1
            msg = deserialize_message(raw, classes[name])
            rows = message_times(name, counts[name] - 1, msg, receipt)
            time_index.writerows(rows)
            index_rows += len(rows)
            if name == camera:
                array, fmt = image_array(msg, camera.endswith('/compressed'))
                video.add(array, fmt, stamp_ns(msg.header.stamp), receipt, msg.header.frame_id)
            elif name in ('/tf', '/tf_static'):
                for transform in msg.transforms:
                    if name == '/tf_static':
                        buffer.set_transform_static(transform, 'recorded')
                    else:
                        buffer.set_transform(transform, 'recorded')
            elif name == '/go2/odom':
                poses.append((stamp_ns(msg.header.stamp), receipt))
            elif name == '/utlidar/imu':
                q, g, a = msg.orientation, msg.angular_velocity, msg.linear_acceleration
                imu.writerow([stamp_ns(msg.header.stamp), receipt, msg.header.frame_id,
                              q.x, q.y, q.z, q.w, g.x, g.y, g.z, a.x, a.y, a.z])
            if time.monotonic() >= next_export_status:
                result.update(video_frames=video.index, indexed_messages=sum(counts.values()),
                              timestamp_index_rows=index_rows)
                save(output / 'export.json', result)
                next_export_status = time.monotonic() + 3
        video.close()
        imu_file.close()
        index_file.close()
        reference, missing = 0, 0
        with (output / 'slam_reference.tum').open('w') as tum, (output / 'slam_reference.csv').open('w', newline='') as stream:
            rows = csv.writer(stream)
            rows.writerow(['header_stamp_ns', 'bag_receive_ns', 'frame', 'child_frame', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'status'])
            tum.write('# SLAM reference, NOT independent ground truth; timestamp tx ty tz qx qy qz qw\n')
            for stamp, receipt in poses:
                try:
                    if stamp <= 0:
                        raise ValueError('Zero source timestamp is not an exact-time reference')
                    transform = buffer.lookup_transform('map', 'base_link', Time(nanoseconds=stamp))
                    p, q = transform.transform.translation, transform.transform.rotation
                    values = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
                    tum.write(seconds_text(stamp) + ' ' + ' '.join(f'{x:.9f}' for x in values) + '\n')
                    rows.writerow([stamp, receipt, 'map', 'base_link', *values, 'ok'])
                    reference += 1
                except Exception as error:
                    rows.writerow([stamp, receipt, 'map', 'base_link', *([''] * 7), type(error).__name__])
                    missing += 1
        if not video.index:
            raise RuntimeError('No camera frames were exported')
        result.update(status='complete', topic_counts=counts, video_frames=video.index,
                      indexed_messages=sum(counts.values()), timestamp_index_rows=index_rows,
                      video_pts_adjustments=video.adjustments, slam_reference_poses=reference,
                      missing_reference_poses=missing,
                      warnings=['No independent ground truth; camera hardware synchronization/calibration unverified'] +
                               (['SLAM reference unavailable or incomplete; no odometry fallback fabricated'] if missing or not reference else []))
    except BaseException as error:
        result.update(status='failed', error=repr(error))
        try:
            video.close()
        except Exception:
            pass
        imu_file.close()
        index_file.close()
        raise
    finally:
        save(output / 'export.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def verify(session, require_video=True, output_name='derived'):
    import yaml
    session = inside_dataset(session)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', output_name):
        raise ValueError('Invalid derived output name')
    derived = session / output_name
    manifest = json.loads((session / 'manifest.json').read_text())
    metadata = bag_metadata(session)
    counts = {t['topic_metadata']['name']: t['message_count'] for t in metadata['topics_with_message_count']}
    missing = [name for name in manifest['required_topics'] if not counts.get(name)]
    report = {'required_topics_without_messages': missing, 'topic_counts': counts,
              'independent_ground_truth_available': False,
              'note': 'Nonzero counts do not prove zero DDS loss or hardware synchronization.'}
    export_path = derived / 'export.json'
    if export_path.exists():
        result = json.loads(export_path.read_text())
        report['export'] = result
        probe = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                                '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(derived / 'camera.mp4')],
                               text=True, capture_output=True, timeout=300)
        frames = int(json.loads(probe.stdout)['streams'][0]['nb_read_frames']) if probe.returncode == 0 else -1
        report['decoded_video_frames'] = frames
        report['video_matches_bag'] = frames == result.get('video_frames') == counts.get(manifest['camera_topic'])
        report['sensor_capture_complete'] = not missing and result.get('status') == 'complete' and report['video_matches_bag']
        report['reference_coverage_complete'] = result.get('slam_reference_poses', 0) > 0 and result.get('missing_reference_poses', 0) == 0
        report['complete'] = report['sensor_capture_complete'] and report['reference_coverage_complete']
    else:
        report.update(complete=False, note='Bag retained; continuous video export has not completed.')
    report['bag_has_required_topics'] = not missing
    save(session / 'verification.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if missing or (require_video and not report['complete']):
        raise RuntimeError('Dataset incomplete; see verification.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('inspect', help='Publisher/QoS discovery only; no sensor recording')
    check.add_argument('--camera-topic', default=CAMERA)
    capture = commands.add_parser('record', help='Explicitly begin recording; Ctrl+C closes bag then exports video')
    capture.add_argument('--name', default='session')
    capture.add_argument('--duration', type=float, default=60, help='Seconds, or 0 until Ctrl+C')
    capture.add_argument('--camera-topic', default=CAMERA + '/full/compressed')
    capture.add_argument('--min-free-gb', type=float, default=10)
    capture.add_argument('--no-export', action='store_true', help='Record bag now and export video later')
    capture.add_argument('--monitor-port', type=int, default=18766)
    capture.add_argument('--no-monitor', action='store_true', help='Disable automatic live monitor startup')
    view = commands.add_parser('monitor', help='Camera/status view only; never starts recording')
    view.add_argument('--port', type=int, default=18766)
    view.add_argument('--camera-topic', default=CAMERA + '/compressed', choices=(CAMERA, CAMERA + '/compressed'))
    commands.add_parser('stop-monitor', help='Stop only this project dataset monitor, not the recorder')
    convert = commands.add_parser('export')
    convert.add_argument('session', type=Path)
    convert.add_argument('--output-name', default='derived')
    validate = commands.add_parser('verify')
    validate.add_argument('session', type=Path)
    validate.add_argument('--derived-name', default='derived')
    args = parser.parse_args()
    if args.command == 'inspect':
        print(json.dumps(inspect(args.camera_topic), indent=2))
    elif args.command == 'record':
        record(args)
    elif args.command == 'export':
        progress('Exporting MP4 and timestamps', args.session)
        try:
            export(args.session, args.output_name)
        except BaseException as error:
            progress('Export interrupted / failed', args.session, error=str(error))
            raise
        progress('Video exported — verification pending', args.session)
    elif args.command == 'verify':
        verify(args.session, output_name=args.derived_name)
    elif args.command == 'monitor':
        from monitor import main as monitor_main
        monitor_main(args.port, args.camera_topic)
    elif args.command == 'stop-monitor':
        pid = int((ROOT / 'runtime/dataset_monitor/monitor.pid').read_text())
        parts = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
        monitor_script = str(ROOT / 'tools/dataset/monitor.py').encode()
        capture_script = str(Path(__file__).resolve()).encode()
        if monitor_script not in parts and not (capture_script in parts and b'monitor' in parts):
            raise RuntimeError('Saved PID is not this project dataset monitor')
        os.kill(pid, signal.SIGINT)
        print('Monitor stopped; recording process was not stopped.')


if __name__ == '__main__':
    main()
