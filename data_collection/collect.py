#!/usr/bin/env python3
"""Go2 camera-only capture: native JPEG images, optional native MJPEG recording.

No inference or robot motion APIs. The SDK exposes host RPC times, NOT exposure
timestamps. Run from an interactive SSH terminal for s / p / q controls.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'camera_sdk'))
from go2_camera_reader import CameraError, Go2CameraReader, atomic_write


def session_path(root, session):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', session):
        raise ValueError('Session must be 1-80 letters, digits, underscores or hyphens')
    base = (root / 'data_collection' / 'dataset' / 'raw').resolve()
    path = (base / session).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_relative_to(base):
        raise ValueError('Dataset path must stay within the project')
    return path


def temperatures():
    result = {}
    for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            result[(zone / 'type').read_text().strip()] = round(
                float((zone / 'temp').read_text().strip()) / 1000, 1)
        except (OSError, ValueError):
            pass
    return result


def active_inference():
    """Only inspect process command lines; never stop another process here."""
    found = []
    for process in Path('/proc').glob('[0-9]*'):
        try:
            args = (process / 'cmdline').read_bytes().split(b'\0')
            if args and Path(os.fsdecode(args[0])).name == 'llama-server':
                found.append(int(process.name))
        except (OSError, ValueError):
            pass
    return found


@contextmanager
def camera_lock(root):
    import fcntl
    path = root / 'live_vlm' / 'camera_vlm.lock'
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Camera is in use. Stop live VLM/preview first.') from error
        yield


@contextmanager
def keyboard():
    """No Enter required on Linux SSH; always restore terminal settings."""
    if not sys.stdin.isatty():
        yield lambda: ''
        return
    import select
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield lambda: os.read(fd, 32).decode(errors='ignore') if select.select(
            [sys.stdin], [], [], 0)[0] else ''
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


class Sampler:
    def __init__(self, interval, threshold):
        self.interval, self.threshold = interval, threshold
        self.previous = None
        self.last_check = -math.inf

    def consider(self, frame, now, forced=False):
        if not forced and now - self.last_check < self.interval:
            return False, None, None
        self.last_check = now
        if self.threshold == 0:
            return True, 'manual' if forced else 'interval', None
        import cv2
        import numpy as np
        gray = cv2.imdecode(np.frombuffer(frame.jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise CameraError('Cannot decode JPEG for difference check')
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        difference = None if self.previous is None else float(
            np.abs(small.astype(np.float32) - self.previous.astype(np.float32)).mean())
        save = forced or self.previous is None or difference > self.threshold
        if save:
            self.previous = small
        return save, 'manual' if forced else 'difference', difference


class Recorder:
    def __init__(self, directory, metadata, video):
        directory.mkdir(parents=True, exist_ok=False)
        self.directory, self.stack = directory, ExitStack()
        self.frames, self.images = 0, 0
        try:
            atomic_write(directory / 'session.json', json.dumps(metadata, indent=2).encode())
            self.events = self.stack.enter_context((directory / 'frames.jsonl').open(
                'x', encoding='utf-8', buffering=1))
            # Concatenated native JPEGs: no lossy re-encoding or fictional fixed FPS.
            self.video = self.stack.enter_context((directory / 'camera.mjpg').open('xb')) if video else None
        except Exception:
            self.stack.close()
            raise

    def event(self, item):
        self.events.write(json.dumps(item) + '\n')

    def write(self, frame, now_ns, save, reason, difference):
        self.frames += 1
        record = {
            'event': 'frame', 'sequence': self.frames,
            'width': frame.width, 'height': frame.height,
            'request_start_unix_ns': frame.request_start_unix_ns,
            'response_received_unix_ns': frame.response_received_unix_ns,
            'received_monotonic_ns': now_ns,
            'request_duration_ms': frame.request_duration_ms,
            'camera_exposure_unix_ns': None,
            'timestamp_source': 'host_request_response_interval',
            'jpeg_bytes': len(frame.jpeg),
            'jpeg_sha256': hashlib.sha256(frame.jpeg).hexdigest(),
            'difference': difference, 'image': None,
        }
        if self.video:
            record['mjpeg_offset'] = self.video.tell()
            self.video.write(frame.jpeg)
        if save:
            self.images += 1
            name = f'{self.directory.name}_{self.images:05d}_{frame.response_received_unix_ns // 1000000}.jpg'
            # Never resize or re-encode the SDK's JPEG bytes.
            with (self.directory / name).open('xb') as stream:
                stream.write(frame.jpeg)
            record.update(image=name, selection_reason=reason)
            print(f'SAVED {self.images:04d} | {frame.width}x{frame.height} | {name}', flush=True)
        self.event(record)

    def close(self, status, errors, elapsed):
        try:
            self.event({'event': 'end', 'status': status, 'time_unix_ns': time.time_ns()})
        finally:
            self.stack.close()
        atomic_write(self.directory / 'RESULT.json', json.dumps({
            'status': status, 'frames': self.frames, 'images': self.images,
            'errors': errors, 'elapsed_s': round(elapsed, 3),
            'camera_exposure_timestamp_available': False,
            'movement_commands_sent': False,
        }, indent=2).encode())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True, help='Unique scene/run name, e.g. lab01_walk_01')
    parser.add_argument('--scene', default='main_lab', help='Physical scene ID used to group dataset splits')
    parser.add_argument('--notes', default='')
    parser.add_argument('--interface', default=os.getenv('VLM_CAMERA_INTERFACE', 'enP8p1s0'))
    parser.add_argument('--sdk-path', type=Path, default=Path('/home/unitree/unitree_sdk2_python'))
    parser.add_argument('--domain-id', type=int, default=0)
    parser.add_argument('--timeout', type=float, default=3)
    parser.add_argument('--fps', type=float, default=5, help='Maximum SDK request rate; actual FPS is measured')
    parser.add_argument('--interval', type=float, default=1, help='Seconds between candidate image checks')
    parser.add_argument('--diff-threshold', type=float, default=4,
                        help='Mean gray difference, 0-255; 0 saves every candidate')
    parser.add_argument('--duration', type=float, default=600, help='Wall seconds; 0 until q/Ctrl+C')
    parser.add_argument('--no-video', action='store_true', help='Only sampled JPEGs; no native MJPEG archive')
    parser.add_argument('--max-errors', type=int, default=5, help='Consecutive camera error limit')
    parser.add_argument('--stop-temperature', type=float, default=85,
                        help='Conservative collection stop threshold, degrees C; not a hardware specification')
    parser.add_argument('--min-free-gb', type=float, default=2)
    parser.add_argument('--paused', action='store_true', help='Wait for p before recording')
    args = parser.parse_args(argv)
    for name in ('fps', 'interval', 'timeout', 'stop_temperature', 'min_free_gb'):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f'{name} must be finite and positive')
    if not math.isfinite(args.duration) or args.duration < 0:
        parser.error('duration must be finite and >= 0')
    if not math.isfinite(args.diff_threshold) or not 0 <= args.diff_threshold <= 255:
        parser.error('diff-threshold must be 0-255')
    if args.max_errors < 1:
        parser.error('max-errors must be >= 1')
    if args.no_video and args.fps > 1 / args.interval:
        args.fps = 1 / args.interval  # no video preview needs no extra camera requests
    try:
        session_path(ROOT, args.session)
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None):
    args = parse_args(argv)
    if sys.platform != 'linux':
        print('Run camera collection on the Go2 Linux computer.', file=sys.stderr)
        return 2
    directory = session_path(ROOT, args.session)
    if directory.exists():
        print('Session already exists; choose a new --session. No files overwritten.', file=sys.stderr)
        return 2
    servers = active_inference()
    if servers:
        print(f'Stop VLM inference before collection. llama-server PIDs: {servers}', file=sys.stderr)
        return 2
    if args.diff_threshold:
        try:
            import cv2
            import numpy
        except ImportError:
            print('Difference filtering needs existing cv2/numpy; use --diff-threshold 0 otherwise.', file=sys.stderr)
            return 2
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    start, last_health = time.monotonic(), -math.inf
    paused, status, errors, consecutive = args.paused, 'complete', 0, 0
    recorder = None
    prior = {}
    try:
        with camera_lock(ROOT), keyboard() as keys:
            reader = Go2CameraReader(args.interface, args.domain_id, args.timeout, args.sdk_path)
            sampler = Sampler(args.interval, args.diff_threshold)
            recorder = Recorder(directory, {
                'schema_version': 1, 'session': args.session, 'scene': args.scene,
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'source': 'unitree_sdk2_video_rpc', 'sdk_file': reader.sdk_file,
                'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'camera_calibration': None, 'camera_exposure_unix_ns': None,
                'timestamp_source': 'host_request_response_interval',
                'jpeg_storage': 'native SDK bytes, no resize or re-encoding',
                'video_format': None if args.no_video else 'native JPEG concatenation with frames.jsonl byte offsets',
                'split': 'unassigned; group by physical scene, not session filename',
            }, video=not args.no_video)
            for sig in (signal.SIGINT, signal.SIGTERM):
                prior[sig] = signal.signal(sig, stop)
            start = time.monotonic()
            print(f'OUTPUT={directory}\ns=force photo | p=pause/resume all recording | q=quit', flush=True)
            print('Original SDK JPEGs preserved. Video is a native .mjpg archive, not MP4.', flush=True)
            while not stopped and (not args.duration or time.monotonic() - start < args.duration):
                cycle = time.monotonic()
                pressed = keys().lower()
                if 'q' in pressed:
                    stopped = True
                    break
                for key in pressed:
                    if key == 'p':
                        paused = not paused
                        recorder.event({'event': 'pause' if paused else 'resume', 'time_unix_ns': time.time_ns()})
                        print('PAUSED' if paused else 'RECORDING', flush=True)
                forced = 's' in pressed
                if cycle - last_health >= 5:
                    temps = temperatures()
                    free = shutil.disk_usage(directory).free / 1024**3
                    recorder.event({'event': 'health', 'time_unix_ns': time.time_ns(),
                                    'temperatures_c': temps, 'free_gb': round(free, 2)})
                    print(f'HEALTH elapsed={cycle-start:.0f}s frames={recorder.frames} photos={recorder.images}'
                          f' free={free:.1f}GiB temps={temps}', flush=True)
                    last_health = cycle
                    if free < args.min_free_gb:
                        status = 'low_disk'
                        break
                    if any(v >= args.stop_temperature for k, v in temps.items()
                           if any(word in k.lower() for word in ('cpu', 'gpu', 'soc'))):
                        status = 'temperature_stop'
                        break
                if not paused or forced:
                    try:
                        frame = reader.capture()
                        received = time.monotonic_ns()
                        if stopped:
                            break
                        save, reason, difference = sampler.consider(frame, received / 1e9, forced)
                        recorder.write(frame, received, save, reason, difference)
                        consecutive = 0
                    except CameraError as error:
                        errors += 1
                        consecutive += 1
                        recorder.event({'event': 'camera_error', 'time_unix_ns': time.time_ns(), 'error': str(error)})
                        print(f'CAMERA_ERROR {consecutive}/{args.max_errors}: {error}', file=sys.stderr, flush=True)
                        if consecutive >= args.max_errors:
                            status = 'capture_failed'
                            break
                deadline = cycle + 1 / args.fps
                while not stopped and time.monotonic() < deadline:
                    time.sleep(min(.05, max(0, deadline - time.monotonic())))
            if stopped:
                status = 'stopped'
    except (Exception, KeyboardInterrupt) as error:
        status = 'error'
        print(f'COLLECTION_ERROR: {error}', file=sys.stderr, flush=True)
    finally:
        for sig, handler in prior.items():
            signal.signal(sig, handler)
        if recorder:
            recorder.close(status, errors, time.monotonic() - start)
            print(f'FINISHED status={status} photos={recorder.images} frames={recorder.frames} output={directory}', flush=True)
    return 0 if status in ('complete', 'stopped') and recorder and recorder.frames else 1


if __name__ == '__main__':
    raise SystemExit(main())
