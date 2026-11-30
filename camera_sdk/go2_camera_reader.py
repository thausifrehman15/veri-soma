#!/usr/bin/env python3
"""Read the Go2 front camera using the existing Unitree SDK2 Python installation.

Only the video RPC is used. Output stays within this VLM project. The SDK supplies
JPEG bytes, not an exposure timestamp; request/response times are recorded as such.
The headless reader does not import OpenCV/NumPy; SDK dependencies still apply.
Preview is optional.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True


class CameraError(RuntimeError):
    """A request failed or the camera returned an unusable image."""


def project_path(root: Path, value: Path) -> Path:
    root = root.resolve()
    target = (root / value).resolve() if not value.is_absolute() else value.resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f'Output must be a subdirectory of {root}')
    return target


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Read JPEG SOF dimensions; this is a header check, not full image decoding."""
    if len(data) < 4 or not data.startswith(b'\xff\xd8') or not data.endswith(b'\xff\xd9'):
        raise CameraError('SDK response is not a complete JPEG envelope')
    offset = 2
    sof = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    while offset < len(data):
        if data[offset] != 0xFF:
            raise CameraError('Invalid JPEG segment marker')
        while offset < len(data) and data[offset] == 0xFF:
            offset += 1
        if offset >= len(data): break
        marker = data[offset]
        offset += 1
        if marker in (0xDA, 0xD9): break
        if marker == 0x01 or 0xD0 <= marker <= 0xD8: continue
        if offset + 2 > len(data): break
        length = int.from_bytes(data[offset:offset+2], 'big')
        if length < 2 or offset + length > len(data): break
        if marker in sof:
            if length < 8: break
            height = int.from_bytes(data[offset+3:offset+5], 'big')
            width = int.from_bytes(data[offset+5:offset+7], 'big')
            if width > 0 and height > 0: return width, height
            break
        offset += length
    raise CameraError('JPEG header has no valid image dimensions')


@dataclass(frozen=True)
class CameraFrame:
    jpeg: bytes
    width: int
    height: int
    request_start_unix_ns: int
    response_received_unix_ns: int
    request_duration_ms: float


class Go2CameraReader:
    """One synchronous camera client; create one instance per process/DDS domain."""
    def __init__(self, interface: str | None = None, domain_id: int = 0,
                 timeout: float = 3.0, sdk_path: Path | None = None):
        if timeout <= 0 or not math.isfinite(timeout): raise ValueError('Timeout must be positive')
        if domain_id < 0 or domain_id > 232: raise ValueError('Invalid DDS domain id')
        if interface and interface not in {name for _, name in socket.if_nameindex()}:
            raise ValueError(f'Network interface does not exist: {interface}')
        if sdk_path is not None:
            sdk_path = sdk_path.expanduser().resolve()
            if not (sdk_path/'unitree_sdk2py').is_dir():
                raise ValueError('--sdk-path must contain the unitree_sdk2py directory')
            sys.path.insert(0, str(sdk_path))
        try:
            channel = importlib.import_module('unitree_sdk2py.core.channel')
            video = importlib.import_module('unitree_sdk2py.go2.video.video_client')
        except ImportError as error:
            raise CameraError('Existing Unitree SDK2 Python or its CycloneDDS dependency is unavailable. '
                              'Use the robot SDK Python environment and/or --sdk-path. '
                              'This script does not install or modify the SDK. Detail: '+str(error)) from error
        try:
            channel.ChannelFactoryInitialize(domain_id, interface)
            self._client = video.VideoClient()
            self._client.SetTimeout(timeout)
            self._client.Init()
        except Exception as error:
            raise CameraError('SDK video client initialization failed: '+str(error)) from error
        self.sdk_file = str(Path(video.__file__).resolve())

    def capture(self) -> CameraFrame:
        start_ns, start_monotonic = time.time_ns(), time.monotonic_ns()
        code, data = self._client.GetImageSample()
        received_ns = time.time_ns()
        duration_ms = (time.monotonic_ns()-start_monotonic)/1_000_000
        if code != 0:
            raise CameraError(f'GetImageSample failed, SDK code={code}')
        if data is None:
            raise CameraError('SDK returned an empty image')
        try: jpeg = bytes(data)
        except (TypeError, ValueError) as error:
            raise CameraError('SDK returned invalid byte data') from error
        width, height = jpeg_dimensions(jpeg)
        return CameraFrame(jpeg, width, height, start_ns, received_ns, duration_ms)


def atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temporary.open('xb') as stream: stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary.exists(): temporary.unlink()


def store_frame(directory: Path, frame: CameraFrame, sequence: int, interface: str | None,
                domain_id: int, sdk_file: str, save_all: bool = False) -> dict:
    record = {'schema_version': 1, 'event': 'frame', 'sequence': sequence,
        'source': 'unitree_sdk2_video_rpc', 'interface': interface or 'sdk_auto',
        'dds_domain_id': domain_id, 'sdk_file': sdk_file,
        'width': frame.width, 'height': frame.height, 'encoding': 'jpeg',
        'jpeg_bytes': len(frame.jpeg), 'jpeg_sha256': hashlib.sha256(frame.jpeg).hexdigest(),
        'request_start_unix_ns': frame.request_start_unix_ns,
        'response_received_unix_ns': frame.response_received_unix_ns,
        'request_duration_ms': frame.request_duration_ms,
        'camera_exposure_unix_ns': None, 'timestamp_source': 'host_request_response_interval',
        'calibration_status': 'not_assigned', 'image': str(directory/'latest.jpg')}
    if save_all:
        archive = directory/f'frame_{sequence:08d}.jpg'
        with archive.open('xb') as stream: stream.write(frame.jpeg)
        record['archived_image'] = str(archive)
    atomic_write(directory/'latest.jpg', frame.jpeg)
    atomic_write(directory/'latest.json', json.dumps(record, indent=2).encode())
    return record


def interfaces() -> list:
    try:
        info = subprocess.run(['ip','-j','address','show'], capture_output=True, text=True,
                              timeout=5, check=True)
        return [{'name': item['ifname'], 'state': item.get('operstate'),
                 'addresses': [a['local'] for a in item.get('addr_info', [])]}
                for item in json.loads(info.stdout)]
    except (OSError, ValueError, subprocess.SubprocessError):
        return [{'name': name} for _, name in socket.if_nameindex()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--interface', help='Robot-facing Linux NIC name; omitted = SDK automatic selection')
    parser.add_argument('--domain-id', type=int, default=0, help='SDK DDS domain (default 0; independent of ROS_DOMAIN_ID)')
    parser.add_argument('--sdk-path', type=Path, help='Existing SDK repository root; read only, no installation')
    parser.add_argument('--timeout', type=float, default=3.0, help='Timeout per camera RPC, seconds')
    parser.add_argument('--frames', type=int, default=1, help='Number of successful frames; 0 = continuous until Ctrl+C')
    parser.add_argument('--fps', type=float, default=2.0, help='Maximum request rate; actual camera/RPC speed may be lower')
    parser.add_argument('--max-errors', type=int, default=3, help='Exit after this many consecutive capture failures')
    parser.add_argument('--output', type=Path, help='New capture directory inside VLM (default results/go2_camera/<UTC run>)')
    parser.add_argument('--save-all', action='store_true', help='Also retain every successful frame; default keeps only latest.jpg')
    parser.add_argument('--preview', action='store_true', help='Optional OpenCV GUI; requires existing cv2/NumPy and a display')
    parser.add_argument('--list-interfaces', action='store_true', help='List NICs and exit, without starting the SDK')
    args = parser.parse_args(argv)
    if args.list_interfaces:
        print(json.dumps(interfaces(), ensure_ascii=False, indent=2)); return 0
    if args.frames < 0 or args.max_errors < 1 or not math.isfinite(args.fps) or args.fps <= 0:
        parser.error('frames >= 0, max-errors >= 1 and finite fps > 0 are required')
    project = Path(__file__).resolve().parent.parent
    run = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:6]
    try:
        directory = project_path(project, args.output or Path('results/go2_camera')/run)
        reader = Go2CameraReader(args.interface, args.domain_id, args.timeout, args.sdk_path)
    except (ValueError, CameraError, RuntimeError) as error:
        print('[CAMERA] '+str(error), file=sys.stderr); return 2
    # New run folders prevent old captures from being mistaken for current results.
    directory.mkdir(parents=True, exist_ok=False)
    preview = None
    if args.preview:
        if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
            print('[CAMERA] No GUI display; omit --preview for SSH/headless capture.', file=sys.stderr); return 2
        os.environ['OPENCV_OPENCL_CACHE_ENABLE']='0'
        try: preview=(importlib.import_module('cv2'), importlib.import_module('numpy'))
        except ImportError as error:
            print('[CAMERA] Optional preview dependency unavailable: '+str(error), file=sys.stderr); return 2
    stopped = False
    def stop(signum, _frame):
        nonlocal stopped
        stopped = True
    prior_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    successful = consecutive_errors = 0
    total_errors = 0
    latest = None
    status = 'complete'
    print('[CAMERA] SDK='+reader.sdk_file+' output='+str(directory), flush=True)
    try:
        with (directory/'events.jsonl').open('x', encoding='utf-8', buffering=1) as events:
            while not stopped and (args.frames == 0 or successful < args.frames):
                cycle = time.monotonic()
                try:
                    frame = reader.capture()
                    if stopped: break
                    if preview:
                        cv2, np = preview
                        decoded = cv2.imdecode(np.frombuffer(frame.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if decoded is None: raise CameraError('OpenCV could not decode the JPEG')
                    latest = store_frame(directory, frame, successful+1, args.interface, args.domain_id,
                                         reader.sdk_file, args.save_all)
                    successful += 1
                    consecutive_errors = 0
                    events.write(json.dumps(latest)+'\n')
                    print(f'[CAMERA] frame={successful} {frame.width}x{frame.height} RPC={frame.request_duration_ms:.1f}ms', flush=True)
                    if preview:
                        cv2.imshow('VLM Go2 front camera', decoded)
                        if cv2.waitKey(1) & 0xFF in (27, ord('q')): stopped = True
                except CameraError as error:
                    consecutive_errors += 1
                    total_errors += 1
                    events.write(json.dumps({'event':'capture_error','time_unix_ns':time.time_ns(),'error':str(error)})+'\n')
                    print('[CAMERA] '+str(error), file=sys.stderr, flush=True)
                    if consecutive_errors >= args.max_errors:
                        status = 'capture_failed'; break
                if args.frames and successful >= args.frames: break
                delay = max(0, 1/args.fps-(time.monotonic()-cycle))
                while delay > 0 and not stopped:
                    chunk=min(delay, 0.1); time.sleep(chunk); delay-=chunk
    except Exception as error:
        status = 'error'
        print('[CAMERA] '+repr(error), file=sys.stderr, flush=True)
    finally:
        for sig, handler in prior_handlers.items(): signal.signal(sig, handler)
        if preview: preview[0].destroyAllWindows()
    if stopped and status == 'complete': status = 'stopped'
    success = status == 'complete' and successful > 0 and (not args.frames or successful == args.frames)
    result = {'success':success,'status':status,'frames':successful,'capture_errors':total_errors,
              'output_directory':str(directory),'latest_frame':latest,
              'camera_exposure_timestamp_available':False,'movement_commands_sent':False}
    atomic_write(directory/'RESULT.json', json.dumps(result, indent=2).encode())
    print('RESULT_JSON='+json.dumps(result), flush=True)
    return 0 if success or (status == 'stopped' and successful > 0) else 1


if __name__ == '__main__':
    raise SystemExit(main())
