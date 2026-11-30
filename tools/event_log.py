"""Version-one JSONL events; each process owns its own file."""
import datetime
import json
import math
from pathlib import Path
import threading
import time
import uuid

SEVERITIES = {'DEBUG', 'INFO', 'WARN', 'ERROR', 'FATAL'}
TERMINAL_OUTCOMES = {'success', 'rejected', 'error', 'timeout', 'cancelled'}
REASONS = {
    'I_REQUEST_STARTED', 'I_REQUEST_COMPLETE', 'I_CHECK_PASS', 'I_CHECK_SKIPPED',
    'I_OBSERVATION_ACCEPTED', 'I_CAPACITY_EVICT', 'I_STOP_LATCHED',
    'E_NO_INPUT', 'E_DDS_DISCOVERY', 'E_QOS_INCOMPATIBLE', 'E_SYNC_MISS',
    'E_POSE_OUT_OF_RANGE', 'E_CLOUD_LAYOUT', 'E_VLM_TIMEOUT',
    'E_VLM_UNAVAILABLE', 'E_SCHEMA_INVALID', 'E_TARGET_UNKNOWN',
    'E_EPOCH_MISMATCH', 'E_CALIBRATION_MISMATCH', 'E_DUPLICATE_REQUEST',
    'E_STALE_OBSERVATION', 'E_FREE_SPACE_CONFLICT', 'E_CAPACITY_REJECT',
    'E_INTENT_EXPIRED', 'E_CMD_EXPIRED', 'E_CLOCK_JUMP', 'E_GEOMETRY_STALE',
    'E_TF_MISSING', 'E_FRAME_MISMATCH', 'E_SHUTDOWN', 'E_TEST_FAILED',
}


def validate_event(event):
    if not isinstance(event, dict):
        raise ValueError('event must be an object')
    required = {'schema_version', 'event_id', 'run_id', 'component', 'severity',
                'reason', 'wall_time', 'monotonic_ns', 'event_stamp_ns',
                'clock_domain', 'kind', 'request_id', 'snapshot_id', 'epoch_id',
                'action_taken', 'details'}
    missing = required - event.keys()
    if missing:
        raise ValueError('missing fields: ' + ','.join(sorted(missing)))
    if type(event['schema_version']) is not int or event['schema_version'] != 1:
        raise ValueError('unsupported schema_version')
    for name in ('event_id', 'run_id', 'component', 'action_taken'):
        if not isinstance(event[name], str) or not event[name]:
            raise ValueError(f'{name} must be a nonempty string')
    if event['severity'] not in SEVERITIES or event['reason'] not in REASONS:
        raise ValueError('unknown severity/reason')
    wall = datetime.datetime.fromisoformat(event['wall_time'].replace('Z', '+00:00'))
    if wall.tzinfo is None:
        raise ValueError('wall_time must include a timezone')
    if type(event['monotonic_ns']) is not int or event['monotonic_ns'] < 0:
        raise ValueError('invalid monotonic_ns')
    stamp = event['event_stamp_ns']
    if stamp is not None and (type(stamp) is not int or stamp < 0):
        raise ValueError('invalid event_stamp_ns')
    if event['clock_domain'] not in {'wall', 'ros_system', 'ros_sim'}:
        raise ValueError('unknown clock_domain')
    if event['clock_domain'] != 'wall' and stamp is None:
        raise ValueError('ROS events need event_stamp_ns')
    for name in ('request_id', 'snapshot_id'):
        if event[name] is not None and (not isinstance(event[name], str) or not event[name]):
            raise ValueError(f'invalid {name}')
    if event['epoch_id'] is not None and (type(event['epoch_id']) is not int or event['epoch_id'] < 0):
        raise ValueError('invalid epoch_id')
    if not isinstance(event['details'], dict):
        raise ValueError('details must be an object')
    if event['kind'] not in {'diagnostic', 'observation', 'request'}:
        raise ValueError('unknown kind')
    if event['kind'] == 'request':
        if not event['request_id']:
            raise ValueError('request events need request_id')
        if event.get('phase') not in {'started', 'terminal'}:
            raise ValueError('invalid request phase')
        if event['phase'] == 'terminal':
            if event.get('outcome') not in TERMINAL_OUTCOMES:
                raise ValueError('invalid terminal outcome')
            latency = event.get('latency_ms')
            if isinstance(latency, bool) or not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
                raise ValueError('invalid terminal latency_ms')
    # Enforce finite JSON throughout details, not only in top-level fields.
    json.dumps(event, allow_nan=False)
    return event


class EventWriter:
    def __init__(self, path, run_id, component, max_bytes=10 * 1024 * 1024):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id, self.component = run_id, component
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.stream = self.path.open('a', encoding='utf-8')
        self.size = self.path.stat().st_size

    def emit(self, reason, severity='INFO', *, kind='diagnostic',
             request_id=None, snapshot_id=None, epoch_id=None,
             event_stamp_ns=None, clock_domain='wall', action_taken='record',
             details=None, phase=None, outcome=None, latency_ms=None):
        event = dict(
            schema_version=1, event_id=str(uuid.uuid4()), run_id=self.run_id,
            component=self.component, severity=severity, reason=reason,
            wall_time=datetime.datetime.now().astimezone().isoformat(),
            monotonic_ns=time.monotonic_ns(), event_stamp_ns=event_stamp_ns,
            clock_domain=clock_domain, kind=kind, request_id=request_id,
            snapshot_id=snapshot_id, epoch_id=epoch_id,
            action_taken=action_taken, details={} if details is None else details)
        if kind == 'request':
            event.update(phase=phase, outcome=outcome, latency_ms=latency_ms)
        validate_event(event)
        line = json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n'
        with self.lock:
            size = len(line.encode('utf-8'))
            if self.size + size > self.max_bytes:
                raise RuntimeError('event log size limit reached; start a new segment')
            self.stream.write(line)
            self.stream.flush()
            self.size += size
        return event

    def close(self):
        with self.lock:
            self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
