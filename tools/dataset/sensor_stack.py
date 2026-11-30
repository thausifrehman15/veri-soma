"""Own camera/odometry/TF and SLAM processes for recording, without robot motion."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from ros_environment import ROOT, environment


def main():
    import fcntl
    directory = ROOT / 'runtime/dataset_sensor_stack'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'stack.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Never create duplicate sensor or map-to-odom publishers.
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            try:
                args = (proc / 'cmdline').read_bytes().split(b'\0')
                if any(a.endswith(b'/go2_rviz_bridge.py') or
                       a.endswith(b'/async_slam_toolbox_node') or
                       a.endswith(b'/sync_slam_toolbox_node') or
                       a.endswith(b'/amcl') for a in args):
                    raise RuntimeError('Existing sensor/localization process: ' + proc.name)
            except OSError:
                continue
        source = ROOT / 'runtime/dataset_sensor_source'
        env = environment()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        description = (source / 'ros2_rviz/go2_robot.urdf').read_text()
        commands = [
            ['robot_state_publisher', '/opt/ros/humble/lib/robot_state_publisher/robot_state_publisher',
             '--ros-args', '-p', 'robot_description:=' + description],
            ['sensor_bridge', '/usr/bin/python3', '-u', '-B',
             str(source / 'ros2_rviz/go2_rviz_bridge.py'), '--iface', 'enP8p1s0',
             '--camera-hz', '12', '--stations-yaml', '', '--no-capture'],
            ['slam_toolbox', '/opt/ros/humble/lib/slam_toolbox/async_slam_toolbox_node',
             '--ros-args', '--params-file', str(directory / 'slam_params.yaml')],
        ]
        stop = False

        def request_stop(*unused):
            nonlocal stop
            stop = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, request_stop)
        processes = []
        logs = []
        try:
            for name, *command in commands:
                stream = (directory / (name + '.log')).open('w')
                logs.append(stream)
                child = subprocess.Popen(command, cwd=ROOT, env=env,
                                         stdin=subprocess.DEVNULL, stdout=stream,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                processes.append((name, child))
            (directory / 'processes.json').write_text(json.dumps({
                'supervisor_pid': os.getpid(),
                'children': {name: p.pid for name, p in processes},
                'motion_enabled': False, 'started_unix_ns': str(time.time_ns())}, indent=2))
            while not stop:
                for name, child in processes:
                    if child.poll() is not None:
                        raise RuntimeError(name + ' exited: ' + str(child.returncode))
                time.sleep(.25)
        finally:
            # Stop only the process groups created here, including the camera worker.
            for _, child in reversed(processes):
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGINT)
            for _, child in reversed(processes):
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=5)
            for stream in logs:
                stream.close()


if __name__ == '__main__':
    main()
