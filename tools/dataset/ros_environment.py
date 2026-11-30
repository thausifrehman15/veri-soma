"""Reuse the running bridge's ROS environment without executing its project code."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
KEYS = {'AMENT_PREFIX_PATH', 'PYTHONPATH', 'LD_LIBRARY_PATH', 'ROS_DOMAIN_ID',
        'ROS_LOCALHOST_ONLY', 'RMW_IMPLEMENTATION', 'CYCLONEDDS_URI', 'ROS_DISTRO'}


def environment():
    env = dict(os.environ)
    found = False
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / 'cmdline').read_bytes().split(b'\0')
            # Locate the running bridge even when its checkout has moved.
            # Read only its process environment; never execute its project code.
            if not any(arg.startswith(b'/home/unitree/') and
                       arg.endswith(b'/ros2_rviz/go2_rviz_bridge.py') for arg in args):
                continue
            for key in KEYS:
                env.pop(key, None)
            for entry in (proc / 'environ').read_bytes().split(b'\0'):
                if b'=' in entry:
                    key, value = entry.split(b'=', 1)
                    if key.decode() in KEYS:
                        env[key.decode()] = value.decode()
            found = True
            break
        except OSError:
            continue
    if not found:
        command = 'source /opt/ros/humble/setup.bash; '
        overlay = Path('/home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash')
        if overlay.is_file():
            command += 'source ' + str(overlay) + '; '
        result = subprocess.check_output(['bash', '--noprofile', '--norc', '-c', command + 'env -0'], cwd=ROOT)
        for item in result.split(b'\0'):
            if b'=' in item:
                key, value = item.split(b'=', 1)
                if key.decode() in KEYS:
                    env[key.decode()] = value.decode()
        # Native Go2 DDS remains reachable when the optional bridge is stopped.
        env.setdefault('RMW_IMPLEMENTATION', 'rmw_cyclonedds_cpp')
        env.setdefault('CYCLONEDDS_URI', '<CycloneDDS><Domain><General><Interfaces>'
                       '<NetworkInterface name="enP8p1s0" priority="default" multicast="default"/>'
                       '</Interfaces></General></Domain></CycloneDDS>')
    env['PATH'] = '/opt/ros/humble/bin:' + env.get('PATH', '')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['ROS2CLI_NO_DAEMON'] = '1'
    env['ROS_LOG_DIR'] = str(ROOT / 'runtime/dataset_logs')
    Path(env['ROS_LOG_DIR']).mkdir(parents=True, exist_ok=True)
    return env


if __name__ == '__main__':
    target = ROOT / 'tools/dataset/capture_dataset.py'
    os.chdir(ROOT)
    os.execve('/usr/bin/python3', ['/usr/bin/python3', '-B', str(target), *sys.argv[1:]], environment())
