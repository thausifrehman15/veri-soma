#!/usr/bin/env python3
"""Isolated subprocess worker pulling JPEG frames from Unitree Go2 VideoClient.

Runs outside rclpy so unitree_sdk2py's CycloneDDS domain never conflicts with ROS 2's
rmw_cyclonedds_cpp domain. Redirects stdout to stderr before SDK init so C++/Python logs
never corrupt the binary length-prefixed (>I) JPEG frame stream.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iface", default="enP8p1s0")
    parser.add_argument("--hz", type=float, default=12.0)
    args = parser.parse_args()

    # Reserve original stdout fd for binary JPEG frames; send any SDK stdout noise to stderr
    frame_fd = os.dup(1)
    os.dup2(2, 1)
    out = os.fdopen(frame_fd, "wb", buffering=0)

    # Clear inherited ROS 2 CYCLONEDDS_URI so ChannelFactoryInitialize creates its own clean config
    os.environ.pop("CYCLONEDDS_URI", None)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.video.video_client import VideoClient

    ChannelFactoryInitialize(0, args.iface)
    client = VideoClient()
    client.SetTimeout(2.0)
    client.Init()

    period = 1.0 / max(1.0, args.hz)

    while True:
        t0 = time.monotonic()
        try:
            code, data = client.GetImageSample()
            if code == 0 and data:
                payload = bytes(data)
                out.write(struct.pack(">I", len(payload)))
                out.write(payload)
                out.flush()
        except BrokenPipeError:
            return 0
        except Exception:
            pass
        dt = time.monotonic() - t0
        if dt < period:
            time.sleep(period - dt)


if __name__ == "__main__":
    raise SystemExit(main())
