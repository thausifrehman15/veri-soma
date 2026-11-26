#!/usr/bin/env python3
"""Isolated subprocess worker forwarding velocity commands to Unitree Go2 SportClient.

Runs outside rclpy so unitree_sdk2py's CycloneDDS domain never conflicts with ROS 2's
rmw_cyclonedds_cpp domain. Reads JSON lines {"vx": float, "vy": float, "vyaw": float}
from stdin and invokes SportClient.Move / StopMove with a 0.5s deadman timeout.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iface", default="enP8p1s0")
    parser.add_argument("--max-vx", type=float, default=0.85)
    parser.add_argument("--max-vy", type=float, default=0.38)
    parser.add_argument("--max-vyaw", type=float, default=1.25)
    parser.add_argument("--deadman-sec", type=float, default=0.6)
    args = parser.parse_args()

    os.environ.pop("CYCLONEDDS_URI", None)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.sport.sport_client import SportClient

    ChannelFactoryInitialize(0, args.iface)
    client = SportClient()
    client.SetTimeout(5.0)
    client.Init()

    last_cmd_time = 0.0
    moving = False

    def clamp(val: float, lim: float) -> float:
        return max(-lim, min(lim, float(val)))

    try:
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], 0.1)
            if ready:
                line = sys.stdin.readline()
                if not line:
                    break
                try:
                    data = json.loads(line)
                    vx = clamp(data.get("vx", 0.0), args.max_vx)
                    vy = clamp(data.get("vy", 0.0), args.max_vy)
                    vyaw = clamp(data.get("vyaw", 0.0), args.max_vyaw)
                    if abs(vx) < 0.01 and abs(vy) < 0.01 and abs(vyaw) < 0.01:
                        client.StopMove()
                        moving = False
                    else:
                        client.Move(vx, vy, vyaw)
                        moving = True
                    last_cmd_time = time.monotonic()
                except Exception:
                    pass
            elif moving and (time.monotonic() - last_cmd_time) > args.deadman_sec:
                client.StopMove()
                moving = False
    except KeyboardInterrupt:
        pass
    finally:
        try:
            client.StopMove()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
