#!/usr/bin/env python3
"""Isolated subprocess worker forwarding velocity commands to Unitree Go2 SportClient.

Runs outside rclpy so unitree_sdk2py's CycloneDDS domain never conflicts with ROS 2's
rmw_cyclonedds_cpp domain. Reads JSON lines {"vx": float, "vy": float, "vyaw": float}
from stdin and invokes SportClient.Move / StopMove with a 0.5s deadman timeout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import select
import sys
import time


def apply_go2_trot_deadband(
    vx: float,
    vy: float,
    vyaw: float,
    min_vx: float = 0.22,
    min_vy: float = 0.22,
    min_inplace_vyaw: float = 0.45,
) -> tuple[float, float, float]:
    """Lift non-zero teleop/nav commands above Unitree Go2 SportClient standing-to-trot deadbands."""
    if abs(vx) < 0.02 and abs(vy) < 0.02 and abs(vyaw) < 0.02:
        return 0.0, 0.0, 0.0
    if 0.02 <= abs(vx) < min_vx:
        vx = math.copysign(min_vx, vx)
    if 0.02 <= abs(vy) < min_vy:
        vy = math.copysign(min_vy, vy)
    # Pure in-place rotation needs >= 0.45 rad/s on Go2 to break standing lock; while walking, smaller yaw works smoothly
    if abs(vx) < 0.02 and abs(vy) < 0.02 and 0.02 <= abs(vyaw) < min_inplace_vyaw:
        vyaw = math.copysign(min_inplace_vyaw, vyaw)
    return vx, vy, vyaw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iface", default="enP8p1s0")
    parser.add_argument("--max-vx", type=float, default=0.85)
    parser.add_argument("--max-vy", type=float, default=0.38)
    parser.add_argument("--max-vyaw", type=float, default=1.25)
    parser.add_argument("--deadman-sec", type=float, default=1.15)
    args = parser.parse_args()

    os.environ.pop("CYCLONEDDS_URI", None)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.sport.sport_client import SportClient

    ChannelFactoryInitialize(0, args.iface)
    client = SportClient()
    client.SetTimeout(5.0)
    client.Init()

    # 1. Disable Unitree's onboard obstacles_avoid override if active so ROS 2 / Foxglove /cmd_vel has authority
    oa_client = None
    oa_was_enabled = False
    try:
        from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import ObstaclesAvoidClient

        oa_client = ObstaclesAvoidClient()
        oa_client.SetTimeout(2.0)
        oa_client.Init()
        code_oa, enabled = oa_client.SwitchGet()
        if code_oa == 0 and enabled:
            oa_was_enabled = True
            oa_client.SwitchSet(False)
            print("[go2_motion_worker] Disabled onboard ObstaclesAvoid lock so /cmd_vel can drive Go2.", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"[go2_motion_worker] ObstaclesAvoid check skipped ({exc}).", file=sys.stderr, flush=True)

    # 2. Optional VuiClient for automatic front LED headlight in dark hallways (SetBrightness 0..10)
    vui_client = None
    try:
        from unitree_sdk2py.go2.vui.vui_client import VuiClient

        vui_client = VuiClient()
        vui_client.SetTimeout(2.0)
        vui_client.Init()
        print("[go2_motion_worker] VuiClient ready (front LED headlight control enabled).", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"[go2_motion_worker] VuiClient headlight skipped ({exc}).", file=sys.stderr, flush=True)

    # 3. Transition standing Go2 from joint-lock StandUp (mode 6) into active BalanceStand (mode 1)
    try:
        rc_bs = client.BalanceStand()
        print(f"[go2_motion_worker] SportClient.BalanceStand() -> code={rc_bs} (ready for /cmd_vel).", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"[go2_motion_worker] BalanceStand warning: {exc}", file=sys.stderr, flush=True)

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
                    if "led" in data:
                        if vui_client is not None:
                            lvl = max(0, min(10, int(data["led"])))
                            vui_client.SetBrightness(lvl)
                        if "vx" not in data and "vy" not in data and "vyaw" not in data:
                            continue
                    vx = clamp(data.get("vx", 0.0), args.max_vx)
                    vy = clamp(data.get("vy", 0.0), args.max_vy)
                    vyaw = clamp(data.get("vyaw", 0.0), args.max_vyaw)
                    vx, vy, vyaw = apply_go2_trot_deadband(vx, vy, vyaw)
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
        if vui_client is not None:
            try:
                vui_client.SetBrightness(0)
            except Exception:
                pass
        if oa_client is not None and oa_was_enabled:
            try:
                oa_client.SwitchSet(True)
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
