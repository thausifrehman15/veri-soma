#!/usr/bin/env python3
"""Interactive Human-Robot Shared Situation Awareness & Oversight CLI for SOMA-Fuse."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class SomaOperatorCLI(Node):
    def __init__(self) -> None:
        super().__init__("go2_vlm_cli")
        self.pub_cmd = self.create_publisher(String, "/go2/vlm/command", 10)
        self.pub_resp = self.create_publisher(String, "/go2/vlm/human_response", 10)
        self.last_status_event = threading.Event()
        self.latest_card = None
        self.card_pending = False

        self.create_subscription(String, "/go2/vlm/status", self._on_status, 10)
        self.create_subscription(String, "/go2/vlm/scene", self._on_scene, 10)
        self.create_subscription(String, "/go2/vlm/situation_card", self._on_card, 10)

    def _on_status(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            state = d.get("state", "")
            print(f"\n[STATUS:{state}] {d.get('message', '')}", flush=True)
            if state in ("approved", "override_resumed", "hazard_recorded", "held", "navigating", "arrived", "nav_canceled", "nav_failed"):
                self.card_pending = False
            if state in ("answered", "navigating", "arrived", "nav_failed", "nav_canceled", "goal_not_found", "awaiting_human", "vlm_error", "safety_blocked"):
                self.last_status_event.set()
        except Exception:
            print(f"\n[STATUS] {msg.data}", flush=True)

    def _on_scene(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            u = d.get("uncertainty") or {}
            mw = d.get("modality_weights") or {}
            print(
                f"\n[SCENE | {d.get('latency_ms')}ms | action={d.get('cognitive_action')}]\n"
                f"  Summary : {d.get('scene_summary')}\n"
                f"  Answer  : {d.get('answer')}\n"
                f"  Uncert  : u_imu={u.get('u_imu')}  u_geo={u.get('u_geo')}  u_sem={u.get('u_sem')}  "
                f"disagree={d.get('disagreement')} ({d.get('conflict_type')})  risk={d.get('risk_prob')}\n"
                f"  Trust w : imu={mw.get('imu')}  lidar={mw.get('lidar')}  vlm={mw.get('vlm')}",
                flush=True,
            )
        except Exception:
            pass

    def _on_card(self, msg: String) -> None:
        try:
            c = json.loads(msg.data)
            self.latest_card = c
            self.card_pending = True
            reasons = "\n    - ".join(c.get("reasons") or [])
            print(
                f"\n==================== EXPLAINABLE SITUATION CARD [{c.get('card_id')}] ====================\n"
                f"  Conflict : {c.get('conflict_type')}  |  Disagreement D={c.get('disagreement')}  |  Risk={c.get('risk_prob')}\n"
                f"  Pose     : {c.get('pose')}\n"
                f"  Evidence :\n    - {reasons}\n"
                f"  Reply    : type 'a' (approve & go), 'o' (mark safe & clear hazard), 'h' (confirm hazard & hold), or 'hold'\n"
                f"====================================================================================",
                flush=True,
            )
        except Exception:
            pass

    def send_command(self, text: str) -> None:
        self.last_status_event.clear()
        m = String()
        m.data = text
        self.pub_cmd.publish(m)

    def send_human_decision(self, decision: str, note: str = "") -> None:
        self.card_pending = False
        m = String()
        cid = self.latest_card.get("card_id", "") if self.latest_card else ""
        m.data = json.dumps({"card_id": cid, "decision": decision, "note": note})
        self.pub_resp.publish(m)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SOMA-Fuse Operator Console (Natural-Language Nav, Q&A, and Oversight)")
    p.add_argument("--ask", default="", help="Send a single spatial question and wait for answer")
    p.add_argument("--goto", default="", help="Send a single natural-language navigation target and exit")
    p.add_argument("--wait-sec", type=float, default=18.0, help="Timeout waiting for one-shot response")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = SomaOperatorCLI()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    time.sleep(0.4)

    try:
        if args.ask or args.goto:
            cmd = f"go to {args.goto}" if args.goto else args.ask
            node.send_command(cmd)
            node.last_status_event.wait(timeout=args.wait_sec)
            time.sleep(0.2)
            return 0

        print("SOMA-Fuse Interactive Console ready.")
        print("  • Type any question, goal, or multi-step mission (e.g. 'go to the home station and then find the nearest person and go near him')")
        print("  • Type 'list' to see all mapped stations/landmarks, or 'stop' to cancel active navigation")
        print("  • Respond to Situation Cards with 'a' (approve & go), 'o' (mark safe & clear), 'h' (confirm hazard), or 'hold' (':' prefix optional)")
        print("  • Type 'q' to exit.\n")
        bare_decision_map = {
            "a": "approve",
            "approve": "approve",
            "yes": "approve",
            "y": "approve",
            "ok": "approve",
            "proceed": "approve",
            "o": "override_safe",
            "override": "override_safe",
            "override_safe": "override_safe",
            "safe": "override_safe",
            "it is safe": "override_safe",
            "its safe": "override_safe",
            "h": "mark_hazard",
            "hazard": "mark_hazard",
            "mark_hazard": "mark_hazard",
            "slippery": "mark_hazard",
            "hold": "hold",
            "n": "hold",
            "no": "hold",
        }
        while True:
            try:
                raw = input("soma> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not raw or raw.lower() in ("q", "quit", "exit"):
                break
            low = raw.lower()
            if raw.startswith(":"):
                key = low[1:].strip()
                node.send_human_decision(bare_decision_map.get(key, key))
            elif node.card_pending and low in bare_decision_map:
                node.send_human_decision(bare_decision_map[low])
            else:
                node.send_command(raw)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
