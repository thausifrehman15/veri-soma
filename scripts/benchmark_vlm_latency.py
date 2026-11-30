#!/usr/bin/env python3
"""Measure cold-start and warm steady-state Small-VLM inference latency on Jetson Orin (or remote GPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vlm.sensor_context import GeoStatus, IMUStatus, SOMA_SYSTEM_PROMPT, build_multimodal_prompt_context
from vlm.vlm_client import VLMConfig, create_vlm_client


def make_synthetic_office_frame(width: int = 640, height: int = 360) -> np.ndarray:
    """Draw a simple synthetic office scene (walls, open door, table, chair, TV) for reproducible timing."""
    img = np.full((height, width, 3), 215, dtype=np.uint8)
    cv2.rectangle(img, (0, int(height * 0.58)), (width, height), (165, 160, 155), -1)  # floor
    cv2.rectangle(img, (90, 65), (185, 225), (60, 110, 75), -1)  # door
    cv2.rectangle(img, (280, 165), (430, 245), (90, 130, 175), -1)  # table
    cv2.rectangle(img, (470, 80), (575, 145), (30, 35, 45), -1)  # tv
    return img


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark VERI-SOMA Qwen3-VL inference time")
    p.add_argument("--backend", choices=("ollama", "llama_cpp", "openai", "mock"), default="ollama")
    p.add_argument("--model", default="qwen3-vl:2b")
    p.add_argument("--url", default="http://127.0.0.1:11434")
    p.add_argument("--max-image-width", type=int, default=512)
    p.add_argument("--runs", type=int, default=3, help="Number of warm runs after initial cold-load call")
    args = p.parse_args()

    client = create_vlm_client(
        VLMConfig(
            backend=args.backend,
            model=args.model,
            base_url=args.url,
            max_image_width=args.max_image_width,
            timeout_sec=90.0,
        )
    )
    frame = make_synthetic_office_frame()
    prompt = build_multimodal_prompt_context(
        IMUStatus(),
        GeoStatus(frame="map", x=1.2, y=-0.4, yaw=0.0, sectors_m={"front": 2.4, "left": 1.5, "right": 1.8}),
    )

    print(f"Benchmarking {args.backend}:{args.model} at {args.url} (max_image_width={args.max_image_width}px)...")
    cold = client.query(frame, SOMA_SYSTEM_PROMPT, prompt, expect_json=True)
    if not cold.ok:
        print(f"FAILED on call #1 ({cold.latency_ms:.0f} ms): {cold.error}", file=sys.stderr)
        return 1
    print(f"  [Cold/Load #0] {cold.latency_ms:.1f} ms | parsed_keys={list(cold.parsed.keys())}")

    warm_ms = []
    last_parsed = cold.parsed
    for i in range(1, args.runs + 1):
        r = client.query(frame, SOMA_SYSTEM_PROMPT, prompt, expect_json=True)
        if not r.ok:
            print(f"  [Warm #{i}] FAILED: {r.error}", file=sys.stderr)
            continue
        warm_ms.append(r.latency_ms)
        last_parsed = r.parsed
        print(f"  [Warm #{i}]      {r.latency_ms:.1f} ms | summary={r.parsed.get('scene_summary', '')!r}")

    if warm_ms:
        arr = np.asarray(warm_ms, dtype=np.float64)
        print(
            f"\nSummary ({args.model} @ {args.max_image_width}px): "
            f"mean={arr.mean():.0f} ms | min={arr.min():.0f} ms | max={arr.max():.0f} ms "
            f"(~{1000.0 / arr.mean():.2f} Hz)"
        )
        print("Sample parsed JSON:", json.dumps(last_parsed, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
