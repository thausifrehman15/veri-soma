"""Pluggable Small-VLM HTTP client (Qwen3-VL CUDA llama.cpp, Ollama local Orin, OpenAI-compatible GPU, and Mock)."""

from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class VLMConfig:
    backend: str = "ollama"  # "ollama" | "llama_cpp" | "openai" | "mock"
    model: str = "qwen3-vl:2b"
    base_url: str = "http://127.0.0.1:11434"
    api_key: str = ""
    timeout_sec: float = 60.0
    max_image_width: int = 512  # Aligned with Qwen3-VL 512 image-token budget on Orin NX GPU
    jpeg_quality: int = 82
    temperature: float = 0.0
    num_ctx: int = 1024
    max_tokens: int = 160
    num_gpu: int = 99  # Force 100% GPU layer offload on Jetson Orin unified memory
    qwen3_profile: str = "scene_path"  # Compact Qwen3 grounding profile for llama_cpp backend


@dataclass
class VLMResponse:
    ok: bool
    raw_text: str
    parsed: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    backend: str = ""
    model: str = ""
    error: str = ""


def encode_image_jpeg_bytes(
    image: Union[np.ndarray, bytes, bytearray],
    max_width: int = 512,
    jpeg_quality: int = 82,
) -> Tuple[bytes, int, int]:
    """Encode BGR ndarray (or JPEG bytes) to bounded JPEG bytes and return (jpeg_bytes, width, height)."""
    if isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return raw, 640, 480
        if max_width <= 0 or bgr.shape[1] <= max_width:
            return raw, int(bgr.shape[1]), int(bgr.shape[0])
    else:
        bgr = np.asarray(image, dtype=np.uint8)

    if bgr.ndim == 3 and max_width > 0 and bgr.shape[1] > max_width:
        scale = float(max_width) / float(bgr.shape[1])
        new_h = max(1, int(round(bgr.shape[0] * scale)))
        bgr = cv2.resize(bgr, (int(max_width), new_h), interpolation=cv2.INTER_AREA)

    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise ValueError("Failed to JPEG-encode image frame for VLM")
    return buf.tobytes(), w, h


def encode_image_jpeg_b64(
    image: Union[np.ndarray, bytes, bytearray],
    max_width: int = 512,
    jpeg_quality: int = 82,
) -> str:
    """Downscale BGR ndarray (or JPEG bytes) to max_width and return base64 JPEG string."""
    jpeg_bytes, _, _ = encode_image_jpeg_bytes(image, max_width=max_width, jpeg_quality=jpeg_quality)
    return base64.b64encode(jpeg_bytes).decode("ascii")


def _extract_task_instruction(user_prompt: str) -> str:
    if not user_prompt:
        return ""
    m = re.search(r"TASK:\s*(.+)$", user_prompt.strip(), re.MULTILINE)
    return m.group(1).strip() if m else user_prompt.strip()


def convert_qwen3_detections_to_soma(
    detections: Sequence[Dict[str, Any]],
    floor_meta: Optional[Dict[str, Any]] = None,
    door_layout: Optional[Dict[str, Any]] = None,
    user_prompt: str = "",
) -> Dict[str, Any]:
    """Bridge grounded Qwen3-VL 2D detections + CPU GrabCut floor region into VERI-SOMA's cognitive JSON schema."""
    soma_objs: List[Dict[str, Any]] = []
    floor_path: Optional[Dict[str, Any]] = None
    summary_tags: List[str] = []
    counts: Counter[str] = Counter()

    for det in detections:
        lbl = str(det.get("label", "")).strip().lower()
        if lbl == "path":
            floor_path = {
                "geometry_kind": det.get("geometry_kind", "vlm_visible_floor_rectangle"),
                "region_source": det.get("region_source", det.get("source", "qwen3vl_grounding")),
                "bbox_1000": det.get("bbox_1000"),
                "bbox_normalized": det.get("bbox_normalized"),
                "polygon_1000": det.get("polygon_1000"),
                "polygon_normalized": det.get("polygon_normalized"),
                "polygon_holes_normalized": det.get("polygon_holes_normalized") or [],
                "polygon_area_fraction": det.get("polygon_area_fraction"),
                "polygon_center_uv": det.get("polygon_center_uv"),
                "position": det.get("position"),
                "passability_verified": False,
                "route_available": False,
            }
            continue

        bbox = det.get("bbox_1000") or [400, 350, 600, 750]
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        x_norm = round(max(0.0, min(1.0, (x1 + x2) / 2000.0)), 4)
        box_h_frac = max(0.08, (y2 - y1) / 1000.0)
        # Visual monocular distance prior (refined by 2D LiDAR in project_vlm_object_to_map)
        approx_dist_m = round(max(0.45, min(3.6, 0.95 / box_h_frac)), 2)

        if lbl == "door":
            state = str(det.get("door_state") or "closed").strip().lower()
            counts[f"door({state})"] += 1
        elif lbl == "person":
            state = "standing"
            counts["person"] += 1
        else:
            state = "none"
            counts[lbl] += 1

        pos = det.get("position") or {}
        horiz = str(pos.get("horizontal") or "")
        vert = str(pos.get("vertical") or "")
        dir_note = f"{horiz}, {vert}".strip(", ")

        soma_objs.append({
            "label": lbl,
            "state": state,
            "x_norm": x_norm,
            "approx_dist_m": approx_dist_m,
            "confidence": 0.88,
            "bbox_1000": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
            "bbox_normalized": det.get("bbox_normalized") or [x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0],
            "color": det.get("color"),
            "direction": horiz,
            "notes": dir_note or "qwen3vl_grounding",
        })

    for k, n in counts.items():
        summary_tags.append(f"{n}x {k}" if n > 1 else k)
    if floor_path is not None:
        area_pct = (floor_path.get("polygon_area_fraction") or 0.0) * 100.0
        summary_tags.append(f"floor path ({area_pct:.1f}%)" if area_pct > 0 else "floor path")

    has_workstation = any(o["label"] in ("table", "desk", "chair") for o in soma_objs)
    room_type = "office" if has_workstation else ("corridor" if (floor_path or counts) else "office")
    summary = (
        "Qwen3-VL grounded: " + ", ".join(summary_tags)
        if summary_tags
        else "Clear view with no foreground target boxes."
    )

    task_str = _extract_task_instruction(user_prompt)
    low_task = task_str.lower()
    action = "none"
    target_label: Optional[str] = None
    nav_match = re.search(r"(?:go to|navigate to|move to|visit)\s+(?:the\s+)?([a-z0-9_ -]+)", low_task)
    if nav_match:
        action = "navigate_landmark"
        target_label = nav_match.group(1).strip(" .?!")

    result: Dict[str, Any] = {
        "scene_summary": summary,
        "room_type": room_type,
        "confidence": 0.88 if (soma_objs or floor_path) else 0.84,
        "objects": soma_objs,
        "hazards": [],
        "action": action,
        "target_label": target_label,
        "relative_goal_m": {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0},
        "answer": summary,
    }
    if floor_path is not None:
        result["floor_path"] = floor_path
    if floor_meta is not None:
        result["floor_refinement"] = floor_meta
    if door_layout is not None:
        result["door_layout"] = door_layout
    return result


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


def extract_json_object(raw_text: str, user_prompt: str = "") -> Dict[str, Any]:
    """Extract a JSON object (or Qwen3 compact detection array) from raw model text."""
    text = (raw_text or "").strip()
    if not text:
        return {}

    candidates = [text]
    m = _FENCE_RE.search(text)
    if m:
        candidates.append(m.group(1).strip())

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list):
                from live_vlm.qwen3_door_layout import non_overlapping_doors
                from live_vlm.qwen3_fourclass import SCENE_LABELS, parse as parse_qwen3

                dets = parse_qwen3(json.dumps(obj), "scene_path", 1000, 1000, max_objects=max(5, len(obj) or 1))
                shown, door_meta = non_overlapping_doors([d for d in dets if d["label"] in SCENE_LABELS])
                return convert_qwen3_detections_to_soma(shown, door_layout=door_meta, user_prompt=user_prompt)
        except Exception:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Graceful partial-JSON recovery if a dense multi-object scene ever hits max_tokens
    sum_m = re.search(r'"scene_summary"\s*:\s*"([^"]*)"', text)
    room_m = re.search(r'"room_type"\s*:\s*"([^"]*)"', text)
    objs = []
    for om in re.finditer(r'\{[^{}]*"label"\s*:\s*"[^"]+"[^{}]*\}', text):
        try:
            objs.append(json.loads(om.group(0)))
        except json.JSONDecodeError:
            pass
    if sum_m or objs:
        return {
            "scene_summary": sum_m.group(1) if sum_m else "Office scene",
            "room_type": room_m.group(1) if room_m else "office",
            "confidence": 0.80,
            "objects": objs,
            "hazards": [],
            "action": "none",
            "answer": sum_m.group(1) if sum_m else "Parsed partial scene.",
        }
    return {"answer": text, "scene_summary": text[:200]}


class BaseVLMClient:
    def __init__(self, config: VLMConfig, post_fn: Optional[Callable[..., Any]] = None) -> None:
        self.config = config
        self._session = requests.Session()
        self._post = post_fn or self._session.post

    def query(
        self,
        image: Optional[Union[np.ndarray, bytes, bytearray]],
        system_prompt: str,
        user_prompt: str,
        expect_json: bool = True,
    ) -> VLMResponse:
        raise NotImplementedError


class LlamaCppQwen3VLMClient(BaseVLMClient):
    """Calls onboard CUDA llama.cpp (`llama-server`, Qwen3-VL-2B Q8_0 + FP16 mmproj) with GBNF compact-array grounding
    and CPU GrabCut irregular floor region refinement."""

    def query(
        self,
        image: Optional[Union[np.ndarray, bytes, bytearray]],
        system_prompt: str,
        user_prompt: str,
        expect_json: bool = True,
    ) -> VLMResponse:
        del system_prompt
        from live_vlm.qwen3_door_layout import non_overlapping_doors
        from live_vlm.qwen3_floor_region import refine_floor
        from live_vlm.qwen3_fourclass import PROFILES, SCENE_LABELS, parse as parse_qwen3, request as build_qwen3_req

        t0 = time.perf_counter()
        base = self.config.base_url.rstrip("/")
        url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")

        if image is None:
            return VLMResponse(
                ok=False,
                raw_text="",
                parsed={},
                latency_ms=0.0,
                backend="llama_cpp",
                model=self.config.model,
                error="LlamaCppQwen3VLMClient requires a camera image frame",
            )

        profile = self.config.qwen3_profile if self.config.qwen3_profile in PROFILES else "scene_path"
        max_objs = 5 if profile in ("scene_path", "scene_polygon") else 4
        max_toks = max(160, int(self.config.max_tokens or 160))

        try:
            jpeg_bytes, width, height = encode_image_jpeg_bytes(
                image,
                max_width=self.config.max_image_width,
                jpeg_quality=self.config.jpeg_quality,
            )
            b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            payload = build_qwen3_req(b64, profile, max_objects=max_objs, max_tokens=max_toks)
            payload["model"] = self.config.model or "qwen3vl-2b"

            headers = {"Content-Type": "application/json"}
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"

            resp = self._post(url, json=payload, headers=headers, timeout=self.config.timeout_sec)
            resp.raise_for_status()
            body = resp.json()
            choices = body.get("choices") or []
            choice0 = choices[0] if choices else {}
            raw = str((choice0.get("message") or {}).get("content") or "")
            finish_reason = str(choice0.get("finish_reason") or "stop")

            dets = parse_qwen3(raw, profile, width, height, finish_reason=finish_reason, max_objects=max_objs)
            shown, door_meta = non_overlapping_doors([d for d in dets if d["label"] in SCENE_LABELS])
            floor_meta = None
            if profile == "scene_path":
                shown, floor_meta = refine_floor(jpeg_bytes, shown)

            parsed = (
                convert_qwen3_detections_to_soma(shown, floor_meta=floor_meta, door_layout=door_meta, user_prompt=user_prompt)
                if expect_json
                else {"answer": raw}
            )
            return VLMResponse(
                ok=True,
                raw_text=raw,
                parsed=parsed,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                backend="llama_cpp",
                model=self.config.model,
            )
        except Exception as exc:
            return VLMResponse(
                ok=False,
                raw_text="",
                parsed={},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                backend="llama_cpp",
                model=self.config.model,
                error=str(exc),
            )


class OllamaVLMClient(BaseVLMClient):
    """Calls local or LAN Ollama (/api/chat) with Keep-Alive and capped context for Jetson Orin 16GB (default qwen3-vl:2b)."""

    def query(
        self,
        image: Optional[Union[np.ndarray, bytes, bytearray]],
        system_prompt: str,
        user_prompt: str,
        expect_json: bool = True,
    ) -> VLMResponse:
        t0 = time.perf_counter()
        url = self.config.base_url.rstrip("/") + "/api/chat"
        user_msg: Dict[str, Any] = {"role": "user", "content": user_prompt}
        if image is not None:
            user_msg["images"] = [
                encode_image_jpeg_b64(image, self.config.max_image_width, self.config.jpeg_quality)
            ]

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "stream": False,
            "keep_alive": "5m",
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
            "options": {
                "temperature": self.config.temperature,
                "num_ctx": self.config.num_ctx,
                "num_predict": max(320, int(self.config.max_tokens)),
                "num_gpu": self.config.num_gpu,
            },
        }
        # Omit Ollama's CPU-bound GBNF "format": "json" mask over Qwen3's vocab on ARM Orin;
        # SOMA_SYSTEM_PROMPT + extract_json_object() parse JSON directly.
        try:
            resp = self._post(url, json=payload, timeout=self.config.timeout_sec)
            resp.raise_for_status()
            body = resp.json()
            raw = str((body.get("message") or {}).get("content") or "")
            parsed = extract_json_object(raw, user_prompt=user_prompt) if expect_json else {"answer": raw}
            return VLMResponse(
                ok=True,
                raw_text=raw,
                parsed=parsed,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                backend="ollama",
                model=self.config.model,
            )
        except Exception as exc:
            return VLMResponse(
                ok=False,
                raw_text="",
                parsed={},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                backend="ollama",
                model=self.config.model,
                error=str(exc),
            )


class OpenAICompatVLMClient(BaseVLMClient):
    """Calls any OpenAI-compatible VLM server (vLLM, llama-server, Ollama /v1, or cloud API)."""

    def query(
        self,
        image: Optional[Union[np.ndarray, bytes, bytearray]],
        system_prompt: str,
        user_prompt: str,
        expect_json: bool = True,
    ) -> VLMResponse:
        t0 = time.perf_counter()
        base = self.config.base_url.rstrip("/")
        url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")

        content: list[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        if image is not None:
            b64 = encode_image_jpeg_b64(image, self.config.max_image_width, self.config.jpeg_quality)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": max(320, int(self.config.max_tokens)),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        if expect_json:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        try:
            resp = self._post(url, json=payload, headers=headers, timeout=self.config.timeout_sec)
            resp.raise_for_status()
            body = resp.json()
            choices = body.get("choices") or []
            raw = str((choices[0].get("message") or {}).get("content") or "") if choices else ""
            parsed = extract_json_object(raw, user_prompt=user_prompt) if expect_json else {"answer": raw}
            return VLMResponse(
                ok=True,
                raw_text=raw,
                parsed=parsed,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                backend="openai",
                model=self.config.model,
            )
        except Exception as exc:
            return VLMResponse(
                ok=False,
                raw_text="",
                parsed={},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                backend="openai",
                model=self.config.model,
                error=str(exc),
            )


class MockVLMClient(BaseVLMClient):
    """Deterministic offline VLM backend for unit tests and --mock simulation."""

    def query(
        self,
        image: Optional[Union[np.ndarray, bytes, bytearray]],
        system_prompt: str,
        user_prompt: str,
        expect_json: bool = True,
    ) -> VLMResponse:
        del image, system_prompt
        low = user_prompt.lower()
        hazards = []
        action = "none"
        target = None
        if "glass" in low:
            hazards = [{"type": "glass_barrier", "x_norm": 0.50, "approx_dist_m": 1.6, "confidence": 0.88}]
        elif "go to" in low or "navigate" in low:
            action = "navigate_landmark"
            m = re.search(r"(?:go to|navigate to)\s+(?:the\s+)?([a-z0-9_ ]+)", low)
            target = m.group(1).strip() if m else "station_1"

        payload = {
            "scene_summary": "Indoor lab corridor with clear floor and a desk on the right.",
            "confidence": 0.86,
            "objects": [
                {
                    "label": "desk",
                    "state": "none",
                    "x_norm": 0.70,
                    "approx_dist_m": 2.0,
                    "confidence": 0.85,
                    "bbox_1000": [560, 420, 840, 780],
                    "notes": "workstation desk",
                },
            ],
            "hazards": hazards,
            "action": action,
            "target_label": target,
            "relative_goal_m": {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0},
            "answer": f"Mock Qwen3-VL processed request (target={target or 'none'}, hazards={len(hazards)}).",
        }
        raw = json.dumps(payload)
        return VLMResponse(
            ok=True,
            raw_text=raw,
            parsed=payload if expect_json else {"answer": raw},
            latency_ms=2.5,
            backend="mock",
            model="mock-qwen3-vl-2b",
        )


def create_vlm_client(config: VLMConfig, post_fn: Optional[Callable[..., Any]] = None) -> BaseVLMClient:
    b = (config.backend or "ollama").strip().lower()
    if b == "mock":
        return MockVLMClient(config, post_fn=post_fn)
    if b in ("llama_cpp", "llamacpp", "qwen3_llama_cpp", "qwen3"):
        return LlamaCppQwen3VLMClient(config, post_fn=post_fn)
    if b in ("openai", "openai_compat", "vllm"):
        return OpenAICompatVLMClient(config, post_fn=post_fn)
    return OllamaVLMClient(config, post_fn=post_fn)
