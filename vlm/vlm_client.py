"""Pluggable Small-VLM HTTP client (Ollama local Orin, OpenAI-compatible remote GPU, and offline Mock)."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import re
import time
from typing import Any, Callable, Dict, Optional, Union

import cv2
import numpy as np
import requests


@dataclass
class VLMConfig:
    backend: str = "ollama"  # "ollama" | "openai" | "mock"
    model: str = "qwen2.5vl:3b"
    base_url: str = "http://127.0.0.1:11434"
    api_key: str = ""
    timeout_sec: float = 60.0
    max_image_width: int = 392  # 14x28 patch-aligned: 2x sharper object detail on Orin GPU
    jpeg_quality: int = 78
    temperature: float = 0.1
    num_ctx: int = 1024
    max_tokens: int = 380
    num_gpu: int = 99  # Force 100% GPU layer offload on Jetson Orin unified memory


@dataclass
class VLMResponse:
    ok: bool
    raw_text: str
    parsed: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    backend: str = ""
    model: str = ""
    error: str = ""


def encode_image_jpeg_b64(
    image: Union[np.ndarray, bytes, bytearray],
    max_width: int = 512,
    jpeg_quality: int = 75,
) -> str:
    """Downscale BGR ndarray (or JPEG bytes) to max_width and return base64 JPEG string."""
    if isinstance(image, (bytes, bytearray)):
        arr = np.frombuffer(image, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return base64.b64encode(bytes(image)).decode("ascii")
    else:
        bgr = np.asarray(image, dtype=np.uint8)

    if bgr.ndim == 3 and max_width > 0 and bgr.shape[1] > max_width:
        scale = float(max_width) / float(bgr.shape[1])
        new_h = max(1, int(round(bgr.shape[0] * scale)))
        bgr = cv2.resize(bgr, (int(max_width), new_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise ValueError("Failed to JPEG-encode image frame for VLM")
    return base64.b64encode(buf.tobytes()).decode("ascii")


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract a JSON object from raw model text, tolerating markdown fences or leading prose."""
    text = (raw_text or "").strip()
    if not text:
        return {}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    m = _FENCE_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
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


class OllamaVLMClient(BaseVLMClient):
    """Calls local or LAN Ollama (/api/chat) with Keep-Alive and capped context for Jetson Orin 16GB."""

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
                "num_predict": self.config.max_tokens,
                "num_gpu": self.config.num_gpu,
            },
        }
        # shortcut: omit Ollama's CPU-bound GBNF "format": "json" mask over Qwen's 152k vocab (5-10x faster on ARM Orin);
        # SOMA_SYSTEM_PROMPT + extract_json_object() parse JSON directly. Re-enable only on desktop x86 GPUs if needed.
        try:
            resp = self._post(url, json=payload, timeout=self.config.timeout_sec)
            resp.raise_for_status()
            body = resp.json()
            raw = str((body.get("message") or {}).get("content") or "")
            parsed = extract_json_object(raw) if expect_json else {"answer": raw}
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
            "max_tokens": self.config.max_tokens,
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
            parsed = extract_json_object(raw) if expect_json else {"answer": raw}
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
                {"label": "desk", "x_norm": 0.70, "approx_dist_m": 2.0, "confidence": 0.85, "notes": "workstation desk"},
            ],
            "hazards": hazards,
            "action": action,
            "target_label": target,
            "relative_goal_m": {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0},
            "answer": f"Mock VLM processed request (target={target or 'none'}, hazards={len(hazards)}).",
        }
        raw = json.dumps(payload)
        return VLMResponse(
            ok=True,
            raw_text=raw,
            parsed=payload if expect_json else {"answer": raw},
            latency_ms=2.5,
            backend="mock",
            model="mock-soma-vlm",
        )


def create_vlm_client(config: VLMConfig, post_fn: Optional[Callable[..., Any]] = None) -> BaseVLMClient:
    b = (config.backend or "ollama").strip().lower()
    if b == "mock":
        return MockVLMClient(config, post_fn=post_fn)
    if b in ("openai", "openai_compat", "vllm"):
        return OpenAICompatVLMClient(config, post_fn=post_fn)
    return OllamaVLMClient(config, post_fn=post_fn)
