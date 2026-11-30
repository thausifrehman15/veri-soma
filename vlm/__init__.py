"""VERI-SOMA: Physically Verified Somatic-Semantic Mapping & Cognitive Fusion package."""

from .vlm_client import BaseVLMClient, MockVLMClient, OllamaVLMClient, OpenAICompatVLMClient, VLMConfig, VLMResponse, create_vlm_client
from .sensor_context import (
    CrossModalDisagreementEngine,
    DisagreementResult,
    GeoStatus,
    GeometricUncertaintyMonitor,
    IMUKeyframeGate,
    IMUStabilityMonitor,
    IMUStatus,
    SOMA_SYSTEM_PROMPT,
    build_multimodal_prompt_context,
    detect_straight_pathway_from_scan,
    project_vlm_object_to_map,
    verify_and_filter_vlm_objects,
)
from .semantic_map import SemanticMapStore
from .cogfuse_model import (
    OVERSIGHT_ACTIONS,
    CogFuseWorldModel,
    CognitiveDecision,
    OversightPolicyNet,
    SafetyShield,
    SomaCognitiveEngine,
)

__all__ = [
    "BaseVLMClient",
    "CogFuseWorldModel",
    "CognitiveDecision",
    "CrossModalDisagreementEngine",
    "DisagreementResult",
    "GeoStatus",
    "GeometricUncertaintyMonitor",
    "IMUKeyframeGate",
    "IMUStabilityMonitor",
    "IMUStatus",
    "MockVLMClient",
    "OVERSIGHT_ACTIONS",
    "OllamaVLMClient",
    "OpenAICompatVLMClient",
    "OversightPolicyNet",
    "SOMA_SYSTEM_PROMPT",
    "SafetyShield",
    "SemanticMapStore",
    "SomaCognitiveEngine",
    "VLMConfig",
    "VLMResponse",
    "build_multimodal_prompt_context",
    "create_vlm_client",
    "detect_straight_pathway_from_scan",
    "project_vlm_object_to_map",
    "verify_and_filter_vlm_objects",
]
