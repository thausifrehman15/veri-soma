"""VERI-SOMA: Physically Verified Somatic-Semantic Mapping & Cognitive Fusion package."""

from .vlm_client import (
    BaseVLMClient,
    LlamaCppQwen3VLMClient,
    MockVLMClient,
    OllamaVLMClient,
    OpenAICompatVLMClient,
    VLMConfig,
    VLMResponse,
    convert_qwen3_detections_to_soma,
    create_vlm_client,
)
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
from .semantic_map import SemanticMapStore, classify_object_persistence, fuse_lidar_vlm_occupancy_grid
from .visual_align import (
    VisualLoopClosureMonitor,
    compute_manhattan_snap_angle,
    compute_visual_similarity,
    extract_bbox_visual_descriptor,
    solve_se2_alignment,
)
try:
    from .cogfuse_model import (
        OVERSIGHT_ACTIONS,
        CogFuseWorldModel,
        CognitiveDecision,
        OversightPolicyNet,
        SafetyShield,
        SomaCognitiveEngine,
    )
except ImportError:
    OVERSIGHT_ACTIONS = ()  # type: ignore[assignment]
    CogFuseWorldModel = None  # type: ignore[assignment]
    CognitiveDecision = None  # type: ignore[assignment]
    OversightPolicyNet = None  # type: ignore[assignment]
    SafetyShield = None  # type: ignore[assignment]
    SomaCognitiveEngine = None  # type: ignore[assignment]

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
    "LlamaCppQwen3VLMClient",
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
    "VisualLoopClosureMonitor",
    "build_multimodal_prompt_context",
    "classify_object_persistence",
    "compute_manhattan_snap_angle",
    "compute_visual_similarity",
    "convert_qwen3_detections_to_soma",
    "create_vlm_client",
    "detect_straight_pathway_from_scan",
    "extract_bbox_visual_descriptor",
    "fuse_lidar_vlm_occupancy_grid",
    "project_vlm_object_to_map",
    "solve_se2_alignment",
    "verify_and_filter_vlm_objects",
]
