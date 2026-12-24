"""Adaptive Freehand (FreeAdapt) harness for local Ignis and Basalt inference."""

from freeadapt.ctx import ContextGuardError, ContextManager, estimate_tokens, validate_messages
from freeadapt.engine import (
    ChatTurnResult,
    EngineCapabilities,
    KvRoomError,
    LocalEngineClient,
    ReasoningNormalizer,
    UpstreamBusyError,
    sanitize_chat_payload,
)
from freeadapt.optimize import Candidate, EvalTask, GEPAOptimizer, MetaReflector, ParetoPool
from freeadapt.overlays import HookEngine, IngressRouter, Overlay, load_overlay
from freeadapt.runner import FreeAdaptRunner, RunConfig, RunResult
from freeadapt.sandbox import BwrapBashSandbox, ExecResult

__all__ = [
    "BwrapBashSandbox",
    "Candidate",
    "ChatTurnResult",
    "ContextGuardError",
    "ContextManager",
    "EngineCapabilities",
    "EvalTask",
    "ExecResult",
    "FreeAdaptRunner",
    "GEPAOptimizer",
    "HookEngine",
    "IngressRouter",
    "KvRoomError",
    "LocalEngineClient",
    "MetaReflector",
    "Overlay",
    "ParetoPool",
    "ReasoningNormalizer",
    "RunConfig",
    "RunResult",
    "UpstreamBusyError",
    "estimate_tokens",
    "load_overlay",
    "sanitize_chat_payload",
    "validate_messages",
]
