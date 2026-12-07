"""TriGate-MCP public interface."""

# Core data models
from core.models import (
    DAY,
    LEVEL,
    MISSING,
    Scope,
    Context,
    Memory,
    Candidate,
    Field,
    Tool,
    Policy,
    Decision,
    text,
)

# Gate configuration
from core.config import GateConfig

# Mathematical functions and embeddings
from core.embeddings import (
    Similarity,
    sigmoid,
    weighted,
    sentence_transformer_embedder,
)

# Memory management
from memory.memory_store import MemoryStore
from memory.parameter_matcher import trusted

# Three mathematical gates
from gates import (
    InputGate,
    ForgetGate,
    OutputGate,
)

# Orchestration
from core.orchestrator import (
    TriGateEngine,
    TurnResult,
    GroundingResult,
)

__all__ = [
    "DAY",
    "LEVEL",
    "MISSING",
    "Scope",
    "Context",
    "Memory",
    "Candidate",
    "Field",
    "Tool",
    "Policy",
    "Decision",
    "text",
    "GateConfig",
    "Similarity",
    "sigmoid",
    "weighted",
    "sentence_transformer_embedder",
    "MemoryStore",
    "trusted",
    "InputGate",
    "ForgetGate",
    "OutputGate",
    "TriGateEngine",
    "TurnResult",
    "GroundingResult",
]