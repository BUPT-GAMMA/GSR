"""Core modules for Graph-grounded Semantic Routing (GSR)."""

from .config import (
    DEFAULT_GGE_METHOD,
    DEFAULT_GSA_METHOD,
    DEFAULT_GSR_METHOD,
    ExpertPreset,
    GGE_PRESET,
    GSA_PRESET,
    RunConfig,
    SystemaConfig,
)
from .evidence_gate import (
    ALLOWED_INPUT_COLUMNS,
    FEATURE_SCHEMA,
    EvidenceGateAudit,
    audit_gate,
    compute_evidence_gate,
    manifest_columns,
    validate_input_columns,
)
from .router import (
    BranchOutput,
    RouteResult,
    RoutingSnapshot,
    route_from_exports,
    route_in_memory,
    snapshot_path,
)
from .structural_priors import compute_gene_topo_pe, compute_pert_rewired_graph
from .systema_io import evaluate_systema

__all__ = [
    "ALLOWED_INPUT_COLUMNS",
    "BranchOutput",
    "DEFAULT_GGE_METHOD",
    "DEFAULT_GSA_METHOD",
    "DEFAULT_GSR_METHOD",
    "EvidenceGateAudit",
    "ExpertPreset",
    "FEATURE_SCHEMA",
    "GGE_PRESET",
    "GSA_PRESET",
    "RouteResult",
    "RoutingSnapshot",
    "RunConfig",
    "SystemaConfig",
    "audit_gate",
    "compute_evidence_gate",
    "compute_gene_topo_pe",
    "compute_pert_rewired_graph",
    "evaluate_systema",
    "manifest_columns",
    "route_from_exports",
    "route_in_memory",
    "snapshot_path",
    "validate_input_columns",
]
