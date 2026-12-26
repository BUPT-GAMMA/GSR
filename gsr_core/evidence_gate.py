"""Label-free Evidence Gate for condition-wise semantic residual admission."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


FEATURE_SCHEMA = {
    "seed": "Dataset split seed; percentile ranking is performed within each seed.",
    "condition": "Perturbation condition name.",
    "n_train": "Number of target genes observed as training single-gene perturbations.",
    "support_fraction": "Direct support s_c = n_train / |P(c)|.",
    "graph_abspearson_topk_min": "Weakest-target coexpression support to training-single anchors.",
    "gge_anchor_cos_topk_mean": "Graph-only perturbation-space cosine similarity to training-single anchors.",
    "gsa_pert_correction_norm_min": "Weakest-target L2 norm of the translated perturbation-track correction.",
    "gsa_topk_sim_nonself_top1_mean": "Mean non-self GenePT semantic-neighbor similarity across target genes.",
}

# Strict input whitelist: any non-schema column is rejected.
ALLOWED_INPUT_COLUMNS = frozenset(FEATURE_SCHEMA.keys()) | {"genes"}

GATE_OUTPUT_COLUMNS = frozenset(
    {
        "support_deficit",
        "graph_support_q",
        "gge_local_support_q",
        "gsa_correction_q",
        "semantic_confidence_q",
        "gge_reliability",
        "gsa_reliability",
        "evidence_delta_gsa_minus_gge",
        "alpha",
    }
)
ALLOWED_MANIFEST_COLUMNS = ALLOWED_INPUT_COLUMNS | GATE_OUTPUT_COLUMNS

# Evidence Gate parameters.
WEIGHT_DIRECT_SUPPORT = 0.50
WEIGHT_COEXPR_SUPPORT = 0.25
WEIGHT_ANCHOR_SUPPORT = 0.25

WEIGHT_CORRECTION_STRENGTH = 0.55
WEIGHT_SEMANTIC_CONFIDENCE = 0.25
WEIGHT_SUPPORT_DEFICIT = 0.20

SUPPORT_PRIORS = {0: 0.55, 1: 0.40, 2: 0.30}
MARGIN_SENSITIVITY = 0.25
HIGH_EVIDENCE_OFFSET = 0.15
LOW_EVIDENCE_CAP = 0.25
ALPHA_MIN = 0.05
ALPHA_MAX = 0.85


@dataclass(frozen=True)
class EvidenceGateAudit:
    n_rows: int
    mean_alpha: float
    min_alpha: float
    max_alpha: float
    unexpected_columns_present: tuple[str, ...]


def validate_input_columns(columns: Iterable[str]) -> tuple[str, ...]:
    """Return any columns outside the strict label-free input schema."""
    return tuple(sorted(set(columns) - ALLOWED_INPUT_COLUMNS))


def pct_rank_by_seed(
    df: pd.DataFrame,
    column: str,
    *,
    ascending: bool = True,
    neutral: float = 0.5,
) -> pd.Series:
    """Convert a continuous evidence feature to [0, 1] percentile ranks within each seed."""
    if column not in df.columns:
        return pd.Series(neutral, index=df.index, dtype=float)

    x = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    out = pd.Series(neutral, index=df.index, dtype=float)
    groups = df.groupby("seed", dropna=False).groups if "seed" in df.columns else {"all": df.index}
    for _, idx in groups.items():
        vals = x.loc[idx]
        if vals.notna().sum() < 3:
            out.loc[idx] = neutral
            continue
        filled = vals.fillna(vals.median())
        out.loc[idx] = filled.rank(pct=True, ascending=ascending).astype(float)
    return out.clip(0.0, 1.0)


def base_alpha_from_support(n_train: pd.Series) -> pd.Series:
    return n_train.map(SUPPORT_PRIORS).fillna(SUPPORT_PRIORS[2]).astype(float)


def compute_evidence_gate(df: pd.DataFrame) -> pd.DataFrame:
    """Map label-free graph and semantic evidence signals to bounded alpha_c in [0.05, 0.85]."""
    required = {"condition", "n_train", "support_fraction"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Evidence Gate feature table missing required columns: {missing}")

    unexpected = validate_input_columns(df.columns)
    if unexpected:
        raise ValueError(f"Refusing to run Evidence Gate on table with non-schema columns: {unexpected}")

    out = df.copy()
    n_train = pd.to_numeric(out["n_train"], errors="coerce").fillna(2).astype(int)
    support_fraction = pd.to_numeric(out["support_fraction"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    support_deficit = 1.0 - support_fraction

    graph_q = pct_rank_by_seed(out, "graph_abspearson_topk_min", ascending=True)
    local_q = pct_rank_by_seed(out, "gge_anchor_cos_topk_mean", ascending=True)
    correction_q = pct_rank_by_seed(out, "gsa_pert_correction_norm_min", ascending=True)
    semantic_q = pct_rank_by_seed(out, "gsa_topk_sim_nonself_top1_mean", ascending=True)

    gge_reliability = (
        WEIGHT_DIRECT_SUPPORT * support_fraction
        + WEIGHT_COEXPR_SUPPORT * graph_q
        + WEIGHT_ANCHOR_SUPPORT * local_q
    )
    gge_risk = 1.0 - gge_reliability
    gsa_reliability = (
        WEIGHT_CORRECTION_STRENGTH * correction_q
        + WEIGHT_SEMANTIC_CONFIDENCE * semantic_q
        + WEIGHT_SUPPORT_DEFICIT * support_deficit
    )

    alpha = base_alpha_from_support(n_train) + MARGIN_SENSITIVITY * (gsa_reliability - gge_reliability)

    # Piecewise boundary calibration in strong-/weak-semantic regimes prior to [0.05, 0.85] clipping.
    high_evidence = (
        (correction_q >= 0.60)
        & (semantic_q >= 0.50)
        & ((support_deficit >= 0.50) | (gge_risk >= 0.45))
    )
    alpha = alpha + high_evidence.astype(float) * HIGH_EVIDENCE_OFFSET

    low_evidence = (correction_q <= 0.15) & (semantic_q <= 0.45)
    alpha = alpha.where(~low_evidence, np.minimum(alpha, LOW_EVIDENCE_CAP))
    alpha = alpha.clip(ALPHA_MIN, ALPHA_MAX)

    out["support_deficit"] = support_deficit
    out["graph_support_q"] = graph_q
    out["gge_local_support_q"] = local_q
    out["gsa_correction_q"] = correction_q
    out["semantic_confidence_q"] = semantic_q
    out["gge_reliability"] = gge_reliability
    out["gsa_reliability"] = gsa_reliability
    out["evidence_delta_gsa_minus_gge"] = gsa_reliability - gge_reliability
    out["alpha"] = alpha.astype(float)
    return out


def manifest_columns(df: pd.DataFrame) -> list[str]:
    preferred = [
        "seed",
        "condition",
        "genes",
        "n_train",
        "support_fraction",
        "support_deficit",
        "graph_abspearson_topk_min",
        "gge_anchor_cos_topk_mean",
        "gsa_pert_correction_norm_min",
        "gsa_topk_sim_nonself_top1_mean",
        "graph_support_q",
        "gge_local_support_q",
        "gsa_correction_q",
        "semantic_confidence_q",
        "gge_reliability",
        "gsa_reliability",
        "evidence_delta_gsa_minus_gge",
        "alpha",
    ]
    return [c for c in preferred if c in df.columns]


def audit_gate(gate_df: pd.DataFrame) -> EvidenceGateAudit:
    alpha = pd.to_numeric(gate_df["alpha"], errors="coerce")
    unexpected = tuple(sorted(set(gate_df.columns) - ALLOWED_MANIFEST_COLUMNS))
    return EvidenceGateAudit(
        n_rows=int(len(gate_df)),
        mean_alpha=float(alpha.mean()),
        min_alpha=float(alpha.min()),
        max_alpha=float(alpha.max()),
        unexpected_columns_present=unexpected,
    )
