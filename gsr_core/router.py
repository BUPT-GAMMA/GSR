"""Unified response-space residual routing and label-free evidence extraction for GSR.

Supports both:
  1. Direct in-memory routing immediately after training GGE and GSA (zero redundant disk I/O).
  2. Offline route-only execution from previously exported Systema CSVs and routing snapshots.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import DEFAULT_GGE_METHOD, DEFAULT_GSA_METHOD, DEFAULT_GSR_METHOD
from .data import perturbation_genes, resolve_dataset
from .evidence_gate import (
    FEATURE_SCHEMA,
    EvidenceGateAudit,
    audit_gate,
    compute_evidence_gate,
    manifest_columns,
    validate_input_columns,
)
from .systema_io import (
    as_path,
    post_gt_path,
    post_pred_path,
    resolve_split_h5ad_path,
    run_systema_evaluate_one,
    write_json,
    write_post_csvs,
)

EPS = 1e-8
SNAPSHOT_SUBDIR = "routing_snapshots"
META_COLS = ("condition", "n_train")


@dataclass
class RoutingSnapshot:
    """Label-free perturbation-track representations used by the Evidence Gate."""

    seed: int
    method: str
    gene_list: list[str]
    pert_names: list[str]
    train_single_genes: list[str]
    pert_track_final: np.ndarray | None
    gsa_pert_correction: np.ndarray | None = None
    gsa_topk_sim: np.ndarray | None = None
    pert_track_raw: np.ndarray | None = None
    pert_track_pre_gnn: np.ndarray | None = None
    g2v_gene_coverage_mask: np.ndarray | None = None
    g2v_pert_coverage_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.pert_index = {g: i for i, g in enumerate(self.pert_names)}
        self.gene_index = {g: i for i, g in enumerate(self.gene_list)}


@dataclass
class BranchOutput:
    """In-memory prediction centroids and label-free snapshot for one response path."""

    method_name: str
    seed: int
    pred_df: pd.DataFrame
    gt_df: pd.DataFrame
    snapshot: RoutingSnapshot


@dataclass
class RouteResult:
    """Outputs of Evidence-Gated semantic residual routing for one seed."""

    method_name: str
    seed: int
    pred_df: pd.DataFrame
    gt_df: pd.DataFrame
    manifest_df: pd.DataFrame
    audit: EvidenceGateAudit
    pred_path: Path | None = None
    gt_path: Path | None = None
    manifest_path: Path | None = None


def snapshot_path(results_dir: str | Path, method_name: str, seed: int) -> Path:
    return as_path(results_dir) / SNAPSHOT_SUBDIR / f"{method_name}_seed{seed}.pt"


def manifest_path(results_dir: str | Path, dataset: str, seed: int, method_name: str) -> Path:
    return as_path(results_dir) / f"{dataset}_{seed}_{method_name}_routing_manifest.csv"


def _clean_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        arr = value.detach().cpu().float().numpy()
    else:
        arr = np.asarray(value, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _mask_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().bool().numpy()
    return np.asarray(value, dtype=bool)


def extract_routing_snapshot(gears_model: Any, method_name: str, seed: int) -> RoutingSnapshot:
    """Extract label-free perturbation-track representations from a trained response path."""
    model = gears_model.best_model
    train_single = sorted(
        {
            genes[0]
            for condition in getattr(gears_model, "set2conditions", {}).get("train", []) or []
            if len(genes := perturbation_genes(condition)) == 1
        }
    )

    with torch.no_grad():
        was_training = model.training
        model.eval()

        pert_raw = model.pert_emb.weight
        pert_pre_gnn = pert_raw.clone()
        pert_correction = None
        semantic_topk_sim = None

        if getattr(model, "g2v_translator", None) is not None:
            pert_correction = model.g2v_translator(model.g2v_pert_static.weight)
            pert_pre_gnn = pert_pre_gnn + pert_correction
            query = F.normalize(model.g2v_pert_static.weight, p=2, dim=-1, eps=1e-8)
            keys = F.normalize(model.g2v_gene_static.weight, p=2, dim=-1, eps=1e-8)
            similarity = query @ keys.T
            topk = min(int(model.args.get("retrieval_topk", 5)), similarity.shape[1])
            if topk > 0:
                semantic_topk_sim = torch.topk(similarity, k=topk, dim=-1).values

        if getattr(model, "G_sim_rewired", None) is not None:
            pert_graph, pert_weight = model.G_sim_rewired, model.G_sim_rewired_weight
        else:
            pert_graph, pert_weight = model.G_sim, model.G_sim_weight

        pert_final = pert_pre_gnn
        for idx, layer in enumerate(model.sim_layers):
            pert_final = layer(pert_final, pert_graph, pert_weight)
            if idx < len(model.sim_layers) - 1:
                pert_final = pert_final.relu()

        snapshot = RoutingSnapshot(
            seed=int(seed),
            method=method_name,
            gene_list=list(gears_model.gene_list),
            pert_names=list(gears_model.pert_list),
            train_single_genes=train_single,
            pert_track_final=_clean_array(pert_final),
            gsa_pert_correction=_clean_array(pert_correction),
            gsa_topk_sim=_clean_array(semantic_topk_sim),
            pert_track_raw=_clean_array(pert_raw),
            pert_track_pre_gnn=_clean_array(pert_pre_gnn),
            g2v_gene_coverage_mask=_mask_array(model.args.get("g2v_gene_coverage_mask")),
            g2v_pert_coverage_mask=_mask_array(model.args.get("g2v_pert_coverage_mask")),
        )
        if was_training:
            model.train()
    return snapshot


def save_routing_snapshot(snapshot: RoutingSnapshot, results_dir: str | Path) -> Path:
    path = snapshot_path(results_dir, snapshot.method, snapshot.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "snapshot_version": "gsr_v1",
        "method": snapshot.method,
        "seed": int(snapshot.seed),
        "pert_track_raw": snapshot.pert_track_raw,
        "pert_track_pre_gnn": snapshot.pert_track_pre_gnn,
        "pert_track_final": snapshot.pert_track_final,
        "gsa_pert_correction": snapshot.gsa_pert_correction,
        "gsa_topk_sim": snapshot.gsa_topk_sim,
        "pert_names": snapshot.pert_names,
        "gene_list": snapshot.gene_list,
        "train_single_genes": snapshot.train_single_genes,
        "g2v_gene_coverage_mask": snapshot.g2v_gene_coverage_mask,
        "g2v_pert_coverage_mask": snapshot.g2v_pert_coverage_mask,
    }
    torch.save(payload, path)
    print(f"[GSR:snapshot] Saved label-free routing snapshot -> {path}")
    return path


def load_routing_snapshot(path: Path) -> RoutingSnapshot:
    if not path.exists():
        raise FileNotFoundError(f"Routing snapshot not found: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return RoutingSnapshot(
        seed=int(obj["seed"]),
        method=str(obj["method"]),
        gene_list=list(obj["gene_list"]),
        pert_names=list(obj["pert_names"]),
        train_single_genes=list(obj.get("train_single_genes", [])),
        pert_track_final=_clean_array(obj.get("pert_track_final")),
        gsa_pert_correction=_clean_array(obj.get("gsa_pert_correction")),
        gsa_topk_sim=_clean_array(obj.get("gsa_topk_sim")),
        pert_track_raw=_clean_array(obj.get("pert_track_raw")),
        pert_track_pre_gnn=_clean_array(obj.get("pert_track_pre_gnn")),
        g2v_gene_coverage_mask=_mask_array(obj.get("g2v_gene_coverage_mask")),
        g2v_pert_coverage_mask=_mask_array(obj.get("g2v_pert_coverage_mask")),
    )


def load_branch_output(
    *,
    systema_results_dir: str | Path,
    internal_results_dir: str | Path,
    dataset: str,
    seed: int,
    method_name: str,
) -> BranchOutput:
    pred_file = post_pred_path(systema_results_dir, dataset, seed, method_name)
    gt_file = post_gt_path(systema_results_dir, dataset, seed, method_name)
    snap_file = snapshot_path(internal_results_dir, method_name, seed)
    missing = [str(p) for p in (pred_file, gt_file, snap_file) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing exported branch artifacts:\n" + "\n".join(f"  - {m}" for m in missing))
    snap = load_routing_snapshot(snap_file)
    if snap.seed != int(seed):
        raise ValueError(f"Snapshot seed mismatch for {method_name}: expected {seed}, got {snap.seed}")
    return BranchOutput(
        method_name=method_name,
        seed=int(seed),
        pred_df=pd.read_csv(pred_file),
        gt_df=pd.read_csv(gt_file),
        snapshot=snap,
    )


def _cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    b = np.nan_to_num(np.asarray(b, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = (a @ b.T) / np.maximum(a_norm * b_norm.T, EPS)
    return np.nan_to_num(out, nan=np.nan, posinf=np.nan, neginf=np.nan)


def _train_anchor_topk_mean(snapshot: RoutingSnapshot, condition: str, k: int = 8) -> float:
    matrix = snapshot.pert_track_final
    if matrix is None:
        return float("nan")
    cond_idx = [snapshot.pert_index[g] for g in perturbation_genes(condition) if g in snapshot.pert_index]
    train_idx = [snapshot.pert_index[g] for g in snapshot.train_single_genes if g in snapshot.pert_index]
    if not cond_idx or not train_idx:
        return float("nan")
    cond_vec = np.asarray(matrix[cond_idx], dtype=np.float64).mean(axis=0, keepdims=True)
    sims = _cosine_matrix(cond_vec, np.asarray(matrix[train_idx], dtype=np.float64)).ravel()
    kk = min(k, len(sims))
    return float(np.nanmean(np.sort(sims)[-kk:]))


def _correction_norm_min(snapshot: RoutingSnapshot, condition: str) -> float:
    matrix = snapshot.gsa_pert_correction
    if matrix is None:
        return float("nan")
    vals = [
        float(np.linalg.norm(np.asarray(matrix[snapshot.pert_index[g]], dtype=np.float64)))
        for g in perturbation_genes(condition)
        if g in snapshot.pert_index
    ]
    return float(np.nanmin(vals)) if vals else float("nan")


def _nonself_topk_sim_mean(snapshot: RoutingSnapshot, condition: str) -> float:
    matrix = snapshot.gsa_topk_sim
    if matrix is None:
        return float("nan")
    vals = []
    for g in perturbation_genes(condition):
        if g not in snapshot.pert_index:
            continue
        sims = np.asarray(matrix[snapshot.pert_index[g]], dtype=np.float64)
        sims = sims[np.isfinite(sims) & (sims < 0.999)]
        if sims.size > 0:
            vals.append(float(np.max(sims)))
    return float(np.mean(vals)) if vals else float("nan")


def build_graph_support(
    adata: Any,
    condition_genes_all: set[str],
    train_single_genes: list[str],
    *,
    topk: int = 5,
) -> dict[str, float]:
    """Compute per-gene top-k training-split coexpression support to training-single anchors."""
    gene_names = (
        [str(x) for x in adata.var["gene_name"].values]
        if "gene_name" in adata.var
        else [str(x) for x in adata.var_names]
    )
    gene_to_idx: dict[str, int] = {}
    for i, g in enumerate(gene_names):
        gene_to_idx.setdefault(g, i)

    target_genes = sorted(set(condition_genes_all) | set(train_single_genes))
    present = [g for g in target_genes if g in gene_to_idx]
    train_present = [g for g in train_single_genes if g in gene_to_idx]
    if not present or not train_present:
        return {}

    if "split" not in adata.obs.columns:
        raise ValueError("Computing graph coexpression support requires adata.obs['split'].")
    row_idx = np.where(adata.obs["split"].astype(str).values == "train")[0]
    if row_idx.size == 0:
        raise ValueError("No cells with adata.obs['split'] == 'train' found.")

    cols_all = [gene_to_idx[g] for g in present]
    raw = adata.X[row_idx[:, None], cols_all]
    x = np.nan_to_num(raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw), nan=0.0, posinf=0.0, neginf=0.0)
    x = x.astype(np.float64, copy=False)
    x -= x.mean(axis=0, keepdims=True)
    x /= np.maximum(x.std(axis=0, keepdims=True), EPS)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    local_index = {g: i for i, g in enumerate(present)}
    train_cols = np.asarray([local_index[g] for g in train_present], dtype=int)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        corr = (x.T @ x[:, train_cols]) / max(x.shape[0] - 1, 1)
    corr = np.clip(np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)

    out: dict[str, float] = {}
    for gene in present:
        vals = np.abs(corr[local_index[gene]])
        if gene in train_present:
            vals = np.delete(vals, train_present.index(gene))
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            out[gene] = float("nan")
        else:
            kk = min(topk, vals.size)
            out[gene] = float(np.mean(np.sort(vals)[-kk:]))
    return out


def _align_branch_frames(gge_df: pd.DataFrame, gsa_df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    for col in META_COLS:
        if col not in gge_df.columns or col not in gsa_df.columns:
            raise ValueError(f"{label} frames must start with columns {META_COLS}.")
    if list(gge_df.columns) != list(gsa_df.columns):
        raise ValueError(f"GGE and GSA {label} columns differ.")
    if gge_df["condition"].duplicated().any() or gsa_df["condition"].duplicated().any():
        raise ValueError(f"Duplicate condition rows detected in {label} frames.")
    gge_i = gge_df.set_index("condition", drop=False)
    gsa_i = gsa_df.set_index("condition", drop=False)
    if set(gge_i.index) != set(gsa_i.index):
        raise ValueError(f"GGE and GSA {label} condition sets differ.")
    order = list(gge_i.index)
    return gge_i.loc[order].reset_index(drop=True), gsa_i.loc[order].reset_index(drop=True)


def extract_evidence_features(
    *,
    gge: BranchOutput,
    gsa: BranchOutput,
    adata: Any,
    knn: int = 8,
    graph_topk: int = 5,
) -> pd.DataFrame:
    """Assemble the label-free per-condition evidence table from GGE & GSA outputs."""
    if adata is None:
        raise ValueError("Training-split AnnData (adata) is required to compute graph coexpression support.")
    pred_gge, _ = _align_branch_frames(gge.pred_df, gsa.pred_df, "prediction")
    conditions = pred_gge["condition"].astype(str).tolist()
    n_trains = pred_gge["n_train"].astype(int).tolist()

    gene_set = {g for cond in conditions for g in perturbation_genes(cond)}
    graph_support = build_graph_support(adata, gene_set, gge.snapshot.train_single_genes, topk=graph_topk)

    rows = []
    for condition, n_train in zip(conditions, n_trains):
        genes = perturbation_genes(condition)
        support_fraction = n_train / max(len(genes), 1)
        coexpr_vals = [float(graph_support[g]) for g in genes if g in graph_support and np.isfinite(graph_support[g])]
        graph_min = float(np.min(coexpr_vals)) if coexpr_vals else float("nan")
        rows.append(
            {
                "seed": int(gge.seed),
                "condition": condition,
                "genes": ";".join(genes),
                "n_train": int(n_train),
                "support_fraction": support_fraction,
                "graph_abspearson_topk_min": graph_min,
                "gge_anchor_cos_topk_mean": _train_anchor_topk_mean(gge.snapshot, condition, knn),
                "gsa_pert_correction_norm_min": _correction_norm_min(gsa.snapshot, condition),
                "gsa_topk_sim_nonself_top1_mean": _nonself_topk_sim_mean(gsa.snapshot, condition),
            }
        )

    df = pd.DataFrame(rows)
    unexpected = validate_input_columns(df.columns)
    if unexpected:
        raise ValueError(f"Label-free feature table contains non-schema columns: {unexpected}")
    return df


def route_in_memory(
    *,
    gge: BranchOutput,
    gsa: BranchOutput,
    adata: Any,
    routed_method: str | None = None,
    dataset_name: str | None = None,
    results_dir: str | Path | None = None,
    knn: int = 8,
    graph_topk: int = 5,
) -> RouteResult:
    """Compute alpha_c via the label-free Evidence Gate and fuse responses in memory:

        mu_GSR = mu_base + alpha_c * (mu_sem - mu_base).
    """
    method_name = routed_method or DEFAULT_GSR_METHOD
    pred_gge, pred_gsa = _align_branch_frames(gge.pred_df, gsa.pred_df, "prediction")
    gt_gge, _ = _align_branch_frames(gge.gt_df, gsa.gt_df, "ground-truth")

    feature_df = extract_evidence_features(
        gge=BranchOutput(gge.method_name, gge.seed, pred_gge, gt_gge, gge.snapshot),
        gsa=BranchOutput(gsa.method_name, gsa.seed, pred_gsa, gt_gge, gsa.snapshot),
        adata=adata,
        knn=knn,
        graph_topk=graph_topk,
    )
    gate_df = compute_evidence_gate(feature_df)
    audit = audit_gate(gate_df)
    if audit.unexpected_columns_present:
        raise ValueError(f"Gate manifest contains non-schema columns: {audit.unexpected_columns_present}")

    alpha = gate_df["alpha"].to_numpy(dtype=np.float64).reshape(-1, 1)
    gge_vals = pred_gge.iloc[:, 2:].to_numpy(dtype=np.float64)
    gsa_vals = pred_gsa.iloc[:, 2:].to_numpy(dtype=np.float64)
    routed_vals = gge_vals + alpha * (gsa_vals - gge_vals)

    routed_pred = pred_gge.copy()
    routed_pred.iloc[:, 2:] = routed_vals
    routed_gt = gt_gge.copy()
    manifest_df = gate_df[manifest_columns(gate_df)].copy()

    pred_out = gt_out = manifest_out = None
    if results_dir is not None and dataset_name is not None:
        pred_out, gt_out = write_post_csvs(routed_pred, routed_gt, results_dir, dataset_name, gge.seed, method_name)
        manifest_out = manifest_path(results_dir, dataset_name, gge.seed, method_name)
        manifest_df.to_csv(manifest_out, index=False)
        meta_out = as_path(results_dir) / f"{dataset_name}_{gge.seed}_{method_name}_routing_meta.json"
        write_json(
            meta_out,
            {
                "model": "GSR",
                "dataset": dataset_name,
                "seed": int(gge.seed),
                "gge_method": gge.method_name,
                "gsa_method": gsa.method_name,
                "gsr_method": method_name,
                "formula": "mu_GSR = mu_base + alpha_c * (mu_sem - mu_base)",
                "audit": asdict(audit),
                "feature_schema": FEATURE_SCHEMA,
                "outputs": {
                    "post_pred": str(pred_out),
                    "post_gt": str(gt_out),
                    "routing_manifest": str(manifest_out),
                },
            },
        )
        print(
            f"[GSR:route] {method_name} (seed={gge.seed}): "
            f"alpha mean/min/max = {audit.mean_alpha:.4f}/{audit.min_alpha:.4f}/{audit.max_alpha:.4f} "
            f"-> {pred_out}"
        )

    return RouteResult(
        method_name=method_name,
        seed=int(gge.seed),
        pred_df=routed_pred,
        gt_df=routed_gt,
        manifest_df=manifest_df,
        audit=audit,
        pred_path=pred_out,
        gt_path=gt_out,
        manifest_path=manifest_out,
    )


def route_from_exports(
    *,
    dataset: str,
    seed: int,
    systema_results_dir: str | Path,
    internal_results_dir: str | Path,
    systema_data_dir: str | Path | None = None,
    adata: Any | None = None,
    gge_method: str = DEFAULT_GGE_METHOD,
    gsa_method: str = DEFAULT_GSA_METHOD,
    routed_method: str | None = None,
    knn: int = 8,
    graph_topk: int = 5,
    systema_root: str | None = None,
    systema_eval_script: str | None = None,
    systema_eval_output_dir: str | None = None,
    strict_systema_eval: bool = False,
    run_systema_eval: bool = True,
) -> RouteResult:
    """Offline route-only entry point operating on already-exported GGE/GSA artifacts."""
    spec = resolve_dataset(dataset)
    systema_dataset = spec.systema_name

    gge = load_branch_output(
        systema_results_dir=systema_results_dir,
        internal_results_dir=internal_results_dir,
        dataset=systema_dataset,
        seed=seed,
        method_name=gge_method,
    )
    gsa = load_branch_output(
        systema_results_dir=systema_results_dir,
        internal_results_dir=internal_results_dir,
        dataset=systema_dataset,
        seed=seed,
        method_name=gsa_method,
    )

    if adata is None:
        if systema_data_dir is None:
            raise ValueError(
                "Offline --route_only requires --systema_data_dir (or pass adata in memory) "
                "to compute training-split coexpression support."
            )
        import anndata as ad

        adata = ad.read_h5ad(resolve_split_h5ad_path(systema_data_dir, dataset, seed))

    result = route_in_memory(
        gge=gge,
        gsa=gsa,
        adata=adata,
        routed_method=routed_method,
        dataset_name=systema_dataset,
        results_dir=systema_results_dir,
        knn=knn,
        graph_topk=graph_topk,
    )

    if run_systema_eval:
        run_systema_evaluate_one(
            dataset_name=systema_dataset,
            method_name=result.method_name,
            seed=seed,
            results_dir=str(as_path(systema_results_dir)),
            output_dir=systema_eval_output_dir,
            data_dir=str(as_path(systema_data_dir)) if systema_data_dir else None,
            systema_root=systema_root,
            eval_script=systema_eval_script,
            strict=strict_systema_eval,
            adata=adata,
            pred_df=result.pred_df,
            gt_df=result.gt_df,
        )
    return result
