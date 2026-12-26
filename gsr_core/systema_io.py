"""Systema tabular export and built-in perturbation-centered evaluation."""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr

from .data import resolve_dataset


def as_path(path: str | os.PathLike) -> Path:
    return Path(path).expanduser().resolve()


def post_pred_path(results_dir: str | os.PathLike, dataset: str, seed: int, method: str) -> Path:
    return as_path(results_dir) / f"{dataset}_{seed}_{method}_post-pred.csv"


def post_gt_path(results_dir: str | os.PathLike, dataset: str, seed: int, method: str) -> Path:
    return as_path(results_dir) / f"{dataset}_{seed}_{method}_post-gt.csv"


def eval_path(output_dir: str | os.PathLike, dataset: str, method: str, seed: int) -> Path:
    return as_path(output_dir) / f"{dataset}_{method}_seed{seed}.csv"


def existing_post_csvs(results_dir: str | os.PathLike, dataset: str, seed: int, method: str) -> bool:
    return post_pred_path(results_dir, dataset, seed, method).exists() and post_gt_path(
        results_dir, dataset, seed, method
    ).exists()


def resolve_split_h5ad_path(data_dir: str | os.PathLike, dataset: str, seed: int) -> Path:
    """Locate a Systema split h5ad file (containing adata.obs['split']) under data_dir."""
    root = as_path(data_dir)
    spec = resolve_dataset(dataset)
    stem = spec.h5ad_stem or spec.systema_name.lower()
    folder = spec.h5ad_dir or stem
    candidates = [
        root / folder / f"{stem}_{seed}.h5ad",
        root / stem / f"{stem}_{seed}.h5ad",
        root / f"{stem}_{seed}.h5ad",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Split h5ad not found for dataset={dataset}, seed={seed}. Tried:\n"
        + "\n".join(f"  - {p}" for p in candidates)
    )


def build_post_frames(test_res: dict, pert_data) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate cell-level predictions into condition centroids in Systema tabular layout."""
    pred = test_res["pred"]
    truth = test_res["truth"]
    pert_cat = np.array(test_res["pert_cat"])
    gene_names = [str(g) for g in pert_data.adata.var["gene_name"].values]
    train_conds = set(pert_data.set2conditions.get("train", []))

    if pred.shape != truth.shape:
        raise ValueError(f"pred shape {pred.shape} != truth shape {truth.shape}")
    if pred.shape[1] != len(gene_names):
        raise ValueError(f"pred genes {pred.shape[1]} != gene names {len(gene_names)}")
    if len(pert_cat) != pred.shape[0]:
        raise ValueError(f"pert_cat len {len(pert_cat)} != pred rows {pred.shape[0]}")
    if np.isnan(pred).any() or np.isnan(truth).any():
        raise ValueError("NaN detected in Systema export arrays")

    rows_pred, rows_gt, conds, n_trains = [], [], [], []
    for cond in sorted(set(pert_cat)):
        if cond == "ctrl":
            continue
        mask = pert_cat == cond
        genes = [g for g in str(cond).split("+") if g != "ctrl"]
        n_train = sum(1 for g in genes if f"{g}+ctrl" in train_conds or f"ctrl+{g}" in train_conds)
        rows_pred.append(pred[mask].mean(axis=0))
        rows_gt.append(truth[mask].mean(axis=0))
        conds.append(str(cond))
        n_trains.append(int(n_train))

    pred_df = pd.DataFrame(rows_pred, columns=gene_names)
    gt_df = pd.DataFrame(rows_gt, columns=gene_names)
    pred_df.insert(0, "n_train", n_trains)
    pred_df.insert(0, "condition", conds)
    gt_df.insert(0, "n_train", n_trains)
    gt_df.insert(0, "condition", conds)
    return pred_df, gt_df


def write_post_csvs(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    results_dir: str | os.PathLike,
    dataset_name: str,
    seed: int,
    method_name: str,
) -> tuple[Path, Path]:
    outdir = as_path(results_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    pred_path = post_pred_path(outdir, dataset_name, seed, method_name)
    gt_path = post_gt_path(outdir, dataset_name, seed, method_name)
    pred_df.to_csv(pred_path, index=False)
    gt_df.to_csv(gt_path, index=False)
    return pred_path, gt_path


def export_systema_post_csv(test_res, pert_data, dataset_name: str, method_name: str, seed: int, results_dir: str):
    pred_df, gt_df = build_post_frames(test_res, pert_data)
    pred_path, gt_path = write_post_csvs(pred_df, gt_df, results_dir, dataset_name, seed, method_name)
    print(f"[SystemaExport] {method_name}: {len(pred_df)} conditions -> {pred_path}")
    return pred_path, gt_path


def _row_mean_1d(matrix: Any) -> np.ndarray:
    """Compute column-wise mean as a 1-D float64 vector for both sparse and dense matrices."""
    return np.asarray(matrix.mean(axis=0), dtype=np.float64).reshape(-1)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2 or np.std(x) <= 0.0 or np.std(y) <= 0.0:
        return float("nan")
    return float(pearsonr(x, y)[0])


def _jaccard_similarity(left: np.ndarray, right: np.ndarray) -> float:
    set1 = set(np.asarray(left).tolist())
    set2 = set(np.asarray(right).tolist())
    union = len(set1 | set2)
    return float(len(set1 & set2) / union) if union > 0 else float("nan")


def _control_mask(obs: pd.DataFrame) -> np.ndarray:
    if "control" in obs.columns:
        return pd.to_numeric(obs["control"], errors="coerce").fillna(0).astype(int).to_numpy() == 1
    return obs["condition"].astype(str).to_numpy() == "ctrl"


def _average_of_perturbation_centroids(pert_adata: Any) -> np.ndarray:
    """Unweighted mean across per-condition training perturbation centroids (Systema allpert reference)."""
    cond_series = pert_adata.obs["condition"].astype(str).to_numpy()
    unique_conds = pd.unique(cond_series)
    if len(unique_conds) == 0:
        raise ValueError("No perturbed training conditions found when computing Systema allpert reference.")
    centroids = [_row_mean_1d(pert_adata.X[cond_series == cond]) for cond in unique_conds]
    return np.mean(np.stack(centroids, axis=0), axis=0)


def _compute_centroid_accuracies(
    adata: Any,
    pred_df: pd.DataFrame,
    conditions: list[str],
    pred_matrix: np.ndarray,
) -> dict[str, float]:
    """Compute Systema centroid accuracy over single-gene perturbations (non-duplicate gene symbols)."""
    cond_vals = adata.obs["condition"].astype(str).to_numpy()
    unique_conds = [c for c in pd.unique(cond_vals) if c != "ctrl"]
    single_perts = [c for c in unique_conds if "+" in c and "ctrl" in c.split("+")]
    if not single_perts:
        return {}

    gene_names = (
        [str(g) for g in adata.var["gene_name"].values]
        if "gene_name" in adata.var.columns
        else [str(g) for g in adata.var_names]
    )
    counts = Counter(gene_names)
    keep_idx = np.asarray([i for i, g in enumerate(gene_names) if counts[g] == 1], dtype=int)
    if keep_idx.size == 0:
        return {}
    non_dup_genes = [gene_names[i] for i in keep_idx]

    gt_rows = np.stack([_row_mean_1d(adata.X[cond_vals == cond])[keep_idx] for cond in single_perts], axis=0)
    single_genes = [c.split("+")[0] if c.split("+")[1] == "ctrl" else c.split("+")[1] for c in single_perts]
    gt_all_df = pd.DataFrame(gt_rows, index=single_genes, columns=non_dup_genes)
    gt_all_df = gt_all_df.groupby(level=0).mean()
    gt_all_df = gt_all_df.loc[:, ~gt_all_df.isna().any(axis=0)]
    if gt_all_df.shape[0] <= 1 or gt_all_df.shape[1] == 0:
        return {}

    pred_gene_names = [str(g) for g in pred_df.columns[2:]]
    pred_gene_to_idx: dict[str, int] = {}
    for i, g in enumerate(pred_gene_names):
        if counts.get(g, 1) == 1 and g not in pred_gene_to_idx:
            pred_gene_to_idx[g] = i

    shared_genes = [g for g in gt_all_df.columns if g in pred_gene_to_idx]
    if not shared_genes:
        return {}
    pred_col_idxs = np.asarray([pred_gene_to_idx[g] for g in shared_genes], dtype=int)
    gt_sub = gt_all_df[shared_genes]
    gt_index_set = set(gt_sub.index)

    agg_genes: list[str] = []
    agg_rows: list[np.ndarray] = []
    for row_i, cond in enumerate(conditions):
        parts = [p for p in str(cond).split("+") if p]
        if "ctrl" not in parts:
            continue
        non_ctrl = [p for p in parts if p != "ctrl"]
        if len(non_ctrl) != 1:
            continue
        gene = non_ctrl[0]
        if gene in gt_index_set:
            agg_genes.append(gene)
            agg_rows.append(pred_matrix[row_i, pred_col_idxs])

    if not agg_rows:
        return {}

    pred_sub = pd.DataFrame(np.stack(agg_rows, axis=0), index=agg_genes, columns=shared_genes)
    pred_sub = pred_sub.groupby(level=0).mean()

    distances = cdist(pred_sub.to_numpy(dtype=np.float64), gt_sub.to_numpy(dtype=np.float64), metric="euclidean")
    gt_pos = {g: j for j, g in enumerate(gt_sub.index)}
    denom = float(gt_sub.shape[0] - 1)

    scores: dict[str, float] = {}
    for i, gene in enumerate(pred_sub.index):
        self_dist = distances[i, gt_pos[gene]]
        scores[gene] = float(np.sum(distances[i] > self_dist) / denom)
    return scores


def evaluate_systema(
    *,
    dataset_name: str,
    method_name: str,
    seed: int,
    pred_df: pd.DataFrame | None = None,
    gt_df: pd.DataFrame | None = None,
    adata: Any | None = None,
    results_dir: str | os.PathLike | None = None,
    output_dir: str | os.PathLike | None = None,
    data_dir: str | os.PathLike | None = None,
    save_csv: bool = True,
) -> pd.DataFrame:
    """Built-in Systema perturbation-centered evaluation (no external Systema clone required).

    Computes condition-wise:
      - ``corr_20de_allpert``, ``corr_all_allpert`` (perturbation-centered reference)
      - ``corr_20de_control``, ``corr_all_control`` (control-mean reference)
      - ``mse_all``, ``rmse_all``, ``mse_20de``, ``mse_all_allpert``, ``mse_20de_allpert``
      - ``jaccard`` (top-20 DE overlap) and ``centroid_accuracy`` (single-gene perturbations)
    """
    if pred_df is None or gt_df is None:
        if results_dir is None:
            raise ValueError("results_dir is required when pred_df or gt_df is not provided in memory.")
        p_path = post_pred_path(results_dir, dataset_name, seed, method_name)
        g_path = post_gt_path(results_dir, dataset_name, seed, method_name)
        if not p_path.exists():
            raise FileNotFoundError(f"Prediction file not found: {p_path}")
        if not g_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {g_path}")
        pred_df = pd.read_csv(p_path)
        gt_df = pd.read_csv(g_path)

    if adata is None:
        if data_dir is None:
            raise ValueError(
                "adata (in memory) or --systema_data_dir (split h5ad) is required for Systema evaluation."
            )
        import anndata as ad

        adata = ad.read_h5ad(resolve_split_h5ad_path(data_dir, dataset_name, seed))

    if "split" not in adata.obs.columns:
        raise ValueError("Systema evaluation requires adata.obs['split'] to separate training references.")

    # Align prediction and ground-truth frames by condition
    gt_idx = gt_df.set_index("condition", drop=False)
    pred_idx = pred_df.set_index("condition", drop=False)
    conditions = [str(c) for c in gt_idx.index.tolist()]
    gt_aligned = gt_idx.loc[conditions].reset_index(drop=True)
    pred_aligned = pred_idx.loc[conditions].reset_index(drop=True)

    gt_mat = gt_aligned.iloc[:, 2:].to_numpy(dtype=np.float64)
    pred_mat = pred_aligned.iloc[:, 2:].to_numpy(dtype=np.float64)
    n_trains = gt_aligned["n_train"].astype(int).to_numpy()

    # Compute training-only control mean and Systema perturbation centroid reference
    train_mask = adata.obs["split"].astype(str).to_numpy() == "train"
    if not np.any(train_mask):
        raise ValueError("No cells with adata.obs['split'] == 'train' found.")
    train_adata = adata[train_mask]
    ctrl_mask = _control_mask(train_adata.obs)
    if not np.any(ctrl_mask):
        raise ValueError("No training control cells found for Systema evaluation.")
    if not np.any(~ctrl_mask):
        raise ValueError("No training perturbed cells found for Systema evaluation.")

    control_mean = _row_mean_1d(train_adata.X[ctrl_mask])
    pert_mean = _average_of_perturbation_centroids(train_adata[~ctrl_mask])

    # Pre-index condition -> condition_name for fast top-20 DE lookup
    cond_to_cname: dict[str, str] = {}
    if "condition_name" in adata.obs.columns:
        cond_col = adata.obs["condition"].astype(str).to_numpy()
        cname_col = adata.obs["condition_name"].astype(str).to_numpy()
        for cond, cname in zip(cond_col, cname_col):
            cond_to_cname.setdefault(cond, cname)
    top20_de_map = adata.uns.get("top_non_dropout_de_20", {}) if hasattr(adata, "uns") else {}
    var_index = np.asarray(adata.var.index)

    rows = []
    for i, condition in enumerate(conditions):
        parts = [g for g in condition.split("+") if g]
        non_ctrl = [g for g in parts if g != "ctrl"]
        one_gene_str = "1-gene" if len(non_ctrl) == 1 else "2-gene"

        x_true = gt_mat[i]
        x_pred = pred_mat[i]

        delta_true = x_true - control_mean
        delta_pred = x_pred - control_mean
        delta_true_allpert = x_true - pert_mean
        delta_pred_allpert = x_pred - pert_mean

        cname = cond_to_cname.get(condition)
        if cname is not None and cname in top20_de_map:
            top20_de_idxs = np.argwhere(np.isin(var_index, top20_de_map[cname])).ravel()
            if top20_de_idxs.size == 0:
                top20_de_idxs = np.arange(x_true.size)
        else:
            top20_de_idxs = np.arange(x_true.size)

        k_de = min(20, x_pred.size)
        top20_de_idxs_pred = np.argsort(np.abs(delta_pred))[-k_de:]

        mse_all = float(np.mean((delta_true - delta_pred) ** 2))
        rows.append(
            {
                "dataset": dataset_name,
                "method": method_name,
                "seed": int(seed),
                "condition": condition,
                "one_gene": one_gene_str,
                "n_train": int(n_trains[i]),
                "corr_all_control": _safe_pearson(delta_true, delta_pred),
                "corr_20de_control": _safe_pearson(delta_true[top20_de_idxs], delta_pred[top20_de_idxs]),
                "corr_all_allpert": _safe_pearson(delta_true_allpert, delta_pred_allpert),
                "corr_20de_allpert": _safe_pearson(
                    delta_true_allpert[top20_de_idxs], delta_pred_allpert[top20_de_idxs]
                ),
                "mse_all": mse_all,
                "rmse_all": float(np.sqrt(mse_all)),
                "mse_20de": float(np.mean((delta_true[top20_de_idxs] - delta_pred[top20_de_idxs]) ** 2)),
                "mse_all_allpert": float(np.mean((delta_true_allpert - delta_pred_allpert) ** 2)),
                "mse_20de_allpert": float(
                    np.mean((delta_true_allpert[top20_de_idxs] - delta_pred_allpert[top20_de_idxs]) ** 2)
                ),
                "jaccard": _jaccard_similarity(top20_de_idxs, top20_de_idxs_pred),
            }
        )

    results_df = pd.DataFrame(rows)

    centroid_scores = _compute_centroid_accuracies(adata, pred_aligned, conditions, pred_mat)
    results_df["centroid_accuracy"] = np.nan
    for gene, score in centroid_scores.items():
        mask = (results_df["condition"] == f"{gene}+ctrl") | (results_df["condition"] == f"ctrl+{gene}")
        results_df.loc[mask, "centroid_accuracy"] = score

    if save_csv and (output_dir is not None or results_dir is not None):
        outdir = as_path(output_dir) if output_dir else as_path(results_dir) / "baseline_eval"
        outdir.mkdir(parents=True, exist_ok=True)
        out_file = eval_path(outdir, dataset_name, method_name, seed)
        results_df.to_csv(out_file, index=False)
        print(f"[SystemaEval] Saved -> {out_file}")

    rmse_summary = float(np.sqrt(results_df["mse_all"].mean())) if len(results_df) else float("nan")
    cent_mean = float(results_df["centroid_accuracy"].mean()) if results_df["centroid_accuracy"].notna().any() else float("nan")
    print(f"\n=== Systema Eval | {dataset_name} | {method_name} | seed={seed} (n={len(results_df)}) ===")
    print(f"  corr_20de_allpert (mean):  {results_df['corr_20de_allpert'].mean():.4f}")
    print(f"  corr_all_allpert  (mean):  {results_df['corr_all_allpert'].mean():.4f}")
    print(f"  corr_20de_control (mean):  {results_df['corr_20de_control'].mean():.4f}")
    print(f"  corr_all_control  (mean):  {results_df['corr_all_control'].mean():.4f}")
    print(f"  rmse_all (sqrt mean mse):  {rmse_summary:.4f}")
    if np.isfinite(cent_mean):
        print(f"  centroid_accuracy (mean):  {cent_mean:.4f}")
    return results_df


def _first_existing(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def infer_systema_eval_script(systema_root: str | None = None, eval_script: str | None = None) -> Path | None:
    if eval_script:
        return as_path(eval_script)
    if systema_root:
        root = as_path(systema_root)
        return _first_existing([root / "scripts" / "evaluate_one.py"])
    return None


def infer_systema_data_dir(data_dir: str | None, systema_root: str | None, eval_script: Path | None) -> Path | None:
    if data_dir:
        return as_path(data_dir)
    candidates: list[Path] = []
    if systema_root:
        candidates.append(as_path(systema_root) / "data")
    if eval_script:
        candidates.append(eval_script.resolve().parent.parent / "data")
    return _first_existing(candidates)


def run_systema_evaluate_one(
    dataset_name: str,
    method_name: str,
    seed: int,
    results_dir: str,
    output_dir: str | None = None,
    data_dir: str | None = None,
    systema_root: str | None = None,
    eval_script: str | None = None,
    strict: bool = False,
    *,
    adata: Any | None = None,
    pred_df: pd.DataFrame | None = None,
    gt_df: pd.DataFrame | None = None,
):
    """Run Systema perturbation-centered evaluation.

    Uses the built-in evaluator by default (reusing in-memory ``adata`` / DataFrames
    when supplied). If ``--systema_eval_script`` is explicitly provided, delegates to
    that external script instead.
    """
    outdir = as_path(output_dir) if output_dir else as_path(results_dir) / "baseline_eval"
    outdir.mkdir(parents=True, exist_ok=True)

    # Optional external script override (only when explicitly requested via eval_script)
    if eval_script:
        script = as_path(eval_script)
        resolved_data = infer_systema_data_dir(data_dir, systema_root, script)
        if not script.exists() or resolved_data is None or not resolved_data.exists():
            msg = (
                f"[SystemaEval] Explicit eval_script or data_dir not found "
                f"(eval_script={script}, data_dir={resolved_data})."
            )
            if strict:
                raise FileNotFoundError(msg)
            print(f"[WARN] {msg}")
            return None
        print(f"[SystemaEval:external] dataset={dataset_name} method={method_name} seed={seed}")
        spec = importlib.util.spec_from_file_location("systema_evaluate_one", script)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        if not hasattr(module, "evaluate_one"):
            raise AttributeError(f"{script} does not define evaluate_one(...)")
        eval_df = module.evaluate_one(
            dataset=dataset_name,
            method=method_name,
            seed=seed,
            data_dir=str(resolved_data),
            results_dir=str(as_path(results_dir)),
            output_dir=str(outdir),
        )
        print(f"[SystemaEval:external] Saved -> {eval_path(outdir, dataset_name, method_name, seed)}")
        return eval_df

    resolved_data = infer_systema_data_dir(data_dir, systema_root, None)
    if adata is None and (resolved_data is None or not resolved_data.exists()):
        msg = (
            "[SystemaEval] Neither in-memory adata nor --systema_data_dir was provided; "
            "skipping Systema evaluation."
        )
        if strict:
            raise FileNotFoundError(msg)
        print(f"[WARN] {msg}")
        return None

    return evaluate_systema(
        dataset_name=dataset_name,
        method_name=method_name,
        seed=seed,
        pred_df=pred_df,
        gt_df=gt_df,
        adata=adata,
        results_dir=results_dir,
        output_dir=outdir,
        data_dir=resolved_data,
        save_csv=True,
    )


def write_json(path: str | os.PathLike, payload: dict) -> Path:
    out = as_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return out
