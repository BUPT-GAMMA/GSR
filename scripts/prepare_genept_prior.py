#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare a row-aligned GenePT prior matrix for GSR's semantic perturbation path.

Maps raw GenePT embeddings onto a dataset's canonical ``gene_list`` order using
unambiguous symbol normalization, imputes unmatched genes, projects to 200-D via
PCA, and writes sidecar coverage-mask and audit files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_TARGET_DIM = 200
DEFAULT_PICKLE_NAME = "GenePT_gene_protein_embedding_model_3_text.pickle"


def parse_args() -> argparse.Namespace:
    gears_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build a row-aligned GenePT .npy matrix for GEARS/GSA."
    )
    parser.add_argument(
        "--gears_dir",
        default=str(gears_dir),
        help="GEARS checkout root. Defaults to the directory containing this script.",
    )
    parser.add_argument(
        "--gene_list_pt",
        default=None,
        help="Routing snapshot or checkpoint containing canonical gene_list (used if --gene_list_h5ad is omitted).",
    )
    parser.add_argument(
        "--gene_list_h5ad",
        default=None,
        help="Systema/GEARS h5ad used to read var['gene_name'] in dataset gene order. Takes precedence over --gene_list_pt.",
    )
    parser.add_argument(
        "--genept_pkl",
        default=None,
        help=f"Raw GenePT pickle. Default: <gears_dir>/data/{DEFAULT_PICKLE_NAME}",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .npy path. Default: <gears_dir>/data/genept_200d.npy",
    )
    parser.add_argument("--target_dim", type=int, default=DEFAULT_TARGET_DIM)
    parser.add_argument(
        "--oov_strategy",
        choices=["mean", "zero"],
        default="mean",
        help="How to fill unmatched genes before PCA (default: mean of matched genes).",
    )
    parser.add_argument(
        "--audit_only",
        action="store_true",
        help="Load and map GenePT but skip PCA/output writes.",
    )
    parser.add_argument(
        "--fail_below_match_rate",
        type=float,
        default=0.0,
        help="Optional minimum direct+resolved match rate in [0,1].",
    )
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    gears_dir = Path(args.gears_dir).expanduser().resolve()
    gene_list_pt = (
        Path(args.gene_list_pt).expanduser().resolve()
        if args.gene_list_pt
        else None
    )
    genept_pkl = (
        Path(args.genept_pkl).expanduser().resolve()
        if args.genept_pkl
        else gears_dir / "data" / DEFAULT_PICKLE_NAME
    )

    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else gears_dir / "data" / f"genept_{args.target_dim}d.npy"
    )
    return {
        "gears_dir": gears_dir,
        "gene_list_pt": gene_list_pt,
        "genept_pkl": genept_pkl,
        "output": output,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def canonical_symbol(symbol: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(symbol).strip().upper())


def build_unique_index(keys: list[str], transform) -> dict[str, str]:
    index: dict[str, str | None] = {}
    for key in keys:
        norm = transform(key)
        if not norm:
            continue
        if norm in index and index[norm] != key:
            index[norm] = None
        else:
            index[norm] = key
    return {k: v for k, v in index.items() if v is not None}


def as_vector(value: Any, expected_dim: int | None = None) -> np.ndarray | None:
    try:
        vec = np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if vec.ndim != 1 or vec.size == 0:
        return None
    if expected_dim is not None and vec.size != expected_dim:
        return None
    if not np.isfinite(vec).all():
        return None
    return vec


def load_gene_list(gene_list_pt: Path) -> list[str]:
    if not gene_list_pt.exists():
        raise FileNotFoundError(f"gene_list checkpoint not found: {gene_list_pt}")
    import torch

    ckpt = torch.load(gene_list_pt, map_location="cpu", weights_only=False)
    if "gene_list" not in ckpt:
        raise KeyError(f"{gene_list_pt} does not contain key 'gene_list'")
    return [str(g) for g in ckpt["gene_list"]]


def load_gene_list_from_h5ad(h5ad_path: Path) -> list[str]:
    if not h5ad_path.exists():
        raise FileNotFoundError(f"h5ad not found for gene_list: {h5ad_path}")
    try:
        import anndata as ad
    except ImportError:
        try:
            import scanpy as sc
        except ImportError as exc:
            raise ImportError(
                "Reading --gene_list_h5ad requires anndata or scanpy in the current environment."
            ) from exc
        adata = sc.read_h5ad(h5ad_path)
    else:
        adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        if "gene_name" in adata.var:
            return [str(x) for x in adata.var["gene_name"].values]
        return [str(x) for x in adata.var_names]
    finally:
        if hasattr(adata, "file") and hasattr(adata.file, "close"):
            adata.file.close()


def load_genept_dict(genept_pkl: Path) -> dict[str, Any]:
    if not genept_pkl.exists():
        raise FileNotFoundError(f"GenePT pickle not found: {genept_pkl}")
    with genept_pkl.open("rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected GenePT pickle to contain dict, got {type(obj)!r}")
    return {str(k): v for k, v in obj.items()}


def detect_dim(genept_dict: dict[str, Any]) -> int:
    for value in genept_dict.values():
        vec = as_vector(value)
        if vec is not None:
            return int(vec.size)
    raise ValueError("Could not detect embedding dimension from GenePT dictionary.")


def align_genept(
    gene_list: list[str],
    genept_dict: dict[str, Any],
    raw_dim: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, int]]:
    keys = list(genept_dict.keys())
    exact = {k: k for k in keys}
    stripped = build_unique_index(keys, lambda s: str(s).strip())
    upper = build_unique_index(keys, lambda s: str(s).strip().upper())
    compact = build_unique_index(keys, canonical_symbol)

    matrix = np.zeros((len(gene_list), raw_dim), dtype=np.float32)
    matched_mask = np.zeros(len(gene_list), dtype=bool)
    rows: list[dict[str, Any]] = []
    source_counts = {"exact": 0, "stripped": 0, "upper": 0, "compact": 0, "missing": 0, "bad_dim": 0}

    for idx, gene in enumerate(gene_list):
        source = "missing"
        key = None
        if gene in exact:
            key = exact[gene]
            source = "exact"
        elif gene.strip() in stripped:
            key = stripped[gene.strip()]
            source = "stripped"
        elif gene.strip().upper() in upper:
            key = upper[gene.strip().upper()]
            source = "upper"
        else:
            compact_gene = canonical_symbol(gene)
            if compact_gene in compact:
                key = compact[compact_gene]
                source = "compact"

        if key is not None:
            vec = as_vector(genept_dict[key], expected_dim=raw_dim)
            if vec is None:
                source_counts["bad_dim"] += 1
                source = "bad_dim"
                key = None
            else:
                matrix[idx] = vec
                matched_mask[idx] = True
                source_counts[source] += 1
        else:
            source_counts["missing"] += 1

        rows.append({
            "row": idx,
            "gene": gene,
            "matched": bool(matched_mask[idx]),
            "match_source": source,
            "source_key": key or "",
        })

    return matrix, matched_mask, rows, source_counts


def write_mapping_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row", "gene", "matched", "match_source", "source_key"])
        writer.writeheader()
        writer.writerows(rows)


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")


def project_to_target_dim(raw_matrix: np.ndarray, target_dim: int) -> tuple[np.ndarray, dict[str, Any]]:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    if target_dim <= 0:
        raise ValueError("--target_dim must be positive")
    if target_dim > min(raw_matrix.shape):
        raise ValueError(f"--target_dim={target_dim} exceeds matrix limit {min(raw_matrix.shape)}")

    # Use float64 for PCA stability.  The raw GenePT vectors are high-dimensional
    # text embeddings; randomized SVD on float32 can emit overflow warnings even
    # when the final projection is finite.
    raw_matrix64 = raw_matrix.astype(np.float64, copy=False)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(raw_matrix64)
    pca = PCA(n_components=target_dim, svd_solver="full")
    projected = pca.fit_transform(scaled)
    out_scaler = StandardScaler()
    out = out_scaler.fit_transform(projected).astype(np.float32, copy=False)
    if not np.isfinite(out).all():
        raise FloatingPointError("Projected GenePT matrix contains NaN or inf values.")
    info = {
        "scaled_mean": float(np.mean(scaled)),
        "scaled_std": float(np.std(scaled)),
        "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        "explained_variance_ratio_top5": [float(v) for v in pca.explained_variance_ratio_[:5]],
        "output_mean": float(np.mean(out)),
        "output_std": float(np.std(out)),
    }
    return out, info


def main() -> None:
    args = parse_args()
    paths = resolve_paths(args)
    output = paths["output"]
    manifest_path = output.with_name(output.stem + "_manifest.json")
    mapping_path = output.with_name(output.stem + "_mapping.csv")
    mask_path = output.with_name(output.stem + "_coverage_mask.npy")
    genes_path = output.with_name(output.stem + "_genes.json")

    print("=" * 72)
    print("GenePT prior preparation")
    print("=" * 72)
    print(f"GEARS dir    : {paths['gears_dir']}")
    print(f"gene_list_pt : {paths['gene_list_pt']}")
    if args.gene_list_h5ad:
        print(f"gene_list_h5ad: {Path(args.gene_list_h5ad).expanduser().resolve()}")
    print(f"GenePT pickle: {paths['genept_pkl']}")
    print(f"output       : {output}")
    print(f"target_dim   : {args.target_dim}")
    print(f"oov_strategy : {args.oov_strategy}")

    if args.gene_list_h5ad:
        gene_list_source = Path(args.gene_list_h5ad).expanduser().resolve()
        gene_list = load_gene_list_from_h5ad(gene_list_source)
        gene_list_source_label = str(gene_list_source)
    elif paths["gene_list_pt"] is not None:
        gene_list_source = paths["gene_list_pt"]
        gene_list = load_gene_list(gene_list_source)
        gene_list_source_label = str(gene_list_source)
    else:
        raise ValueError(
            "Provide either --gene_list_h5ad (recommended) or --gene_list_pt to define the canonical gene_list order."
        )
    duplicate_genes: list[str] = []
    if len(gene_list) != len(set(gene_list)):
        seen = set()
        dupes = []
        for gene in gene_list:
            if gene in seen:
                dupes.append(gene)
            seen.add(gene)
        duplicate_genes = sorted(set(dupes))
        print(
            "\n[warning] gene_list contains duplicate symbols; "
            f"n_duplicate_symbols={len(duplicate_genes)} sample={duplicate_genes[:10]}\n"
            "          Continuing by assigning the same GenePT vector to duplicate expression rows."
        )
    print(f"\n[1] Loaded gene_list: {len(gene_list)} genes; sample={gene_list[:6]}")

    print("\n[2] Loading GenePT pickle...")
    genept_dict = load_genept_dict(paths["genept_pkl"])
    raw_dim = detect_dim(genept_dict)
    print(f"    keys={len(genept_dict):,}; raw_dim={raw_dim}; sample_keys={list(genept_dict)[:6]}")

    print("\n[3] Aligning GenePT rows to gene_list...")
    raw_matrix, matched_mask, mapping_rows, source_counts = align_genept(gene_list, genept_dict, raw_dim)
    matched_count = int(matched_mask.sum())
    match_rate = matched_count / len(gene_list)
    print(f"    matched={matched_count}/{len(gene_list)} ({match_rate * 100:.2f}%)")
    print(f"    source_counts={source_counts}")
    missing = [row["gene"] for row in mapping_rows if not row["matched"]]
    if missing:
        print(f"    missing sample={missing[:25]}")
    if match_rate < args.fail_below_match_rate:
        raise RuntimeError(
            f"GenePT match rate {match_rate:.3f} is below threshold {args.fail_below_match_rate:.3f}"
        )
    if matched_count == 0:
        raise RuntimeError("No genes matched GenePT; refusing to build an all-OOV prior.")

    matched_vectors = raw_matrix[matched_mask]
    if args.oov_strategy == "mean":
        fill_vec = matched_vectors.mean(axis=0).astype(np.float32)
    elif args.oov_strategy == "zero":
        fill_vec = np.zeros(raw_dim, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported oov_strategy: {args.oov_strategy}")

    if missing:
        raw_matrix[~matched_mask] = fill_vec
    print(f"    fill_norm={float(np.linalg.norm(fill_vec)):.6f}; raw_matrix={raw_matrix.shape}")

    manifest: dict[str, Any] = {
        "gene_list_pt": str(paths["gene_list_pt"]) if paths["gene_list_pt"] is not None else None,
        "gene_list_source": gene_list_source_label,
        "gene_list_source_type": "h5ad" if args.gene_list_h5ad else "torch_checkpoint",
        "genept_pkl": str(paths["genept_pkl"]),
        "output": str(output),
        "target_dim": int(args.target_dim),
        "raw_dim": int(raw_dim),
        "n_genes": len(gene_list),
        "n_unique_gene_symbols": len(set(gene_list)),
        "duplicate_gene_symbol_count": len(duplicate_genes),
        "duplicate_gene_symbols_sample": duplicate_genes[:100],
        "n_genept_keys": len(genept_dict),
        "matched_count": matched_count,
        "missing_count": len(gene_list) - matched_count,
        "match_rate": match_rate,
        "match_source_counts": source_counts,
        "oov_strategy": args.oov_strategy,
        "missing_genes_sample": missing[:100],
        "gene_list_sha256": hashlib.sha256("\n".join(gene_list).encode("utf-8")).hexdigest(),
        "genept_pkl_sha256": sha256_file(paths["genept_pkl"]),
    }

    if args.audit_only:
        print("\n[audit_only] Skipping PCA/output writes.")
        manifest["audit_only"] = True
        save_manifest(manifest_path, manifest)
        write_mapping_csv(mapping_path, mapping_rows)
        print(f"    wrote manifest: {manifest_path}")
        print(f"    wrote mapping : {mapping_path}")
        return

    print(f"\n[4] PCA projection: {raw_dim} -> {args.target_dim}")
    out, pca_info = project_to_target_dim(raw_matrix, args.target_dim)
    manifest.update(pca_info)
    manifest["output_sha256"] = sha256_array(out)
    print(f"    output shape={out.shape}; dtype={out.dtype}")
    print(f"    explained_variance_ratio_sum={pca_info['explained_variance_ratio_sum']:.4f}")

    print("\n[5] Saving outputs...")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, out)
    np.save(mask_path, matched_mask)
    with genes_path.open("w") as f:
        json.dump(gene_list, f, indent=2)
        f.write("\n")
    write_mapping_csv(mapping_path, mapping_rows)
    save_manifest(manifest_path, manifest)

    reloaded = np.load(output)
    max_diff = float(np.max(np.abs(reloaded - out)))
    if max_diff != 0.0:
        raise RuntimeError(f"Reload verification failed: max_diff={max_diff}")

    print(f"    wrote matrix  : {output}")
    print(f"    wrote mask    : {mask_path}")
    print(f"    wrote genes   : {genes_path}")
    print(f"    wrote mapping : {mapping_path}")
    print(f"    wrote manifest: {manifest_path}")
    print("\nDone. Point --gene2vec_path at the .npy output when running GSA/GSR.")


if __name__ == "__main__":
    main()
