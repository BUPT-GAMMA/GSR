"""Training-split graph construction for TopoPE and multi-hop perturbation propagation."""

from __future__ import annotations

import numpy as np
import torch
from scipy import sparse


def _gene_symbols(adata) -> list[str]:
    if "gene_name" in adata.var.columns:
        return [str(value) for value in adata.var["gene_name"].tolist()]
    return [str(value) for value in adata.var_names.tolist()]


def _dense_expression(adata, *, train_only: bool) -> np.ndarray:
    expression = adata.X.toarray() if sparse.issparse(adata.X) else adata.X
    if train_only:
        if "split" not in adata.obs.columns:
            raise ValueError("Topology construction requires adata.obs['split'] when train_only=True.")
        mask = adata.obs["split"].astype(str).values == "train"
        if not np.any(mask):
            raise ValueError("No cells with adata.obs['split'] == 'train' found.")
        expression = expression[mask]
    return np.asarray(expression, dtype=np.float32)


def _adjacency(edge_index, num_nodes: int, edge_weight=None) -> np.ndarray:
    edges = edge_index.detach().cpu().numpy() if torch.is_tensor(edge_index) else np.asarray(edge_index)
    if edges.size == 0:
        return np.zeros((num_nodes, num_nodes), dtype=np.float32)
    if edges.shape[0] != 2:
        edges = edges.T
    weights = None
    if edge_weight is not None:
        weights = edge_weight.detach().cpu().numpy() if torch.is_tensor(edge_weight) else np.asarray(edge_weight)
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for col, (src, dst) in enumerate(edges.T):
        src_i, dst_i = int(src), int(dst)
        if 0 <= src_i < num_nodes and 0 <= dst_i < num_nodes:
            val = float(weights[col]) if weights is not None else 1.0
            adjacency[src_i, dst_i] = val
            adjacency[dst_i, src_i] = val
    return adjacency


def _transition(matrix: np.ndarray) -> torch.Tensor:
    degree = matrix.sum(axis=1)
    safe_degree = np.where(degree > 0.0, degree, 1.0)
    return torch.from_numpy((matrix / safe_degree[:, None]).astype(np.float32))


def _sparse_graph(matrix: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    pruned = torch.where(matrix > threshold, matrix, torch.zeros_like(matrix))
    sym = torch.maximum(pruned, pruned.T)
    coords = (sym > 0).nonzero(as_tuple=False)
    if coords.numel() == 0:
        return (
            torch.empty((2, 0), dtype=torch.long, device=matrix.device),
            torch.empty(0, dtype=torch.float32, device=matrix.device),
        )
    return coords.T.contiguous(), sym[coords[:, 0], coords[:, 1]]


def _multi_hop_transition(transition: torch.Tensor, hops: int, decay: float) -> torch.Tensor:
    """Compute sum_{k=1}^K decay^{k-1} R^k with 0^0 = 1 at k=1."""
    if hops < 1:
        raise ValueError(f"hops (K) must be >= 1, got {hops}")
    size = transition.shape[0]
    power = torch.eye(size, dtype=transition.dtype, device=transition.device)
    accumulated = torch.zeros_like(transition)
    for hop in range(1, hops + 1):
        power = power @ transition
        weight = 1.0 if hop == 1 else float(decay) ** (hop - 1)
        if weight != 0.0:
            accumulated = accumulated + weight * power
    return accumulated


def compute_gene_topo_pe(
    adata,
    edge_index,
    num_genes: int,
    device: str = "cpu",
    K: int = 5,
    pre_prune_threshold: float = 0.3,
    gamma: float = 0.8,
    prune_threshold: float = 1e-3,
    edge_weight=None,
    train_only: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute column-standardized K-hop TopoPE return signatures on the gene track."""
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    expression = _dense_expression(adata, train_only=train_only)
    correlation = np.nan_to_num(np.abs(np.corrcoef(expression.T)), nan=0.0).astype(np.float32)

    grounded = _adjacency(edge_index, num_genes, edge_weight=edge_weight) * correlation
    if pre_prune_threshold > 0.0:
        grounded = np.where(grounded >= pre_prune_threshold, grounded, 0.0)
    transition = _transition(grounded).to(device)

    power = torch.eye(num_genes, dtype=torch.float32, device=device)
    topope = torch.zeros((num_genes, K), dtype=torch.float32, device=device)
    implicit = torch.zeros((num_genes, num_genes), dtype=torch.float32, device=device)
    for hop in range(1, K + 1):
        power = power @ transition
        topope[:, hop - 1] = torch.diag(power)
        weight = 1.0 if hop == 1 else float(gamma) ** (hop - 1)
        if weight != 0.0:
            implicit = implicit + weight * power

    mean_pe = topope.mean(dim=0, keepdim=True)
    std_pe = topope.std(dim=0, keepdim=True)
    topope = (topope - mean_pe) / (std_pe + 1e-6)
    rewired_edges, rewired_weights = _sparse_graph(implicit, prune_threshold)
    return topope, rewired_edges, rewired_weights


def compute_pert_rewired_graph(
    adata,
    edge_index,
    pert_list: list[str],
    node_map_pert=None,
    device: str = "cpu",
    K: int = 5,
    gamma: float = 0.8,
    prune_threshold: float = 1e-3,
    pre_prune_threshold: float = 0.0,
    edge_weight=None,
    train_only: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct the multi-hop perturbation-track graph A_tilde_pert.

    Observed gene pairs in the perturbation universe are modulated by training
    coexpression; edges involving unmeasured genes fall back to their GO prior
    weights. With gamma=0 and the convention 0^0=1, only the one-hop term R is
    retained before thresholding and symmetrization.
    """
    del node_map_pert
    num_perts = len(pert_list)
    expression = _dense_expression(adata, train_only=train_only)
    symbols = _gene_symbols(adata)
    symbol_to_index = {symbol: idx for idx, symbol in enumerate(symbols)}

    valid_perts = [idx for idx, gene in enumerate(pert_list) if gene in symbol_to_index]
    valid_genes = [symbol_to_index[pert_list[idx]] for idx in valid_perts]

    correlation = np.zeros((num_perts, num_perts), dtype=np.float32)
    if len(valid_perts) > 1:
        submatrix = np.nan_to_num(np.abs(np.corrcoef(expression[:, valid_genes].T)), nan=0.0).astype(np.float32)
        correlation[np.ix_(valid_perts, valid_perts)] = submatrix

    grounded = _adjacency(edge_index, num_perts, edge_weight=edge_weight)
    if valid_perts:
        valid_mask = np.zeros(num_perts, dtype=bool)
        valid_mask[valid_perts] = True
        observed_pairs = valid_mask[:, None] & valid_mask[None, :]
        grounded[observed_pairs] = grounded[observed_pairs] * correlation[observed_pairs]

    if pre_prune_threshold > 0.0:
        grounded = np.where(grounded >= pre_prune_threshold, grounded, 0.0)
    transition = _transition(grounded).to(device)
    implicit = _multi_hop_transition(transition, K, gamma)
    return _sparse_graph(implicit, prune_threshold)
