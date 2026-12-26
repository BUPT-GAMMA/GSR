"""GEARS trainer wrapper for the GSR graph-side and semantic-augmented response paths."""

from __future__ import annotations

from copy import deepcopy
import os

import numpy as np
from scipy import sparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

from gsr_core.structural_priors import compute_gene_topo_pe, compute_pert_rewired_graph

from .inference import compute_metrics, evaluate
from .model import GEARS_Model
from .utils import GeneSimNetwork, get_similarity_network, loss_fct, print_sys, uncertainty_loss_fct


def _load_semantic_prior(
    path: str | None,
    data_path: str,
    gene_list: list[str],
    pert_list: list[str],
) -> dict:
    """Load a row-aligned GenePT .npy prior and align it to pert_list."""
    candidate_paths: list[str] = []
    if path:
        candidate_paths.append(path)
        if path.endswith(".txt"):
            candidate_paths.append(path[:-4] + "_genept_200d.npy")
    candidate_paths.append(os.path.join(data_path, "genept_200d.npy"))
    matrix_path = next((p for p in candidate_paths if p and os.path.exists(p)), None)
    if matrix_path is None:
        raise FileNotFoundError(
            "GenePT prior not found. Run scripts/prepare_genept_prior.py first and pass --gene2vec_path "
            "or place genept_200d.npy under --data_path."
        )

    if matrix_path.endswith(".npy"):
        gene_matrix = np.load(matrix_path).astype(np.float32)
        if gene_matrix.ndim != 2 or gene_matrix.shape[0] != len(gene_list):
            raise ValueError(
                f"GenePT rows must align with gene_list: got {gene_matrix.shape}, expected ({len(gene_list)}, d)."
            )
        mask_path = os.path.splitext(matrix_path)[0] + "_coverage_mask.npy"
        if os.path.exists(mask_path):
            gene_mask = np.load(mask_path).astype(bool)
            if gene_mask.shape[0] != len(gene_list):
                raise ValueError(f"Coverage mask length {gene_mask.shape[0]} != {len(gene_list)}: {mask_path}")
        else:
            gene_mask = np.isfinite(gene_matrix).all(axis=1)
    else:
        vectors: dict[str, np.ndarray] = {}
        with open(matrix_path, encoding="utf-8") as handle:
            for line in handle:
                fields = line.strip().split()
                if len(fields) > 1:
                    vectors[fields[0].upper()] = np.asarray(fields[1:], dtype=np.float32)
        width = len(next(iter(vectors.values()))) if vectors else 200
        gene_matrix = np.zeros((len(gene_list), width), dtype=np.float32)
        gene_mask = np.zeros(len(gene_list), dtype=bool)
        for idx, gene in enumerate(gene_list):
            vec = vectors.get(gene.upper())
            if vec is not None:
                gene_matrix[idx] = vec
                gene_mask[idx] = True

    exact_index = {gene: idx for idx, gene in enumerate(gene_list)}
    upper_index: dict[str, int | None] = {}
    for gene, idx in exact_index.items():
        key = gene.upper()
        upper_index[key] = None if (key in upper_index and upper_index[key] != idx) else idx

    pert_matrix = np.zeros((len(pert_list), gene_matrix.shape[1]), dtype=np.float32)
    pert_mask = np.zeros(len(pert_list), dtype=bool)
    for idx, pert in enumerate(pert_list):
        first_gene = str(pert).split("+")[0].strip()
        row = exact_index.get(first_gene)
        if row is None:
            row = upper_index.get(first_gene.upper())
        if row is not None:
            pert_matrix[idx] = gene_matrix[row]
            pert_mask[idx] = bool(gene_mask[row])

    print(
        f"[GSR:prior] Loaded GenePT prior from {matrix_path}: "
        f"gene_covered={int(gene_mask.sum())}/{len(gene_list)}, "
        f"pert_covered={int(pert_mask.sum())}/{len(pert_list)}"
    )
    return {
        "g2v_gene": torch.from_numpy(gene_matrix),
        "g2v_pert": torch.from_numpy(pert_matrix),
        "g2v_gene_coverage_mask": torch.from_numpy(gene_mask),
        "g2v_pert_coverage_mask": torch.from_numpy(pert_mask),
        "g2v_source_path": matrix_path,
    }


class GEARS:
    """Trainer for GSR's graph-side (GGE) and semantic-augmented (GSA) response paths."""

    def __init__(self, pert_data, device="cuda"):
        self.device = torch.device(device)
        self.dataloader = pert_data.dataloader
        self.adata = pert_data.adata
        self.node_map = pert_data.node_map
        self.node_map_pert = pert_data.node_map_pert
        self.data_path = pert_data.data_path
        self.dataset_name = pert_data.dataset_name
        self.split = pert_data.split
        self.seed = pert_data.seed
        self.train_gene_set_size = pert_data.train_gene_set_size
        self.set2conditions = pert_data.set2conditions
        self.default_pert_graph = pert_data.default_pert_graph
        self.gene_list = pert_data.gene_names.values.tolist()
        self.pert_list = pert_data.pert_names.tolist()
        self.num_genes = len(self.gene_list)
        self.num_perts = len(self.pert_list)
        self.config = None
        self.best_val_score = float("inf")
        self.best_val_overall = float("inf")

        ctrl_mask = np.asarray(self.adata.obs["condition"].astype(str).values == "ctrl", dtype=bool)
        ctrl_x = self.adata.X[ctrl_mask]
        ctrl_mean = (
            np.asarray(ctrl_x.mean(axis=0)).reshape(-1).astype(np.float32)
            if sparse.issparse(ctrl_x)
            else np.mean(ctrl_x, axis=0, dtype=np.float32).reshape(-1)
        )
        self.ctrl_expression = torch.from_numpy(ctrl_mean).to(self.device)

        condition_map = dict(self.adata.obs[["condition_name", "condition"]].values)
        self.dict_filter = {
            condition_map[key]: value
            for key, value in self.adata.uns["non_zeros_gene_idx"].items()
            if key in condition_map
        }

    def model_initialize(
        self,
        hidden_size: int = 64,
        num_go_gnn_layers: int = 1,
        num_gene_gnn_layers: int = 1,
        decoder_hidden_size: int = 16,
        num_similar_genes_go_graph: int = 20,
        num_similar_genes_co_express_graph: int = 20,
        coexpress_threshold: float = 0.4,
        uncertainty: bool = False,
        uncertainty_reg: float = 1.0,
        direction_lambda: float = 1e-1,
        G_go=None,
        G_go_weight=None,
        G_coexpress=None,
        G_coexpress_weight=None,
        no_perturb: bool = False,
        use_topology: bool = True,
        prop_K: int = 5,
        prop_gamma: float = 0.8,
        prune_threshold: float = 1e-3,
        pre_prune_threshold: float = 0.3,
        pert_pre_prune: float = 0.0,
        topo_scale_init: float = 0.05,
        train_only_priors: bool = True,
        use_gene2vec: bool = False,
        gene2vec_path: str | None = None,
        retrieval_topk: int = 5,
    ):
        self.config = {
            "hidden_size": hidden_size,
            "num_go_gnn_layers": num_go_gnn_layers,
            "num_gene_gnn_layers": num_gene_gnn_layers,
            "decoder_hidden_size": decoder_hidden_size,
            "coexpress_threshold": coexpress_threshold,
            "uncertainty": uncertainty,
            "uncertainty_reg": uncertainty_reg,
            "direction_lambda": direction_lambda,
            "G_go": G_go,
            "G_go_weight": G_go_weight,
            "G_coexpress": G_coexpress,
            "G_coexpress_weight": G_coexpress_weight,
            "device": self.device,
            "num_genes": self.num_genes,
            "num_perts": self.num_perts,
            "no_perturb": no_perturb,
            "use_topology": use_topology,
            "prop_K": prop_K,
            "prop_gamma": prop_gamma,
            "prune_threshold": prune_threshold,
            "pre_prune_threshold": pre_prune_threshold,
            "pert_pre_prune": pert_pre_prune,
            "topo_scale_init": topo_scale_init,
            "train_only_priors": train_only_priors,
            "retrieval_topk": retrieval_topk,
            "topo_pe": None,
            "G_sim_rewired": None,
            "G_sim_rewired_weight": None,
        }

        # 1. Gene-track coexpression graph built from training-split cells
        if self.config["G_coexpress"] is None:
            coexpression_edges = get_similarity_network(
                network_type="co-express",
                adata=self.adata,
                threshold=coexpress_threshold,
                k=num_similar_genes_co_express_graph,
                data_path=self.data_path,
                data_name=self.dataset_name,
                split=self.split,
                seed=self.seed,
                train_gene_set_size=self.train_gene_set_size,
                set2conditions=self.set2conditions,
                coexpress_train_all_cells=train_only_priors,
            )
            network = GeneSimNetwork(coexpression_edges, self.gene_list, node_map=self.node_map)
            self.config["G_coexpress"] = network.edge_index
            self.config["G_coexpress_weight"] = network.edge_weight

        # 2. Functional GO graph over the perturbation universe
        if self.config["G_go"] is None:
            perturbation_edges = get_similarity_network(
                network_type="go",
                adata=self.adata,
                threshold=coexpress_threshold,
                k=num_similar_genes_go_graph,
                pert_list=self.pert_list,
                data_path=self.data_path,
                data_name=self.dataset_name,
                split=self.split,
                seed=self.seed,
                train_gene_set_size=self.train_gene_set_size,
                set2conditions=self.set2conditions,
                default_pert_graph=self.default_pert_graph,
            )
            valid_pert_nodes = set(self.node_map_pert.keys())
            perturbation_edges = perturbation_edges[
                perturbation_edges["source"].isin(valid_pert_nodes)
                & perturbation_edges["target"].isin(valid_pert_nodes)
            ].copy()
            network = GeneSimNetwork(perturbation_edges, self.pert_list, node_map=self.node_map_pert)
            self.config["G_go"] = network.edge_index
            self.config["G_go_weight"] = network.edge_weight

        # 3. TopoPE (gene track) and multi-hop perturbation graph (pert track)
        if use_topology:
            gene_edges = get_similarity_network(
                network_type="go",
                adata=self.adata,
                threshold=coexpress_threshold,
                k=num_similar_genes_go_graph,
                pert_list=self.gene_list,
                data_path=self.data_path,
                data_name=f"{self.dataset_name}_all_genes",
                split=self.split,
                seed=self.seed,
                train_gene_set_size=self.train_gene_set_size,
                set2conditions=self.set2conditions,
                default_pert_graph=self.default_pert_graph,
            )
            valid_gene_nodes = set(self.node_map.keys())
            gene_edges = gene_edges[
                gene_edges["source"].isin(valid_gene_nodes) & gene_edges["target"].isin(valid_gene_nodes)
            ].copy()
            gene_network = GeneSimNetwork(gene_edges, self.gene_list, node_map=self.node_map)
            topo_pe, _, _ = compute_gene_topo_pe(
                self.adata,
                gene_network.edge_index,
                self.num_genes,
                device=str(self.device),
                K=prop_K,
                pre_prune_threshold=pre_prune_threshold,
                gamma=prop_gamma,
                prune_threshold=prune_threshold,
                edge_weight=gene_network.edge_weight,
                train_only=train_only_priors,
            )
            self.config["topo_pe"] = topo_pe

            pert_edges, pert_weights = compute_pert_rewired_graph(
                self.adata,
                self.config["G_go"],
                self.pert_list,
                self.node_map_pert,
                device=str(self.device),
                K=prop_K,
                gamma=prop_gamma,
                prune_threshold=prune_threshold,
                pre_prune_threshold=pert_pre_prune,
                edge_weight=self.config["G_go_weight"],
                train_only=train_only_priors,
            )
            self.config["G_sim_rewired"] = pert_edges
            self.config["G_sim_rewired_weight"] = pert_weights

        # 4. Frozen GenePT prior (semantic-augmented path only)
        if use_gene2vec:
            self.config.update(
                _load_semantic_prior(
                    gene2vec_path,
                    self.data_path,
                    self.gene_list,
                    self.pert_list,
                )
            )
        else:
            self.config.update(
                {
                    "g2v_gene": None,
                    "g2v_pert": None,
                    "g2v_gene_coverage_mask": None,
                    "g2v_pert_coverage_mask": None,
                }
            )

        self.model = GEARS_Model(self.config).to(self.device)
        self.best_model = deepcopy(self.model)

    def train(self, epochs: int = 20, lr: float = 1e-3, weight_decay: float = 5e-4):
        train_loader = self.dataloader["train_loader"]
        validation_loader = self.dataloader["val_loader"]
        self.model = self.model.to(self.device)
        best_model = deepcopy(self.model)
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
        best_validation = np.inf
        best_validation_overall = np.inf

        for epoch in range(epochs):
            self.model.train()
            for step, batch in enumerate(train_loader):
                batch.to(self.device)
                optimizer.zero_grad()
                output = self.model(batch)
                if self.config["uncertainty"]:
                    prediction, log_variance = output
                    loss = uncertainty_loss_fct(
                        prediction,
                        log_variance,
                        batch.y,
                        batch.pert,
                        reg=self.config["uncertainty_reg"],
                        ctrl=self.ctrl_expression,
                        dict_filter=self.dict_filter,
                        direction_lambda=self.config["direction_lambda"],
                    )
                else:
                    loss = loss_fct(
                        output,
                        batch.y,
                        batch.pert,
                        ctrl=self.ctrl_expression,
                        dict_filter=self.dict_filter,
                        direction_lambda=self.config["direction_lambda"],
                    )
                loss.backward()
                nn.utils.clip_grad_value_(self.model.parameters(), clip_value=1.0)
                optimizer.step()
                if step % 50 == 0:
                    print_sys(f"Epoch {epoch + 1} step {step + 1}: train loss {loss.item():.4f}")

            scheduler.step()
            train_metrics, _ = compute_metrics(evaluate(train_loader, self.model, self.config["uncertainty"], self.device))
            val_metrics, _ = compute_metrics(
                evaluate(validation_loader, self.model, self.config["uncertainty"], self.device)
            )
            print_sys(
                f"Epoch {epoch + 1}: train top-20-DE MSE {train_metrics['mse_de']:.4f}; "
                f"validation top-20-DE MSE {val_metrics['mse_de']:.4f}"
            )
            if val_metrics["mse_de"] < best_validation:
                best_validation = float(val_metrics["mse_de"])
                best_validation_overall = float(val_metrics["mse"])
                best_model = deepcopy(self.model)

        self.best_model = best_model
        self.best_val_score = float(best_validation)
        self.best_val_overall = float(best_validation_overall)
        print_sys("Training complete.")
