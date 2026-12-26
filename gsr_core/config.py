from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


DEFAULT_GGE_METHOD = "gge_graphgrounded"
DEFAULT_GSA_METHOD = "gsa_semantic_pertcorr"
DEFAULT_GSR_METHOD = "gsr_evidence_gate"


@dataclass(frozen=True)
class RunConfig:
    seed: int = 1
    model_seed: int | None = None
    gge_model_seed: int | None = None
    gsa_model_seed: int | None = None
    model_seed_offsets: tuple[int, ...] | None = None
    candidate_model_seeds: tuple[int, ...] | None = None
    dataset: str = "norman"
    data_path: str = "./data"
    results_path: str = "./results"
    batch_size: int = 32
    test_batch_size: int = 128
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 5e-4
    device: str | None = None

    def resolve_model_seed(self, branch_name: str) -> int:
        if branch_name == "graph_side" and self.gge_model_seed is not None:
            return int(self.gge_model_seed)
        if branch_name == "semantic_augmented" and self.gsa_model_seed is not None:
            return int(self.gsa_model_seed)
        if self.model_seed is not None:
            return int(self.model_seed)
        return int(self.seed)

    def resolve_candidate_model_seeds(self) -> tuple[int, ...] | None:
        if self.model_seed_offsets is not None and self.candidate_model_seeds is not None:
            raise ValueError("--model_seed_offsets and --candidate_model_seeds are mutually exclusive.")
        if self.model_seed_offsets is not None:
            raw = [int(self.seed) + int(offset) for offset in self.model_seed_offsets]
        elif self.candidate_model_seeds is not None:
            raw = [int(seed) for seed in self.candidate_model_seeds]
        else:
            return None
        deduped = tuple(dict.fromkeys(raw))
        if not deduped:
            raise ValueError("Candidate model seed list must not be empty.")
        return deduped


@dataclass(frozen=True)
class SystemaConfig:
    dataset_name: str = "Norman2019"
    results_dir: str = "./results"
    root: str | None = None
    eval_script: str | None = None
    data_dir: str | None = None
    eval_output_dir: str | None = None
    strict: bool = False
    run_eval: bool = True

    @property
    def output_dir(self) -> Path:
        if self.eval_output_dir:
            return Path(self.eval_output_dir).expanduser().resolve()
        return Path(self.results_dir).expanduser().resolve() / "baseline_eval"


@dataclass(frozen=True)
class ExpertPreset:
    """Configuration for one response path (graph-side or semantic-augmented)."""

    name: str
    method_name: str
    hidden_size: int = 64
    num_go_gnn_layers: int = 1
    num_gene_gnn_layers: int = 1
    decoder_hidden_size: int = 16
    use_topology: bool = True
    prop_K: int = 5
    prop_gamma: float = 0.8
    prune_threshold: float = 1e-3
    pre_prune_threshold: float = 0.3
    pert_pre_prune: float = 0.0
    topo_scale_init: float = 0.05
    train_only_priors: bool = True
    use_gene2vec: bool = False
    gene2vec_path: str | None = None
    retrieval_topk: int = 5

    def with_overrides(self, **kwargs: Any) -> "ExpertPreset":
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})

    def model_kwargs(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "num_go_gnn_layers": self.num_go_gnn_layers,
            "num_gene_gnn_layers": self.num_gene_gnn_layers,
            "decoder_hidden_size": self.decoder_hidden_size,
            "use_topology": self.use_topology,
            "prop_K": self.prop_K,
            "prop_gamma": self.prop_gamma,
            "prune_threshold": self.prune_threshold,
            "pre_prune_threshold": self.pre_prune_threshold,
            "pert_pre_prune": self.pert_pre_prune,
            "topo_scale_init": self.topo_scale_init,
            "train_only_priors": self.train_only_priors,
            "use_gene2vec": self.use_gene2vec,
            "gene2vec_path": self.gene2vec_path,
            "retrieval_topk": self.retrieval_topk,
        }


GGE_PRESET = ExpertPreset(
    name="graph_side",
    method_name=DEFAULT_GGE_METHOD,
    use_gene2vec=False,
)

GSA_PRESET = ExpertPreset(
    name="semantic_augmented",
    method_name=DEFAULT_GSA_METHOD,
    use_gene2vec=True,
)
