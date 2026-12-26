"""Verification suite for the open-source GSR pipeline.

Tests structural priors (TopoPE + multi-hop perturbation graph + gamma=0 +
train-only isolation), Evidence Gate bounds & input-schema guard, per-branch
validation seed resolution, in-memory vs. offline route-only bit-for-bit parity,
built-in Systema perturbation-centered evaluator (allpert/control correlations,
RMSE, centroid accuracy), GenePT alias alignment, dual-track GEARS_Model buffer
registration & zero-init equivalence, and pandas-safe top-k graph filtering.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gsr_core.config import GGE_PRESET, GSA_PRESET, RunConfig  # noqa: E402
from gsr_core.evidence_gate import (  # noqa: E402
    ALLOWED_INPUT_COLUMNS,
    ALPHA_MAX,
    ALPHA_MIN,
    compute_evidence_gate,
    manifest_columns,
)
from gsr_core.router import (  # noqa: E402
    BranchOutput,
    RoutingSnapshot,
    route_from_exports,
    route_in_memory,
    save_routing_snapshot,
)
from gsr_core.structural_priors import compute_gene_topo_pe, compute_pert_rewired_graph  # noqa: E402
from gsr_core.systema_io import eval_path, evaluate_systema, post_pred_path, write_post_csvs  # noqa: E402
from scripts.prepare_genept_prior import align_genept  # noqa: E402


def _toy_adata(n_genes: int = 8) -> SimpleNamespace:
    rng = np.random.default_rng(42)
    n_train, n_test = 30, 15
    x_train = rng.normal(0.0, 1.0, size=(n_train, n_genes)).astype(np.float32)
    # Correlate gene 0 and gene 1 strongly in train only; invert in test to test train_only isolation.
    x_train[:, 1] = x_train[:, 0] * 0.95 + rng.normal(0.0, 0.1, size=n_train)
    x_test = rng.normal(0.0, 1.0, size=(n_test, n_genes)).astype(np.float32)
    x_test[:, 1] = -x_test[:, 0] * 0.95

    x = np.vstack([x_train, x_test])
    obs = pd.DataFrame(
        {
            "split": ["train"] * n_train + ["test"] * n_test,
            "condition": ["ctrl"] * 10 + ["G0+ctrl"] * 20 + ["G2+ctrl"] * n_test,
        }
    )
    var = pd.DataFrame({"gene_name": [f"G{i}" for i in range(n_genes)]})
    var.index = var["gene_name"]
    return SimpleNamespace(X=x, obs=obs, var=var, var_names=var.index, n_obs=x.shape[0])


def test_structural_priors_and_gamma_zero() -> None:
    adata = _toy_adata(n_genes=6)
    edges = np.array([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=np.int64)
    weights = np.ones(edges.shape[1], dtype=np.float32)

    topope, rew_idx, rew_w = compute_gene_topo_pe(
        adata, edges, num_genes=6, K=4, pre_prune_threshold=0.1, gamma=0.8, edge_weight=weights, train_only=True
    )
    assert topope.shape == (6, 4)
    assert torch.isfinite(topope).all()
    assert rew_idx.shape[0] == 2 and rew_w.numel() == rew_idx.shape[1]

    # Verify train_only ignores test cells completely
    adata_mut = _toy_adata(n_genes=6)
    adata_mut.X[30:] = 999.0
    topope_mut, _, _ = compute_gene_topo_pe(
        adata_mut, edges, num_genes=6, K=4, pre_prune_threshold=0.1, gamma=0.8, edge_weight=weights, train_only=True
    )
    assert torch.allclose(topope, topope_mut, atol=1e-6), "train_only=True leaked test cells!"

    # Verify perturbation graph handles OOV gene ('UNMEASURED') + gamma=0 retains 1-hop term (0^0 = 1)
    pert_list = ["G0", "G1", "G2", "UNMEASURED"]
    p_edges = np.array([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=np.int64)
    p_idx_g0, _ = compute_pert_rewired_graph(
        adata, p_edges, pert_list, K=5, gamma=0.0, prune_threshold=1e-4, train_only=True
    )
    assert p_idx_g0.shape[1] > 0, "gamma=0 must retain 1-hop edges via 0^0=1 convention"
    pairs = set(zip(p_idx_g0[0].tolist(), p_idx_g0[1].tolist()))
    assert (2, 3) in pairs and (3, 2) in pairs, "OOV gene fallback edge missing"


def _sample_evidence() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "seed": [1, 1, 1, 1],
            "condition": ["A+ctrl", "B+ctrl", "C+D", "E+F"],
            "n_train": [0, 0, 1, 2],
            "support_fraction": [0.0, 0.0, 0.5, 1.0],
            "graph_abspearson_topk_min": [0.10, 0.25, 0.55, 0.90],
            "gge_anchor_cos_topk_mean": [0.15, 0.30, 0.60, 0.85],
            "gsa_pert_correction_norm_min": [0.95, 0.10, 0.50, 0.20],
            "gsa_topk_sim_nonself_top1_mean": [0.90, 0.20, 0.55, 0.30],
        }
    )


def test_evidence_gate_and_seed_resolution() -> None:
    df = _sample_evidence()
    gate = compute_evidence_gate(df)

    # Bounded in [0.05, 0.85]
    assert gate["alpha"].between(ALPHA_MIN, ALPHA_MAX).all()
    assert "alpha" in manifest_columns(gate)

    # Weakest-support high-semantic condition gets higher alpha than fully-supported condition
    assert gate.loc[0, "alpha"] > gate.loc[3, "alpha"]

    # Strict input-column whitelist guard
    leaked_df = df.copy()
    leaked_df["test_score"] = 0.5
    raised = False
    try:
        compute_evidence_gate(leaked_df)
    except ValueError:
        raised = True
    assert raised, "Evidence Gate failed to reject non-schema column!"
    assert "test_score" not in ALLOWED_INPUT_COLUMNS

    # Per-branch validation-selected model_seed resolution
    cfg_default = RunConfig(seed=2)
    assert cfg_default.resolve_model_seed(GGE_PRESET.name) == 2
    assert cfg_default.resolve_model_seed(GSA_PRESET.name) == 2

    cfg_shared = RunConfig(seed=2, model_seed=12)
    assert cfg_shared.resolve_model_seed(GGE_PRESET.name) == 12
    assert cfg_shared.resolve_model_seed(GSA_PRESET.name) == 12

    cfg_indep = RunConfig(seed=2, model_seed=12, gge_model_seed=101, gsa_model_seed=202)
    assert cfg_indep.resolve_model_seed(GGE_PRESET.name) == 101
    assert cfg_indep.resolve_model_seed(GSA_PRESET.name) == 202


def test_builtin_systema_evaluator() -> None:
    import anndata as ad

    # Build a small controlled AnnData with both sparse and dense checks + top_non_dropout_de_20
    genes = [f"G{i}" for i in range(6)]
    ctrl = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32)
    tr_p1 = np.array([[2.0, 0.0, 0.5, 0.0, 0.0, 0.0]] * 3, dtype=np.float32)
    tr_p2 = np.array([[0.0, 2.0, 0.5, 0.0, 0.0, 0.0]] * 3, dtype=np.float32)
    te_p3 = np.array([[0.2, 0.4, 3.0, 1.5, -0.5, 0.1]] * 2, dtype=np.float32)
    te_p4 = np.array([[0.1, 0.2, -1.0, 0.5, 2.5, 0.3]] * 2, dtype=np.float32)

    X_dense = np.vstack([ctrl, tr_p1, tr_p2, te_p3, te_p4])
    obs = pd.DataFrame(
        {
            "split": ["train"] * 10 + ["test"] * 4,
            "control": [1] * 4 + [0] * 10,
            "condition": ["ctrl"] * 4 + ["G0+ctrl"] * 3 + ["G1+ctrl"] * 3 + ["G2+ctrl"] * 2 + ["G3+ctrl"] * 2,
            "condition_name": (
                ["C_ctrl_1"] * 4
                + ["C_G0+ctrl_1+1"] * 3
                + ["C_G1+ctrl_1+1"] * 3
                + ["C_G2+ctrl_1+1"] * 2
                + ["C_G3+ctrl_1+1"] * 2
            ),
        },
        index=[f"cell_{i}" for i in range(14)],
    )
    var = pd.DataFrame({"gene_name": genes}, index=[f"ENSG{i}" for i in range(6)])
    adata_sparse = ad.AnnData(X=sparse.csr_matrix(X_dense), obs=obs, var=var)
    adata_sparse.uns["top_non_dropout_de_20"] = {
        "C_G2+ctrl_1+1": np.array(["ENSG0", "ENSG2", "ENSG3", "ENSG4"]),
        "C_G3+ctrl_1+1": np.array(["ENSG1", "ENSG2", "ENSG4", "ENSG5"]),
    }
    adata_dense = ad.AnnData(X=X_dense.copy(), obs=obs.copy(), var=var.copy())
    adata_dense.uns["top_non_dropout_de_20"] = adata_sparse.uns["top_non_dropout_de_20"]

    gt_df = pd.DataFrame(
        {
            "condition": ["G2+ctrl", "G3+ctrl"],
            "n_train": [0, 0],
            **{g: [te_p3[0, i], te_p4[0, i]] for i, g in enumerate(genes)},
        }
    )
    pred_p3 = te_p3[0] + np.array([0.05, -0.05, 0.1, 0.0, 0.0, 0.0])
    pred_p4 = te_p4[0] + np.array([0.0, 0.1, -0.1, 0.05, -0.05, 0.0])
    pred_df = pd.DataFrame(
        {
            "condition": ["G2+ctrl", "G3+ctrl"],
            "n_train": [0, 0],
            **{g: [pred_p3[i], pred_p4[i]] for i, g in enumerate(genes)},
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "eval_out"
        res_sparse = evaluate_systema(
            dataset_name="Toy",
            method_name="gsr",
            seed=1,
            pred_df=pred_df,
            gt_df=gt_df,
            adata=adata_sparse,
            output_dir=out_dir,
            save_csv=True,
        )
        res_dense = evaluate_systema(
            dataset_name="Toy",
            method_name="gsr",
            seed=1,
            pred_df=pred_df,
            gt_df=gt_df,
            adata=adata_dense,
            save_csv=False,
        )
        assert eval_path(out_dir, "Toy", "gsr", 1).exists()
        for col in (
            "corr_20de_allpert",
            "corr_all_allpert",
            "corr_20de_control",
            "corr_all_control",
            "rmse_all",
            "centroid_accuracy",
        ):
            assert col in res_sparse.columns
            assert np.allclose(res_sparse[col].to_numpy(), res_dense[col].to_numpy(), atol=1e-12)

        # Verify exact Systema perturbation-centered reference: mean of train perturbation centroids (G0, G1)
        expected_pert_mean = 0.5 * (tr_p1[0] + tr_p2[0])
        de_idx_p3 = np.array([0, 2, 3, 4])
        exp_r20 = pearsonr((te_p3[0] - expected_pert_mean)[de_idx_p3], (pred_p3 - expected_pert_mean)[de_idx_p3])[0]
        exp_rall = pearsonr(te_p3[0] - expected_pert_mean, pred_p3 - expected_pert_mean)[0]
        exp_rmse = float(np.sqrt(np.mean((te_p3[0] - pred_p3) ** 2)))
        assert np.isclose(res_sparse.loc[0, "corr_20de_allpert"], exp_r20, atol=1e-12)
        assert np.isclose(res_sparse.loc[0, "corr_all_allpert"], exp_rall, atol=1e-12)
        assert np.isclose(res_sparse.loc[0, "rmse_all"], exp_rmse, atol=1e-12)
        assert np.allclose(res_sparse["centroid_accuracy"].to_numpy(), [1.0, 1.0])


def test_in_memory_and_offline_routing_parity() -> None:
    adata = _toy_adata(n_genes=6)
    pert_names = ["G0", "G1", "G2", "G3", "G4", "G5"]
    gene_list = pert_names[:]
    rng = np.random.default_rng(7)

    gge_snap = RoutingSnapshot(
        seed=1,
        method="gge",
        gene_list=gene_list,
        pert_names=pert_names,
        train_single_genes=["G0", "G1"],
        pert_track_final=rng.normal(size=(6, 8)).astype(np.float32),
    )
    gsa_snap = RoutingSnapshot(
        seed=1,
        method="gsa",
        gene_list=gene_list,
        pert_names=pert_names,
        train_single_genes=["G0", "G1"],
        pert_track_final=rng.normal(size=(6, 8)).astype(np.float32),
        gsa_pert_correction=rng.normal(size=(6, 8)).astype(np.float32),
        gsa_topk_sim=np.clip(rng.uniform(0.2, 0.9, size=(6, 5)), 0.0, 0.95).astype(np.float32),
    )

    conditions = ["G2+ctrl", "G3+ctrl", "G0+G4", "G0+G1"]
    n_trains = [0, 0, 1, 2]
    base_pred = pd.DataFrame(
        {
            "condition": conditions,
            "n_train": n_trains,
            "G0": [1.0, 2.0, 3.0, 4.0],
            "G1": [2.0, 3.0, 4.0, 5.0],
            "G2": [0.5, 1.5, 2.5, 3.5],
        }
    )
    sem_pred = base_pred.copy()
    sem_pred[["G0", "G1", "G2"]] += 2.0
    gt_df = base_pred.copy()

    gge_branch = BranchOutput("gge", 1, base_pred, gt_df, gge_snap)
    gsa_branch = BranchOutput("gsa", 1, sem_pred, gt_df, gsa_snap)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mem_dir = root / "in_memory"
        off_dir = root / "offline"

        # 1. In-memory routing
        mem_res = route_in_memory(
            gge=gge_branch,
            gsa=gsa_branch,
            adata=adata,
            routed_method="gsr",
            dataset_name="Toy",
            results_dir=mem_dir,
        )
        expected = base_pred.iloc[:, 2:].to_numpy() + mem_res.manifest_df["alpha"].to_numpy()[:, None] * 2.0
        assert np.allclose(mem_res.pred_df.iloc[:, 2:].to_numpy(), expected)

        # 2. Export branch artifacts and run offline route_from_exports
        write_post_csvs(base_pred, gt_df, off_dir, "Toy", 1, "gge")
        write_post_csvs(sem_pred, gt_df, off_dir, "Toy", 1, "gsa")
        save_routing_snapshot(gge_snap, off_dir)
        save_routing_snapshot(gsa_snap, off_dir)

        off_res = route_from_exports(
            dataset="Toy",
            seed=1,
            systema_results_dir=off_dir,
            internal_results_dir=off_dir,
            adata=adata,
            gge_method="gge",
            gsa_method="gsa",
            routed_method="gsr",
            run_systema_eval=False,
        )
        assert np.allclose(
            mem_res.manifest_df["alpha"].to_numpy(),
            off_res.manifest_df["alpha"].to_numpy(),
            atol=1e-12,
        )
        assert np.allclose(
            mem_res.pred_df.iloc[:, 2:].to_numpy(),
            pd.read_csv(post_pred_path(off_dir, "Toy", 1, "gsr")).iloc[:, 2:].to_numpy(),
            atol=1e-12,
        )


def test_genept_alias_alignment() -> None:
    genept = {"TP53": [1.0, 2.0, 3.0], "BRCA-1": [4.0, 5.0, 6.0]}
    mat, mask, _, counts = align_genept(["TP53", "brca1", "UNKNOWN_GENE"], genept, raw_dim=3)
    assert mat.shape == (3, 3)
    assert mask.tolist() == [True, True, False]
    assert counts["exact"] == 1 and counts["compact"] == 1 and counts["missing"] == 1


def test_dense_coexpression_and_topk_edges() -> None:
    from gears.utils import _topk_edges_per_target, get_coexpression_network_from_train

    adata = _toy_adata(n_genes=6)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "toy").mkdir(parents=True, exist_ok=True)
        df = get_coexpression_network_from_train(
            adata=adata,
            threshold=0.0,
            k=2,
            data_path=tmp,
            data_name="toy",
            split="simulation",
            seed=1,
            train_gene_set_size=0.75,
            set2conditions={"train": ["ctrl", "G0+ctrl"]},
            train_all_cells=True,
        )
        assert not df.empty and set(df.columns) == {"source", "target", "importance"}

    edges_df = pd.DataFrame(
        {
            "source": ["A", "B", "C", "D", "A", "B"],
            "target": ["T1", "T1", "T1", "T1", "T2", "T2"],
            "importance": [0.1, 0.9, 0.5, 0.7, 0.3, 0.8],
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        top = _topk_edges_per_target(edges_df, k=1)
    assert not any(issubclass(w.category, FutureWarning) for w in caught)
    assert set(top.columns) == {"source", "target", "importance"}
    t1 = top[top["target"] == "T1"].sort_values("importance", ascending=False)
    assert t1["source"].tolist() == ["B", "D"]


def test_gears_model_buffers_and_zero_init_equivalence() -> None:
    from gears.model import GEARS_Model

    num_genes, num_perts, hidden = 6, 5, 16
    co_edges = torch.tensor([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]], dtype=torch.long)
    co_weights = torch.ones(co_edges.shape[1], dtype=torch.float32)
    go_edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    go_weights = torch.ones(go_edges.shape[1], dtype=torch.float32)
    topo_pe = torch.randn(num_genes, 4)

    base_args = {
        "num_genes": num_genes,
        "num_perts": num_perts,
        "hidden_size": hidden,
        "uncertainty": False,
        "num_go_gnn_layers": 1,
        "num_gene_gnn_layers": 1,
        "no_perturb": False,
        "use_topology": True,
        "topo_pe": topo_pe,
        "G_sim_rewired": go_edges.clone(),
        "G_sim_rewired_weight": go_weights.clone(),
        "G_coexpress": co_edges,
        "G_coexpress_weight": co_weights,
        "G_go": go_edges,
        "G_go_weight": go_weights,
        "device": "cpu",
    }
    gsa_args = {
        **base_args,
        "g2v_gene": torch.randn(num_genes, 12),
        "g2v_pert": torch.randn(num_perts, 12),
    }

    torch.manual_seed(123)
    model_gge = GEARS_Model(base_args).eval()
    torch.manual_seed(123)
    model_gsa = GEARS_Model(gsa_args).eval()

    # Verify all 7 graph / TopoPE tensors are registered buffers for safe .to(device)
    expected_buffers = {
        "G_coexpress",
        "G_coexpress_weight",
        "G_sim",
        "G_sim_weight",
        "topo_pe",
        "G_sim_rewired",
        "G_sim_rewired_weight",
    }
    assert expected_buffers.issubset(set(dict(model_gge.named_buffers()).keys()))
    model_gge = model_gge.to("cpu")
    for name in expected_buffers:
        assert dict(model_gge.named_buffers())[name].device == model_gge.gene_emb.weight.device

    batch = SimpleNamespace(
        x=torch.randn(2 * num_genes, 1),
        batch=torch.tensor([0] * num_genes + [1] * num_genes, dtype=torch.long),
        pert_idx=[[0, 2], [1, -1]],
    )
    with torch.no_grad():
        out_gge = model_gge(batch)
        out_gsa = model_gsa(batch)

    assert out_gge.shape == (2, num_genes)
    assert torch.isfinite(out_gge).all()
    assert torch.allclose(out_gge, out_gsa, atol=1e-6), "Zero-initialized GSA must match GGE at initialization."


def test_val_only_never_touches_test_loader() -> None:
    import anndata as ad
    from gsr_core.trainer import train_branch

    class _ForbiddenTestLoader:
        def __iter__(self):
            raise AssertionError("val_only (evaluate_test=False) must never iterate test_loader!")

    n_genes = 4
    genes = [f"G{i}" for i in range(n_genes)]
    x = np.zeros((6, n_genes), dtype=np.float32)
    x[2:4, 0] = 1.0
    x[4:6, 1] = 1.0
    obs = pd.DataFrame(
        {
            "split": ["train", "train", "train", "train", "val", "val"],
            "condition": ["ctrl", "ctrl", "G0+ctrl", "G0+ctrl", "G1+ctrl", "G1+ctrl"],
            "condition_name": ["C_ctrl", "C_ctrl", "C_G0", "C_G0", "C_G1", "C_G1"],
        }
    )
    var = pd.DataFrame({"gene_name": genes}, index=genes)
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.uns["non_zeros_gene_idx"] = {"C_G0": np.array([0, 1]), "C_G1": np.array([0, 1])}

    def _make_batch(pert_idx: int, cond: str):
        return SimpleNamespace(
            x=torch.zeros(2 * n_genes, 1),
            y=torch.ones(2, n_genes) * 0.5,
            batch=torch.tensor([0] * n_genes + [1] * n_genes, dtype=torch.long),
            pert_idx=[[pert_idx], [pert_idx]],
            pert=[cond, cond],
            de_idx=[[0, 1], [0, 1]],
            to=lambda _dev: None,
        )

    co_edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    co_w = torch.ones(4, dtype=torch.float32)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "toy").mkdir(parents=True, exist_ok=True)
        pert_data = SimpleNamespace(
            dataloader={
                "train_loader": [_make_batch(0, "G0+ctrl")],
                "val_loader": [_make_batch(1, "G1+ctrl")],
                "test_loader": _ForbiddenTestLoader(),
            },
            adata=adata,
            node_map={g: i for i, g in enumerate(genes)},
            node_map_pert={g: i for i, g in enumerate(genes)},
            data_path=tmp,
            dataset_name="toy",
            split="simulation",
            seed=1,
            train_gene_set_size=0.75,
            set2conditions={"train": ["ctrl", "G0+ctrl"], "val": ["G1+ctrl"], "test": []},
            default_pert_graph=False,
            gene_names=pd.Series(genes),
            pert_names=np.array(genes),
        )
        # Pre-seed custom GO files so make_GO reads local CSV directly without external pickles
        go_df = pd.DataFrame({"source": ["G0", "G1"], "target": ["G1", "G0"], "importance": [0.5, 0.5]})
        go_df.to_csv(Path(tmp) / "go_essential_toy.csv", index=False)
        go_df.to_csv(Path(tmp) / "go_essential_toy_all_genes.csv", index=False)

        run_cfg = RunConfig(seed=1, gge_model_seed=77, data_path=tmp, results_path=tmp, epochs=1, device="cpu")
        res = train_branch(
            run=run_cfg,
            preset=GGE_PRESET,
            pert_data=pert_data,
            evaluate_test=False,
            export_systema=False,
            run_systema_eval=False,
        )
        assert res.branch is None and res.test_metrics is None
        assert np.isfinite(res.best_val_mse_de)
        assert np.isfinite(res.best_val_mse_overall)
        assert res.model_path.exists()
        assert res.model_path.name == f"{GGE_PRESET.method_name}_seed1_ms77.pt"


def test_multi_candidate_validation_selection_and_checkpoint_loading() -> None:
    import anndata as ad
    from gsr_core.config import SystemaConfig
    from gsr_core.trainer import (
        SELECTION_CSV_COLUMNS,
        CandidateRecord,
        choose_best_candidate,
        evaluate_branch_checkpoint,
        select_branch_by_validation,
        train_branch,
        write_model_seed_selection_csv,
    )

    # 1. Config candidate-seed resolution & mutual exclusivity
    assert RunConfig(seed=2, model_seed_offsets=(100, 200, 300, 400)).resolve_candidate_model_seeds() == (
        102,
        202,
        302,
        402,
    )
    assert RunConfig(seed=2, candidate_model_seeds=(11, 22, 11)).resolve_candidate_model_seeds() == (11, 22)
    assert RunConfig(seed=2).resolve_candidate_model_seeds() is None
    raised = False
    try:
        RunConfig(seed=1, model_seed_offsets=(100,), candidate_model_seeds=(101,)).resolve_candidate_model_seeds()
    except ValueError:
        raised = True
    assert raised, "model_seed_offsets and candidate_model_seeds must be mutually exclusive."

    # 2. Exact full-precision tie-breaking: (val_top20_de_mse, val_overall_mse, model_seed)
    tie_records = [
        CandidateRecord("graph_side", "gge", 1, 301, 0.20, 0.05, False, "c301.pt"),
        CandidateRecord("graph_side", "gge", 1, 201, 0.20, 0.04, False, "c201.pt"),
        CandidateRecord("graph_side", "gge", 1, 101, 0.20, 0.04, False, "c101.pt"),
    ]
    tie_winner = choose_best_candidate(tie_records)
    assert tie_winner.model_seed == 101
    assert [r.selected for r in tie_records] == [False, False, True]

    # 3. Leakage-free multi-candidate selection + direct checkpoint loading parity
    class _ForbiddenTestLoader:
        def __iter__(self):
            raise AssertionError("Candidate validation search must never iterate test_loader!")

    n_genes = 4
    genes = [f"G{i}" for i in range(n_genes)]
    x = np.zeros((8, n_genes), dtype=np.float32)
    x[2:4, 0] = 1.0
    x[4:6, 1] = 1.0
    x[6:8, 2] = 1.0
    obs = pd.DataFrame(
        {
            "split": ["train", "train", "train", "train", "val", "val", "test", "test"],
            "condition": ["ctrl", "ctrl", "G0+ctrl", "G0+ctrl", "G1+ctrl", "G1+ctrl", "G2+ctrl", "G2+ctrl"],
            "condition_name": ["C_ctrl", "C_ctrl", "C_G0", "C_G0", "C_G1", "C_G1", "C_G2", "C_G2"],
        }
    )
    var = pd.DataFrame({"gene_name": genes}, index=genes)
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.uns["non_zeros_gene_idx"] = {
        "C_G0": np.array([0, 1]),
        "C_G1": np.array([0, 1]),
        "C_G2": np.array([0, 1]),
    }

    def _make_batch(pert_idx: int, cond: str):
        return SimpleNamespace(
            x=torch.zeros(2 * n_genes, 1),
            y=torch.ones(2, n_genes) * 0.5,
            batch=torch.tensor([0] * n_genes + [1] * n_genes, dtype=torch.long),
            pert_idx=[[pert_idx], [pert_idx]],
            pert=[cond, cond],
            de_idx=[[0, 1], [0, 1]],
            to=lambda _dev: None,
        )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "toy").mkdir(parents=True, exist_ok=True)
        go_df = pd.DataFrame({"source": ["G0", "G1", "G2"], "target": ["G1", "G0", "G0"], "importance": [0.5, 0.5, 0.5]})
        go_df.to_csv(root / "go_essential_toy.csv", index=False)
        go_df.to_csv(root / "go_essential_toy_all_genes.csv", index=False)

        genept_path = root / "toy_genept.npy"
        np.save(genept_path, np.linspace(-1.0, 1.0, n_genes * 8, dtype=np.float32).reshape(n_genes, 8))
        np.save(root / "toy_genept_coverage_mask.npy", np.ones(n_genes, dtype=bool))

        pert_data = SimpleNamespace(
            dataloader={
                "train_loader": [_make_batch(0, "G0+ctrl")],
                "val_loader": [_make_batch(1, "G1+ctrl")],
                "test_loader": _ForbiddenTestLoader(),
            },
            adata=adata,
            node_map={g: i for i, g in enumerate(genes)},
            node_map_pert={g: i for i, g in enumerate(genes)},
            data_path=str(root),
            dataset_name="toy",
            split="simulation",
            seed=1,
            train_gene_set_size=0.75,
            set2conditions={"train": ["ctrl", "G0+ctrl"], "val": ["G1+ctrl"], "test": ["G2+ctrl"]},
            default_pert_graph=False,
            gene_names=pd.Series(genes),
            pert_names=np.array(genes),
        )

        run_cfg = RunConfig(
            seed=1,
            model_seed_offsets=(100, 200),
            data_path=str(root),
            results_path=str(root / "results"),
            epochs=1,
            device="cpu",
        )
        candidate_seeds = run_cfg.resolve_candidate_model_seeds()
        assert candidate_seeds == (101, 201)

        gsa_preset = GSA_PRESET.with_overrides(gene2vec_path=str(genept_path))
        gge_sel = select_branch_by_validation(run_cfg, GGE_PRESET, candidate_seeds, pert_data=pert_data)
        gsa_sel = select_branch_by_validation(run_cfg, gsa_preset, candidate_seeds, pert_data=pert_data)

        csv_file = write_model_seed_selection_csv(run_cfg.results_path, run_cfg.seed, [gge_sel, gsa_sel])
        assert csv_file.name == "model_seed_selection_seed1.csv" and csv_file.exists()
        sel_df = pd.read_csv(csv_file)
        assert list(sel_df.columns) == SELECTION_CSV_COLUMNS
        assert len(sel_df) == 4
        for branch_name, sel in [("graph_side", gge_sel), ("semantic_augmented", gsa_sel)]:
            sub = sel_df[sel_df["branch"] == branch_name]
            assert int(sub["selected"].sum()) == 1
            best_row = sub.sort_values(["best_val_top20_de_mse", "best_val_overall_mse", "model_seed"]).iloc[0]
            assert bool(best_row["selected"])
            assert int(best_row["model_seed"]) == sel.selected.model_seed
            assert Path(str(best_row["checkpoint_path"])).exists()

        # Now enable test_loader and verify direct checkpoint load matches training that winning seed directly
        pert_data.dataloader["test_loader"] = [_make_batch(2, "G2+ctrl")]
        sys_cfg = SystemaConfig(dataset_name="Toy", results_dir=str(root / "results"), run_eval=False)

        for preset, sel in [(GGE_PRESET, gge_sel), (gsa_preset, gsa_sel)]:
            loaded_res = evaluate_branch_checkpoint(
                run=run_cfg,
                preset=preset,
                checkpoint_path=sel.selected.checkpoint_path,
                pert_data=pert_data,
                systema=sys_cfg,
                export_systema=True,
                run_systema_eval=False,
                model_seed=sel.selected.model_seed,
                best_val_mse_de=sel.selected.best_val_top20_de_mse,
                best_val_mse_overall=sel.selected.best_val_overall_mse,
            )
            direct_run = RunConfig(
                seed=1,
                model_seed=sel.selected.model_seed,
                data_path=str(root),
                results_path=str(root / "direct_ref"),
                epochs=1,
                device="cpu",
            )
            direct_res = train_branch(
                run=direct_run,
                preset=preset,
                pert_data=pert_data,
                systema=SystemaConfig(dataset_name="Toy", results_dir=str(root / "direct_ref"), run_eval=False),
                evaluate_test=True,
                export_systema=False,
                run_systema_eval=False,
            )
            assert loaded_res.branch is not None and direct_res.branch is not None
            assert np.allclose(
                loaded_res.branch.pred_df.iloc[:, 2:].to_numpy(),
                direct_res.branch.pred_df.iloc[:, 2:].to_numpy(),
                atol=1e-6,
            ), f"Loaded checkpoint predictions diverged from winning candidate for {preset.name}!"
            assert post_pred_path(root / "results", "Toy", 1, preset.method_name).exists()


def main() -> None:
    test_structural_priors_and_gamma_zero()
    test_evidence_gate_and_seed_resolution()
    test_builtin_systema_evaluator()
    test_in_memory_and_offline_routing_parity()
    test_genept_alias_alignment()
    test_dense_coexpression_and_topk_edges()
    test_gears_model_buffers_and_zero_init_equivalence()
    test_val_only_never_touches_test_loader()
    test_multi_candidate_validation_selection_and_checkpoint_loading()
    print("All GSR open-source verification tests passed!")


if __name__ == "__main__":
    main()
