#!/usr/bin/env python3
"""Unified entry point for Graph-grounded Semantic Routing (GSR).

Executes the three-stage GSR pipeline in one command:
  1. Train the topology-aware graph-side backbone (GGE).
  2. Train the matched perturbation-track semantic-augmented path (GSA).
  3. Apply the label-free Evidence Gate in memory for bounded condition-wise residual routing.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gsr_core.config import (  # noqa: E402
    DEFAULT_GGE_METHOD,
    DEFAULT_GSA_METHOD,
    DEFAULT_GSR_METHOD,
    GGE_PRESET,
    GSA_PRESET,
    RunConfig,
    SystemaConfig,
)
from gsr_core.data import load_pert_data, resolve_dataset  # noqa: E402
from gsr_core.router import (  # noqa: E402
    route_from_exports,
    route_in_memory,
)
from gsr_core.systema_io import run_systema_evaluate_one  # noqa: E402
from gsr_core.trainer import (  # noqa: E402
    evaluate_branch_checkpoint,
    select_branch_by_validation,
    set_seed,
    train_branch,
    write_model_seed_selection_csv,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run GSR (train GGE + GSA + in-memory Evidence Gate routing).")
    p.add_argument(
        "--dataset",
        default="norman",
        help="Dataset name (norman, adamson, dixit, ReplogleK562_gwps, ReplogleRPE1_v2, XuKinetics2024).",
    )
    p.add_argument("--seed", type=int, default=1, help="Dataset split seed (1, 2, or 3).")
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional seed list for multi-seed --route_only runs (defaults to [--seed]).",
    )
    p.add_argument("--model_seed", type=int, default=None, help="Shared branch training RNG seed (defaults to --seed).")
    p.add_argument(
        "--gge_model_seed",
        type=int,
        default=None,
        help="Optional GGE training RNG seed selected by validation MSE (overrides --model_seed).",
    )
    p.add_argument(
        "--gsa_model_seed",
        type=int,
        default=None,
        help="Optional GSA training RNG seed selected by validation MSE (overrides --model_seed).",
    )
    seed_select_group = p.add_mutually_exclusive_group()
    seed_select_group.add_argument(
        "--model_seed_offsets",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Optional offsets for validation-based multi-seed selection "
            "(evaluates candidate model seeds [seed + offset for offset in offsets])."
        ),
    )
    seed_select_group.add_argument(
        "--candidate_model_seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional explicit candidate model seeds for validation-based branch selection.",
    )
    p.add_argument("--data_path", default="./data", help="GEARS / Systema processed data directory.")
    p.add_argument("--results_path", default="./results", help="Directory for checkpoints, snapshots, and CSVs.")
    p.add_argument(
        "--systema_results_dir",
        default=None,
        help="Directory for Systema post-pred/post-gt CSVs (defaults to --results_path).",
    )
    p.add_argument(
        "--systema_data_dir",
        default=None,
        help="Optional split h5ad root (needed only for offline --route_only or external --systema_eval_script).",
    )
    p.add_argument("--systema_dataset_name", default=None)
    p.add_argument("--systema_root", default=None, help="Optional external Systema root directory.")
    p.add_argument(
        "--systema_eval_script",
        default=None,
        help="Optional external evaluate_one.py override (built-in Systema evaluator is used by default).",
    )
    p.add_argument("--systema_eval_output_dir", default=None)
    p.add_argument("--strict_systema_eval", action="store_true")
    p.add_argument("--no_systema_eval", action="store_true")

    # Training hyperparameters
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--test_batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--device", default=None, help="e.g., cuda:0 or cpu (auto-detected if omitted).")
    p.add_argument("--cuda_visible_devices", default=None)

    # Method naming & semantic prior
    p.add_argument("--gge_method_name", default=DEFAULT_GGE_METHOD)
    p.add_argument("--gsa_method_name", default=DEFAULT_GSA_METHOD)
    p.add_argument("--gsr_method_name", default=None)
    p.add_argument("--gene2vec_path", default=None, help="Path to pre-aligned GenePT .npy prior.")
    p.add_argument("--retrieval_topk", type=int, default=5)

    # Structural propagation & TopoPE hyperparameters
    p.add_argument("--K", type=int, default=None, help="Multi-hop propagation depth K (default 5).")
    p.add_argument("--gamma", type=float, default=None, help="Multi-hop decay factor gamma in [0, 1] (default 0.8).")
    p.add_argument("--prune_threshold", type=float, default=None)
    p.add_argument("--pre_prune_threshold", type=float, default=None)
    p.add_argument("--pert_pre_prune", type=float, default=None)
    p.add_argument("--topo_scale_init", type=float, default=None)

    # Pipeline control
    p.add_argument(
        "--val_only",
        action="store_true",
        help="Train branches and report validation top-20-DE MSE only without touching the test split.",
    )
    p.add_argument("--route_only", action="store_true", help="Skip training and run Evidence Gate on existing exports.")
    p.add_argument("--knn", type=int, default=8, help="Top-k training-single anchors for perturbation-space cosine support.")
    p.add_argument("--graph_topk", type=int, default=5, help="Top-k training-single anchors for coexpression support.")
    return p.parse_args()


def build_presets(args: argparse.Namespace):
    overrides = {
        k: v
        for k, v in {
            "prop_K": args.K,
            "prop_gamma": args.gamma,
            "prune_threshold": args.prune_threshold,
            "pre_prune_threshold": args.pre_prune_threshold,
            "pert_pre_prune": args.pert_pre_prune,
            "topo_scale_init": args.topo_scale_init,
        }.items()
        if v is not None
    }
    gge = replace(
        GGE_PRESET,
        method_name=args.gge_method_name,
        **overrides,
    )
    gsa = replace(
        GSA_PRESET,
        method_name=args.gsa_method_name,
        gene2vec_path=args.gene2vec_path,
        retrieval_topk=args.retrieval_topk,
        **overrides,
    )
    return gge, gsa


def main() -> None:
    args = parse_args()
    if args.val_only and args.route_only:
        raise ValueError("--val_only and --route_only are mutually exclusive.")
    has_candidate_selection = args.model_seed_offsets is not None or args.candidate_model_seeds is not None
    if has_candidate_selection and args.route_only:
        raise ValueError("--model_seed_offsets / --candidate_model_seeds cannot be combined with --route_only.")
    if has_candidate_selection and any(
        x is not None for x in (args.model_seed, args.gge_model_seed, args.gsa_model_seed)
    ):
        raise ValueError(
            "--model_seed_offsets / --candidate_model_seeds cannot be combined with "
            "--model_seed, --gge_model_seed, or --gsa_model_seed."
        )
    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    spec = resolve_dataset(args.dataset, args.systema_dataset_name)
    systema_results = args.systema_results_dir or args.results_path
    sys_cfg = SystemaConfig(
        dataset_name=spec.systema_name,
        results_dir=systema_results,
        root=args.systema_root,
        eval_script=args.systema_eval_script,
        data_dir=args.systema_data_dir,
        eval_output_dir=args.systema_eval_output_dir,
        strict=args.strict_systema_eval,
        run_eval=not args.no_systema_eval,
    )
    gge_preset, gsa_preset = build_presets(args)
    routed_name = args.gsr_method_name or DEFAULT_GSR_METHOD

    Path(args.results_path).expanduser().resolve().mkdir(parents=True, exist_ok=True)
    Path(sys_cfg.results_dir).expanduser().resolve().mkdir(parents=True, exist_ok=True)

    # Offline route-only mode (supports single or multiple seeds)
    if args.route_only:
        seeds = args.seeds if args.seeds else [args.seed]
        for seed in seeds:
            route_from_exports(
                dataset=sys_cfg.dataset_name,
                seed=seed,
                systema_results_dir=sys_cfg.results_dir,
                internal_results_dir=args.results_path,
                systema_data_dir=args.systema_data_dir,
                gge_method=gge_preset.method_name,
                gsa_method=gsa_preset.method_name,
                routed_method=routed_name,
                knn=args.knn,
                graph_topk=args.graph_topk,
                systema_root=sys_cfg.root,
                systema_eval_script=sys_cfg.eval_script,
                systema_eval_output_dir=sys_cfg.eval_output_dir,
                strict_systema_eval=sys_cfg.strict,
                run_systema_eval=sys_cfg.run_eval,
            )
        return

    run_cfg = RunConfig(
        seed=args.seed,
        model_seed=args.model_seed,
        gge_model_seed=args.gge_model_seed,
        gsa_model_seed=args.gsa_model_seed,
        model_seed_offsets=tuple(args.model_seed_offsets) if args.model_seed_offsets is not None else None,
        candidate_model_seeds=tuple(args.candidate_model_seeds) if args.candidate_model_seeds is not None else None,
        dataset=args.dataset,
        data_path=args.data_path,
        results_path=args.results_path,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
    )
    candidate_seeds = run_cfg.resolve_candidate_model_seeds()

    # Load dataset once and share across GGE, GSA, and in-memory Evidence Gate routing.
    set_seed(run_cfg.seed)
    pert_data = load_pert_data(
        data_path=run_cfg.data_path,
        dataset=run_cfg.dataset,
        seed=run_cfg.seed,
        batch_size=run_cfg.batch_size,
        test_batch_size=run_cfg.test_batch_size,
    )

    if candidate_seeds is not None:
        gge_sel = select_branch_by_validation(run_cfg, gge_preset, candidate_seeds, pert_data=pert_data)
        gsa_sel = select_branch_by_validation(run_cfg, gsa_preset, candidate_seeds, pert_data=pert_data)
        write_model_seed_selection_csv(run_cfg.results_path, run_cfg.seed, [gge_sel, gsa_sel])
        if args.val_only:
            print(
                f"\n[GSR:val_only] seed={run_cfg.seed} | "
                f"GGE selected model_seed={gge_sel.selected.model_seed} "
                f"(val top-20-DE MSE={gge_sel.selected.best_val_top20_de_mse:.6f}) | "
                f"GSA selected model_seed={gsa_sel.selected.model_seed} "
                f"(val top-20-DE MSE={gsa_sel.selected.best_val_top20_de_mse:.6f})"
            )
            return
        gge_branch = evaluate_branch_checkpoint(
            run=run_cfg,
            preset=gge_preset,
            checkpoint_path=gge_sel.selected.checkpoint_path,
            pert_data=pert_data,
            systema=sys_cfg,
            export_systema=True,
            run_systema_eval=sys_cfg.run_eval,
            model_seed=gge_sel.selected.model_seed,
            best_val_mse_de=gge_sel.selected.best_val_top20_de_mse,
            best_val_mse_overall=gge_sel.selected.best_val_overall_mse,
        ).branch
        gsa_branch = evaluate_branch_checkpoint(
            run=run_cfg,
            preset=gsa_preset,
            checkpoint_path=gsa_sel.selected.checkpoint_path,
            pert_data=pert_data,
            systema=sys_cfg,
            export_systema=True,
            run_systema_eval=sys_cfg.run_eval,
            model_seed=gsa_sel.selected.model_seed,
            best_val_mse_de=gsa_sel.selected.best_val_top20_de_mse,
            best_val_mse_overall=gsa_sel.selected.best_val_overall_mse,
        ).branch
    else:
        if args.val_only:
            gge_res = train_branch(
                run=run_cfg,
                preset=gge_preset,
                pert_data=pert_data,
                evaluate_test=False,
                export_systema=False,
                run_systema_eval=False,
            )
            gsa_res = train_branch(
                run=run_cfg,
                preset=gsa_preset,
                pert_data=pert_data,
                evaluate_test=False,
                export_systema=False,
                run_systema_eval=False,
            )
            print(
                f"\n[GSR:val_only] seed={run_cfg.seed} | "
                f"GGE (model_seed={run_cfg.resolve_model_seed(gge_preset.name)}) "
                f"best val top-20-DE MSE={gge_res.best_val_mse_de:.6f} | "
                f"GSA (model_seed={run_cfg.resolve_model_seed(gsa_preset.name)}) "
                f"best val top-20-DE MSE={gsa_res.best_val_mse_de:.6f}"
            )
            return

        gge_branch = train_branch(
            run=run_cfg,
            preset=gge_preset,
            pert_data=pert_data,
            systema=sys_cfg,
            export_systema=True,
            run_systema_eval=sys_cfg.run_eval,
        ).branch
        gsa_branch = train_branch(
            run=run_cfg,
            preset=gsa_preset,
            pert_data=pert_data,
            systema=sys_cfg,
            export_systema=True,
            run_systema_eval=sys_cfg.run_eval,
        ).branch

    assert gge_branch is not None and gsa_branch is not None

    route_result = route_in_memory(
        gge=gge_branch,
        gsa=gsa_branch,
        adata=pert_data.adata,
        routed_method=routed_name,
        dataset_name=sys_cfg.dataset_name,
        results_dir=sys_cfg.results_dir,
        knn=args.knn,
        graph_topk=args.graph_topk,
    )
    if sys_cfg.run_eval:
        run_systema_evaluate_one(
            dataset_name=sys_cfg.dataset_name,
            method_name=route_result.method_name,
            seed=run_cfg.seed,
            results_dir=sys_cfg.results_dir,
            output_dir=sys_cfg.eval_output_dir,
            data_dir=sys_cfg.data_dir,
            systema_root=sys_cfg.root,
            eval_script=sys_cfg.eval_script,
            strict=sys_cfg.strict,
            adata=pert_data.adata,
            pred_df=route_result.pred_df,
            gt_df=route_result.gt_df,
        )


if __name__ == "__main__":
    main()
