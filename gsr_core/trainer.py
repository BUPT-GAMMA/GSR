"""Training, validation-based model selection, and checkpoint evaluation for GSR branches."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import gc
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from gears import GEARS
from gears.inference import compute_metrics, evaluate

from .config import ExpertPreset, RunConfig, SystemaConfig
from .data import load_pert_data
from .router import BranchOutput, extract_routing_snapshot, save_routing_snapshot
from .systema_io import build_post_frames, run_systema_evaluate_one, write_post_csvs


SELECTION_CSV_COLUMNS = [
    "branch",
    "method_name",
    "split_seed",
    "model_seed",
    "best_val_top20_de_mse",
    "best_val_overall_mse",
    "selected",
    "checkpoint_path",
]


@dataclass
class BranchTrainResult:
    preset: ExpertPreset
    branch: BranchOutput | None
    model_path: Path
    snapshot_path: Path | None
    best_val_mse_de: float
    test_metrics: dict | None
    post_pred_path: Path | None
    post_gt_path: Path | None
    best_val_mse_overall: float = float("inf")
    model_seed: int = 1


@dataclass
class CandidateRecord:
    branch: str
    method_name: str
    split_seed: int
    model_seed: int
    best_val_top20_de_mse: float
    best_val_overall_mse: float
    selected: bool
    checkpoint_path: str


@dataclass
class BranchSelectionResult:
    preset: ExpertPreset
    selected: CandidateRecord
    candidates: list[CandidateRecord]


def get_available_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _release_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_state_dict(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def model_path_for(run: RunConfig, preset: ExpertPreset) -> Path:
    output_dir = Path(run.results_path).expanduser().resolve() / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_model_seed = run.resolve_model_seed(preset.name)
    return output_dir / f"{preset.method_name}_seed{run.seed}_ms{effective_model_seed}.pt"


def selection_csv_path(results_path: str | Path, split_seed: int) -> Path:
    output_dir = Path(results_path).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"model_seed_selection_seed{int(split_seed)}.csv"


def _candidate_rank_key(record: CandidateRecord) -> tuple[float, float, int]:
    val_de = float(record.best_val_top20_de_mse)
    val_overall = float(record.best_val_overall_mse)
    return (
        val_de if np.isfinite(val_de) else float("inf"),
        val_overall if np.isfinite(val_overall) else float("inf"),
        int(record.model_seed),
    )


def choose_best_candidate(candidates: Sequence[CandidateRecord]) -> CandidateRecord:
    """Select the unique best candidate by ascending (val top-20-DE MSE, val overall MSE, model_seed)."""
    if not candidates:
        raise ValueError("Cannot select best candidate from an empty candidate list.")
    winner = min(candidates, key=_candidate_rank_key)
    for rec in candidates:
        rec.selected = rec is winner
    return winner


def write_model_seed_selection_csv(
    results_path: str | Path,
    split_seed: int,
    selections: Sequence[BranchSelectionResult],
) -> Path:
    rows = [asdict(rec) for sel in selections for rec in sel.candidates]
    df = pd.DataFrame(rows, columns=SELECTION_CSV_COLUMNS)
    out_path = selection_csv_path(results_path, split_seed)
    df.to_csv(out_path, index=False)
    print(f"[GSR:select] Saved validation model selection table -> {out_path}")
    return out_path


def _evaluate_and_export_branch(
    *,
    run: RunConfig,
    preset: ExpertPreset,
    model: GEARS,
    pert_data: Any,
    checkpoint: Path,
    device: torch.device,
    systema: SystemaConfig | None,
    export_systema: bool,
    run_systema_eval: bool,
    effective_model_seed: int,
    best_val_mse_de: float,
    best_val_mse_overall: float,
) -> BranchTrainResult:
    test_res = evaluate(model.dataloader["test_loader"], model.best_model, False, device)
    test_metrics, _ = compute_metrics(test_res)
    print(f"[GSR:train] Test internal top-20-DE MSE: {test_metrics['mse_de']:.6f}")

    pred_df, gt_df = build_post_frames(test_res, pert_data)
    snapshot = extract_routing_snapshot(model, preset.method_name, run.seed)
    snap_path = save_routing_snapshot(snapshot, run.results_path)

    post_pred = post_gt = None
    if export_systema and systema is not None:
        post_pred, post_gt = write_post_csvs(
            pred_df,
            gt_df,
            systema.results_dir,
            systema.dataset_name,
            run.seed,
            preset.method_name,
        )
        print(f"[SystemaExport] {preset.method_name}: {len(pred_df)} conditions -> {post_pred}")
        if systema.run_eval and run_systema_eval:
            run_systema_evaluate_one(
                dataset_name=systema.dataset_name,
                method_name=preset.method_name,
                seed=run.seed,
                results_dir=systema.results_dir,
                output_dir=systema.eval_output_dir,
                data_dir=systema.data_dir,
                systema_root=systema.root,
                eval_script=systema.eval_script,
                strict=systema.strict,
                adata=pert_data.adata,
                pred_df=pred_df,
                gt_df=gt_df,
            )

    return BranchTrainResult(
        preset=preset,
        branch=BranchOutput(
            method_name=preset.method_name,
            seed=run.seed,
            pred_df=pred_df,
            gt_df=gt_df,
            snapshot=snapshot,
        ),
        model_path=checkpoint,
        snapshot_path=snap_path,
        best_val_mse_de=float(best_val_mse_de),
        test_metrics=test_metrics,
        post_pred_path=post_pred,
        post_gt_path=post_gt,
        best_val_mse_overall=float(best_val_mse_overall),
        model_seed=int(effective_model_seed),
    )


def train_branch(
    run: RunConfig,
    preset: ExpertPreset,
    *,
    pert_data: Any | None = None,
    systema: SystemaConfig | None = None,
    evaluate_test: bool = True,
    export_systema: bool = True,
    run_systema_eval: bool = False,
) -> BranchTrainResult:
    """Train one response path and select best checkpoint by validation top-20-DE MSE.

    When ``evaluate_test=False`` (``--val_only`` or candidate search), returns
    validation metrics and checkpoint path without touching ``test_loader``.
    """
    device = get_available_device(run.device)
    if pert_data is None:
        set_seed(run.seed)
        pert_data = load_pert_data(
            data_path=run.data_path,
            dataset=run.dataset,
            seed=run.seed,
            batch_size=run.batch_size,
            test_batch_size=run.test_batch_size,
        )

    effective_model_seed = run.resolve_model_seed(preset.name)
    set_seed(effective_model_seed)

    print(
        f"\n[GSR:train] Initializing {preset.name} ({preset.method_name}, "
        f"model_seed={effective_model_seed}) on {device}"
    )
    model = GEARS(pert_data, device)
    model.model_initialize(**preset.model_kwargs())

    print(f"[GSR:train] Training {preset.method_name} for {run.epochs} epochs")
    start = time.time()
    model.train(epochs=run.epochs, lr=run.lr, weight_decay=run.weight_decay)
    best_val_de = float(model.best_val_score)
    best_val_overall = float(model.best_val_overall)
    print(
        f"[GSR:train] Finished in {time.time() - start:.1f}s "
        f"(best validation top-20-DE MSE: {best_val_de:.6f}, overall MSE: {best_val_overall:.6f})"
    )

    checkpoint = model_path_for(run, preset)
    torch.save(model.best_model.state_dict(), checkpoint)

    if not evaluate_test:
        del model
        _release_memory(device)
        return BranchTrainResult(
            preset=preset,
            branch=None,
            model_path=checkpoint,
            snapshot_path=None,
            best_val_mse_de=best_val_de,
            test_metrics=None,
            post_pred_path=None,
            post_gt_path=None,
            best_val_mse_overall=best_val_overall,
            model_seed=effective_model_seed,
        )

    try:
        return _evaluate_and_export_branch(
            run=run,
            preset=preset,
            model=model,
            pert_data=pert_data,
            checkpoint=checkpoint,
            device=device,
            systema=systema,
            export_systema=export_systema,
            run_systema_eval=run_systema_eval,
            effective_model_seed=effective_model_seed,
            best_val_mse_de=best_val_de,
            best_val_mse_overall=best_val_overall,
        )
    finally:
        del model
        _release_memory(device)


def select_branch_by_validation(
    run: RunConfig,
    preset: ExpertPreset,
    candidate_model_seeds: Sequence[int],
    *,
    pert_data: Any,
) -> BranchSelectionResult:
    """Train candidate initializations and select the best checkpoint strictly on validation MSE.

    Test data is never iterated or evaluated during candidate selection.
    """
    candidates_list = list(dict.fromkeys(int(s) for s in candidate_model_seeds))
    if not candidates_list:
        raise ValueError("candidate_model_seeds must contain at least one seed.")

    records: list[CandidateRecord] = []
    for candidate_seed in candidates_list:
        candidate_run = replace(
            run,
            model_seed=candidate_seed,
            gge_model_seed=None,
            gsa_model_seed=None,
        )
        res = train_branch(
            run=candidate_run,
            preset=preset,
            pert_data=pert_data,
            evaluate_test=False,
            export_systema=False,
            run_systema_eval=False,
        )
        records.append(
            CandidateRecord(
                branch=preset.name,
                method_name=preset.method_name,
                split_seed=int(run.seed),
                model_seed=int(candidate_seed),
                best_val_top20_de_mse=float(res.best_val_mse_de),
                best_val_overall_mse=float(res.best_val_mse_overall),
                selected=False,
                checkpoint_path=str(res.model_path),
            )
        )

    winner = choose_best_candidate(records)
    print(
        f"[GSR:select] {preset.name} ({preset.method_name}, split_seed={run.seed}): "
        f"selected model_seed={winner.model_seed} "
        f"(val top-20-DE MSE={winner.best_val_top20_de_mse:.6f}, "
        f"overall MSE={winner.best_val_overall_mse:.6f}) -> {winner.checkpoint_path}"
    )
    return BranchSelectionResult(preset=preset, selected=winner, candidates=records)


def evaluate_branch_checkpoint(
    run: RunConfig,
    preset: ExpertPreset,
    checkpoint_path: str | Path,
    *,
    pert_data: Any,
    systema: SystemaConfig | None = None,
    export_systema: bool = True,
    run_systema_eval: bool = False,
    model_seed: int | None = None,
    best_val_mse_de: float = float("nan"),
    best_val_mse_overall: float = float("nan"),
) -> BranchTrainResult:
    """Load a winning branch checkpoint directly (no retraining) and run test evaluation + export."""
    ckpt = Path(checkpoint_path).expanduser().resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"Selected branch checkpoint not found: {ckpt}")

    device = get_available_device(run.device)
    effective_model_seed = int(model_seed) if model_seed is not None else run.resolve_model_seed(preset.name)
    print(
        f"\n[GSR:eval] Loading selected {preset.name} checkpoint "
        f"(model_seed={effective_model_seed}) <- {ckpt}"
    )

    model = GEARS(pert_data, device)
    model.model_initialize(**preset.model_kwargs())
    state_dict = _load_state_dict(ckpt, device)
    model.best_model.load_state_dict(state_dict)
    model.best_model.eval()

    try:
        return _evaluate_and_export_branch(
            run=run,
            preset=preset,
            model=model,
            pert_data=pert_data,
            checkpoint=ckpt,
            device=device,
            systema=systema,
            export_systema=export_systema,
            run_systema_eval=run_systema_eval,
            effective_model_seed=effective_model_seed,
            best_val_mse_de=best_val_mse_de,
            best_val_mse_overall=best_val_mse_overall,
        )
    finally:
        del model
        _release_memory(device)
