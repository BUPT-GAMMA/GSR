# Graph-grounded Semantic Routing (GSR)

Official PyTorch implementation of **When Should Gene Semantics Correct Graph-Based Perturbation Predictions?** (AAAI 2027).

GSR formulates graph–semantic integration for single-cell genetic perturbation prediction as a **condition-wise reliability-control problem**:

1. **Graph-grounded Backbone (`GGE`)**: Builds a training-split coexpression graph for the gene track, injects column-standardized $K$-hop **TopoPE** structural signatures, and constructs a decayed multi-hop perturbation graph $\widetilde{A}_{\mathrm{pert}}$ ($\gamma \in [0,1]$, $0^0 = 1$).
2. **Semantic Perturbation Augmentation (`GSA`)**: Maps frozen **GenePT** gene-function embeddings through a **zero-initialized** MLP translator exclusively into the perturbation track while keeping the basal gene-state path unchanged.
3. **Label-free Evidence Gate (`GSR`)**: Computes a bounded condition-level admission coefficient $\alpha_c \in [0.05, 0.85]$ from four label-free signals ($s_c, q_c^{\mathrm{graph}}, q_c^{\mathrm{sem}}, q_c^{\mathrm{corr}}$) without observing test responses:
   $$\widehat{\boldsymbol\mu}_c^{\mathrm{GSR}} = \widehat{\boldsymbol\mu}_c^{\mathrm{base}} + \alpha_c\left(\widehat{\boldsymbol\mu}_c^{\mathrm{sem}} - \widehat{\boldsymbol\mu}_c^{\mathrm{base}}\right).$$

---

## Repository Structure

```text
.
├── run_gsr.py                      # Unified entry point (train GGE + GSA + in-memory routing + eval)
├── gsr_core/
│   ├── config.py                   # Model hyperparameters & GGE/GSA presets
│   ├── data.py                     # 6 benchmark loaders (Norman, Adamson, Dixit, K562, RPE1, Xu)
│   ├── structural_priors.py        # Training-split TopoPE & multi-hop perturbation graph construction
│   ├── evidence_gate.py            # Label-free Evidence Gate for condition-wise residual routing
│   ├── router.py                   # Unified in-memory & offline residual routing + manifest export
│   ├── trainer.py                  # Branch training loop & validation top-20-DE MSE checkpointing
│   └── systema_io.py               # Built-in Systema perturbation-centered evaluator & CSV export
├── gears/                          # Dual-track GEARS backbone adapted from cell-gears 0.1.2
│   ├── model.py                    # Dual-track SGConv + TopoPE + zero-init GenePT translator
│   ├── gears.py                    # Training loop (4th-power + direction loss) & prior loading
│   ├── inference.py                # Evaluation & validation metrics
│   ├── pertdata.py                 # PertData dataset wrapper
│   ├── data_utils.py               # Canonical GEARS simulation splitter
│   └── utils.py                    # Graph utilities & condition-balanced loss
├── scripts/
│   └── prepare_genept_prior.py     # Align raw GenePT pickle -> per-dataset 200-D .npy + coverage mask
└── tests/
    └── test_gsr_pipeline.py        # Unit tests for priors, gate, routing, evaluator & model buffers
```

---

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

> **Note**: Install `torch` and `torch-geometric` matching your CUDA version. Standard **Systema perturbation-centered evaluation** (`corr_20de_allpert`, `corr_all_allpert`, `corr_20de_control`, `corr_all_control`, `rmse_all`, `centroid_accuracy`) is **built directly into `gsr_core/systema_io.py`**, so you do **not** need to clone `snap-stanford/systema` externally. (Passing `--systema_eval_script /path/to/evaluate_one.py` remains supported as an optional override, and `--no_systema_eval` skips evaluation.)

---

## Data & GenePT Prior Preparation

### 1. Benchmark datasets (canonical GEARS `simulation` splits, seeds 1–3)

GSR evaluates six single-cell Perturb-seq benchmarks with two data layouts:

- **Auto-downloaded by GEARS** (`norman`, `adamson`, `dixit`):
  Automatically downloaded into `--data_path/<dataset>/` on first run via `PertData.load(...)` and split with canonical GEARS `simulation` splits (`seeds 1, 2, 3`).
- **Systema processed layout** (`ReplogleK562_gwps`, `ReplogleRPE1_v2`, `XuKinetics2024`):
  Place the GEARS-processed directory and canonical split `.h5ad` files (containing `adata.obs["split"]` and `adata.var["gene_name"]`) under `--data_path` following the Systema layout:
  ```text
  <data_path>/
  ├── replogle_k562_gwps_2022/
  │   ├── k562_1900_100/perturb_processed.h5ad
  │   └── replogle_k562_gwps_2022_{1,2,3}.h5ad
  ├── replogle_rpe1_v2_2022/
  │   ├── rpe1_1900_100/perturb_processed.h5ad
  │   └── replogle_rpe1_v2_2022_{1,2,3}.h5ad
  └── xu_kinetics_2024/
      ├── hek293/perturb_processed.h5ad
      └── xu_kinetics_2024_{1,2,3}.h5ad
  ```

### 2. Per-dataset GenePT prior alignment

Download the official GenePT embedding pickle (`GenePT_gene_protein_embedding_model_3_text.pickle`). **Because the six benchmarks have different measured gene sets and gene counts** (e.g., Norman2019: 5,045; Adamson2016: 5,060; Dixit2016: 5,012; Replogle K562: 6,018; Replogle RPE1: 5,809; Xu Kinetics: 5,187), run `scripts/prepare_genept_prior.py` **separately for each dataset** to generate its row-aligned 200-D `.npy` matrix and sidecar coverage mask:

```bash
python scripts/prepare_genept_prior.py \
  --gene_list_h5ad ./data/norman/perturb_processed.h5ad \
  --genept_pkl /path/to/GenePT_gene_protein_embedding_model_3_text.pickle \
  --output ./data/norman_genept_200d.npy
```

---

## Running GSR

### End-to-end training + in-memory Evidence Gate routing + built-in Systema evaluation

```bash
python run_gsr.py \
  --dataset norman \
  --seed 1 \
  --data_path ./data \
  --gene2vec_path ./data/norman_genept_200d.npy \
  --results_path ./results/norman
```

This command loads the dataset split once (`--seed` in `{1, 2, 3}`), then:
1. Trains `gge_graphgrounded` (graph-side anchor) and selects its checkpoint by **validation top-20-DE MSE**.
2. Trains `gsa_semantic_pertcorr` (semantic-augmented path) under the same split and training structure. (Branch initialization seeds default to `--seed` and can be specified independently via `--gge_model_seed` and `--gsa_model_seed`.)
3. Computes the label-free evidence signals in memory, applies the **Evidence Gate** to produce `gsr_evidence_gate` predictions and `*_routing_manifest.csv`, and evaluates all three paths with the built-in Systema perturbation-centered evaluator (writing per-condition CSVs to `<results_path>/baseline_eval/`).

### Validation-based model selection

While the default command trains a single initialization per branch for fast execution, GSR also supports selecting each branch's initialization and checkpoint independently across multiple random initializations using **validation top-20-DE MSE** (without evaluating the test split during candidate search). Candidate validation scores are logged to `<results_path>/model_seed_selection_seed<seed>.csv`, and the selected checkpoints are loaded directly for test inference and Evidence Gate routing:

```bash
python run_gsr.py \
  --dataset norman \
  --seed 1 \
  --model_seed_offsets 100 200 300 400 \
  --data_path ./data \
  --gene2vec_path ./data/norman_genept_200d.npy \
  --results_path ./results/norman
```

Explicit candidate seeds can alternatively be supplied via `--candidate_model_seeds`, and `--val_only` stops immediately after validation selection.

### Offline route-only mode (no retraining)

If GGE and GSA predictions and snapshots already exist under `--results_path`, re-run Evidence Gate routing and built-in evaluation across one or more seeds with `--route_only` (supplying `--systema_data_dir` containing `<dataset>_<seed>.h5ad` split files):

```bash
python run_gsr.py \
  --dataset norman \
  --seeds 1 2 3 \
  --route_only \
  --results_path ./results/norman \
  --systema_data_dir /path/to/split_h5ads
```

---

## Verification Tests

```bash
python tests/test_gsr_pipeline.py
```

---

## Citation

```bibtex
@inproceedings{zhang2027gsr,
  title     = {When Should Gene Semantics Correct Graph-Based Perturbation Predictions?},
  author    = {Zhang, Binrui and Wang, Chunchen and Sun, Li and Wang, Guangyu and Yu, Philip S. and Shi, Chuan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
