from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DatasetSpec:
    requested_name: str
    gears_name: str
    systema_name: str
    h5ad_dir: str | None = None
    h5ad_stem: str | None = None
    processed_name: str | None = None
    processed_candidates: tuple[str, ...] = ()

    @property
    def uses_systema_processed_layout(self) -> bool:
        return self.h5ad_dir is not None and self.processed_name is not None


DATASET_ALIASES: dict[str, DatasetSpec] = {
    "norman": DatasetSpec("norman", "norman", "Norman2019"),
    "norman2019": DatasetSpec("Norman2019", "norman", "Norman2019"),
    "Norman2019": DatasetSpec("Norman2019", "norman", "Norman2019"),
    "adamson": DatasetSpec("adamson", "adamson", "Adamson2016"),
    "adamson2016": DatasetSpec("Adamson2016", "adamson", "Adamson2016"),
    "Adamson2016": DatasetSpec("Adamson2016", "adamson", "Adamson2016"),
    "dixit": DatasetSpec("dixit", "dixit", "Dixit2016"),
    "dixit2016": DatasetSpec("Dixit2016", "dixit", "Dixit2016"),
    "Dixit2016": DatasetSpec("Dixit2016", "dixit", "Dixit2016"),
}


def _register_aliases(spec: DatasetSpec, *aliases: str) -> None:
    for alias in aliases:
        DATASET_ALIASES[alias] = spec


_register_aliases(
    DatasetSpec(
        "ReplogleK562_gwps",
        "ReplogleK562_gwps",
        "ReplogleK562_gwps",
        h5ad_dir="replogle_k562_gwps_2022",
        h5ad_stem="replogle_k562_gwps_2022",
        processed_name="k562_1900_100",
    ),
    "ReplogleK562_gwps",
    "reploglek562_gwps",
    "replogle_k562_gwps",
    "replogle_k562_gwps_2022",
)
_register_aliases(
    DatasetSpec(
        "ReplogleRPE1_v2",
        "ReplogleRPE1_v2",
        "ReplogleRPE1_v2",
        h5ad_dir="replogle_rpe1_v2_2022",
        h5ad_stem="replogle_rpe1_v2_2022",
        processed_name="rpe1_1900_100",
    ),
    "ReplogleRPE1_v2",
    "reploglerpe1_v2",
    "replogle_rpe1_v2",
    "replogle_rpe1_v2_2022",
)
_register_aliases(
    DatasetSpec(
        "XuKinetics2024",
        "XuKinetics2024",
        "XuKinetics2024",
        h5ad_dir="xu_kinetics_2024",
        h5ad_stem="xu_kinetics_2024",
        processed_name="hek293",
        processed_candidates=("HEK293", "hek293"),
    ),
    "XuKinetics2024",
    "xukinetics2024",
    "xu_kinetics_2024",
)


def resolve_dataset(dataset: str, systema_dataset_name: str | None = None) -> DatasetSpec:
    spec = DATASET_ALIASES.get(dataset, DatasetSpec(dataset, dataset, systema_dataset_name or dataset))
    if systema_dataset_name:
        return DatasetSpec(
            spec.requested_name,
            spec.gears_name,
            systema_dataset_name,
            h5ad_dir=spec.h5ad_dir,
            h5ad_stem=spec.h5ad_stem,
            processed_name=spec.processed_name,
            processed_candidates=spec.processed_candidates,
        )
    return spec


def _resolve_existing_processed_name(dataset_dir: Path, spec: DatasetSpec) -> str:
    candidates = list(spec.processed_candidates)
    if spec.processed_name and spec.processed_name not in candidates:
        candidates.append(spec.processed_name)
    for candidate in candidates:
        if (dataset_dir / candidate).exists():
            return candidate
    return spec.processed_name or spec.gears_name


def _load_systema_processed_pert_data(*, data_root: Path, spec: DatasetSpec, seed: int):
    import anndata as ad
    from gears import PertData

    if not spec.h5ad_dir or not spec.h5ad_stem:
        raise ValueError(f"Dataset {spec.requested_name} is missing Systema h5ad layout metadata.")

    dataset_dir = data_root / spec.h5ad_dir
    processed_name = _resolve_existing_processed_name(dataset_dir, spec)
    processed_path = dataset_dir / processed_name
    h5ad_path = dataset_dir / f"{spec.h5ad_stem}_{seed}.h5ad"

    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed GEARS directory not found for {spec.systema_name}: {processed_path}\n"
            "Prepare the GEARS processed dataset first or point --data_path at the Systema data directory."
        )
    if not h5ad_path.exists():
        raise FileNotFoundError(
            f"Canonical split h5ad not found for {spec.systema_name} seed={seed}: {h5ad_path}\n"
            "GSR requires the Systema split h5ad containing adata.obs['split']."
        )

    print(f"[GSR:data] Systema processed layout: processed={processed_path}, h5ad={h5ad_path}")
    pert_data = PertData(str(processed_path))
    pert_data.load(data_name=processed_name, data_path=str(processed_path))
    pert_data.prepare_split(split="simulation", seed=seed)
    pert_data.dataset_name = ""
    pert_data.adata = ad.read_h5ad(h5ad_path)
    if "split" not in pert_data.adata.obs:
        raise ValueError(f"{h5ad_path} does not contain adata.obs['split']")
    if "gene_name" not in pert_data.adata.var:
        raise ValueError(f"{h5ad_path} does not contain adata.var['gene_name']")
    return pert_data


def load_pert_data(
    data_path: str,
    dataset: str,
    seed: int,
    batch_size: int,
    test_batch_size: int = 128,
):
    from gears import PertData

    spec = resolve_dataset(dataset)
    data_root = Path(data_path).expanduser().resolve()
    print(
        f"\n[GSR:data] Loading dataset: requested={dataset}, "
        f"gears={spec.gears_name}, systema={spec.systema_name}, seed={seed}"
    )
    print(f"[GSR:data] data_path={data_root}")
    if spec.uses_systema_processed_layout:
        pert_data = _load_systema_processed_pert_data(data_root=data_root, spec=spec, seed=seed)
    else:
        pert_data = PertData(str(data_root))
        pert_data.load(spec.gears_name)
        pert_data.prepare_split(split="simulation", seed=seed)
    pert_data.get_dataloader(batch_size=batch_size, test_batch_size=test_batch_size)
    print(f"[GSR:data] Loaded {pert_data.adata.n_obs} cells, {pert_data.adata.n_vars} genes")
    return pert_data


def perturbation_genes(condition: str) -> list[str]:
    return [g for g in str(condition).split("+") if g and g != "ctrl"]


def train_single_gene_set(set2conditions: dict[str, Iterable[str]]) -> set[str]:
    genes: set[str] = set()
    for cond in set2conditions.get("train", []):
        parsed = perturbation_genes(str(cond))
        if len(parsed) == 1:
            genes.add(parsed[0])
    return genes


def n_train_for_condition(condition: str, train_single_genes: set[str]) -> int:
    return sum(1 for gene in perturbation_genes(condition) if gene in train_single_genes)
