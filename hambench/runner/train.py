from __future__ import annotations

"""Training helpers for Hambench's single-node, single-GPU train mode.

The unified workflow still begins with OpenMX preprocessing; this module starts
from the generated graph files, packs them into LMDB, and launches HamNet
Lightning training or fine-tuning.
"""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .prepare import load_graph_data_any
from .adapters import ensure_local_deps_on_path

DEFAULT_TRAIN_MAX_EPOCHS = 100
DEFAULT_TRAIN_BATCH_SIZE = 4
DEFAULT_TRAIN_NUM_WORKERS = 0
DEFAULT_TRAIN_SPLIT_SEED = 42
DEFAULT_TRAIN_LR = 1.0e-3
DEFAULT_TRAIN_LR_DECAY = 0.1
DEFAULT_TRAIN_LR_PATIENCE = 20
DEFAULT_TRAIN_WEIGHT_DECAY = 0.0
DEFAULT_TRAIN_AMSGRAD = True
DEFAULT_TRAIN_IRREPS = "16x0e + 8x1o + 4x2e"
DEFAULT_LMDB_BATCH_SIZE = 100


@dataclass(frozen=True)
class PreparedTrainingDataset:
    """Materialized LMDB dataset plus split metadata for one training run."""

    lmdb_path: Path
    split_path: Path
    num_graphs: int
    train_count: int
    val_count: int
    metadata: dict[str, Any]
    max_atomic_number: int
    nao_max: int


def run_training_job(
    *,
    graph_paths: list[str | Path],
    output_dir: Path,
    model_path: str | Path | None,
    nao_max: int | None,
) -> dict[str, Any]:
    """Run a full HamNet train or fine-tune job from prepared graph files."""
    dataset_dir = (output_dir / "dataset" / "graph_data.lmdb").resolve()
    split_path = (output_dir / "dataset" / "split.npz").resolve()
    checkpoints_dir = (output_dir / "checkpoints").resolve()
    artifacts_dir = (output_dir / "artifacts").resolve()
    # Training always consumes the same normalized graph format produced by the
    # prepare stage; LMDB materialization is the boundary expected by HamNet's
    # training datamodule.
    dataset = build_training_dataset(
        graph_paths=graph_paths,
        lmdb_path=dataset_dir,
        split_path=split_path,
        expected_nao_max=nao_max,
    )

    ensure_local_deps_on_path()
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint

    from hamnet.artifact import inspect_artifact, save_inference_artifact
    from hamnet.data.datamodule import HamNetDataModule
    from hamnet.training.lightning_module import HamNetLitModule

    model_source_path = Path(model_path).expanduser().resolve() if model_path not in (None, "") else None
    if model_source_path is not None:
        artifact_meta = inspect_artifact(model_source_path)
        model_config = _extract_model_config_from_artifact(artifact_meta, model_source_path)
        _validate_fine_tune_model_config(model_config=model_config, expected_nao_max=dataset.nao_max)
        lit_module = HamNetLitModule.from_artifact(
            model_source_path,
            lr=DEFAULT_TRAIN_LR,
            lr_decay=DEFAULT_TRAIN_LR_DECAY,
            lr_patience=DEFAULT_TRAIN_LR_PATIENCE,
            weight_decay=DEFAULT_TRAIN_WEIGHT_DECAY,
            amsgrad=DEFAULT_TRAIN_AMSGRAD,
        )
        train_init = "fine_tune"
    else:
        model_config = build_default_training_model_config(
            nao_max=dataset.nao_max,
            max_atomic_number=dataset.max_atomic_number,
        )
        lit_module = _build_fresh_lit_module(model_config)
        train_init = "fresh"

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    data_module = HamNetDataModule(
        dataset.lmdb_path,
        source_format="lmdb",
        split_strategy="from_file",
        split_file=dataset.split_path,
        batch_size=max(1, min(DEFAULT_TRAIN_BATCH_SIZE, dataset.train_count)),
        val_batch_size=max(1, min(DEFAULT_TRAIN_BATCH_SIZE, dataset.val_count)),
        test_batch_size=1,
        num_workers=DEFAULT_TRAIN_NUM_WORKERS,
        loader_kwargs={"pin_memory": torch.cuda.is_available()},
    )
    data_module.prepare_data()
    data_module.setup(stage="fit")
    if data_module.train_dataset is None or len(data_module.train_dataset) <= 0:
        raise ValueError("training dataset is empty after split")
    if data_module.val_dataset is None or len(data_module.val_dataset) <= 0:
        raise ValueError("validation dataset is empty after split")

    checkpoint_cb = ModelCheckpoint(
        dirpath=str(checkpoints_dir),
        filename="epoch{epoch:03d}-val{val/loss:.6f}",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("train mode requires one CUDA GPU; no CUDA device is available")
    trainer = pl.Trainer(
        default_root_dir=str(output_dir),
        max_epochs=DEFAULT_TRAIN_MAX_EPOCHS,
        accelerator="gpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=True,
        callbacks=[checkpoint_cb],
        log_every_n_steps=1,
    )
    trainer.fit(lit_module, datamodule=data_module)

    last_artifact_path = (artifacts_dir / "last.hamnet.pt").resolve()
    _save_lit_module_artifact(
        lit_module,
        artifact_path=last_artifact_path,
        save_inference_artifact=save_inference_artifact,
    )

    best_artifact_path = (artifacts_dir / "best.hamnet.pt").resolve()
    best_checkpoint_path = Path(str(checkpoint_cb.best_model_path)).expanduser().resolve() if checkpoint_cb.best_model_path else None
    if best_checkpoint_path is not None and best_checkpoint_path.exists():
        best_module = _load_lit_module_from_checkpoint(
            checkpoint_path=best_checkpoint_path,
            model_path=model_source_path,
            model_config=model_config,
        )
        _save_lit_module_artifact(
            best_module,
            artifact_path=best_artifact_path,
            save_inference_artifact=save_inference_artifact,
        )
    else:
        best_artifact_path = last_artifact_path

    best_score = checkpoint_cb.best_model_score
    best_val_loss = float(best_score.detach().cpu().item()) if best_score is not None else None
    return {
        "output_dir": str(output_dir.resolve()),
        "mode": "train",
        "train_init": train_init,
        "dataset_lmdb_path": str(dataset.lmdb_path),
        "split_path": str(dataset.split_path),
        "checkpoint_dir": str(checkpoints_dir),
        "best_model_path": str(best_artifact_path),
        "last_model_path": str(last_artifact_path),
        "artifacts": {
            "dataset_lmdb": str(dataset.lmdb_path),
            "split_file": str(dataset.split_path),
            "checkpoint_dir": str(checkpoints_dir),
            "best_model": str(best_artifact_path),
            "last_model": str(last_artifact_path),
        },
        "summary": {
            "num_graphs": dataset.num_graphs,
            "train_count": dataset.train_count,
            "val_count": dataset.val_count,
            "nao_max": dataset.nao_max,
            "max_atomic_number": dataset.max_atomic_number,
            "max_epochs": DEFAULT_TRAIN_MAX_EPOCHS,
            "best_val_loss": best_val_loss,
        },
        "model": {
            "input_model": (str(model_source_path) if model_source_path is not None else None),
            "nao_max": dataset.nao_max,
        },
    }


def build_training_dataset(
    *,
    graph_paths: list[str | Path],
    lmdb_path: Path,
    split_path: Path,
    expected_nao_max: int | None,
) -> PreparedTrainingDataset:
    """Convert prepared graph files into an LMDB dataset plus train/val split."""
    records = _load_training_graph_records(graph_paths, expected_nao_max=expected_nao_max)
    lmdb_path.parent.mkdir(parents=True, exist_ok=True)
    _write_graph_lmdb(records=records, lmdb_path=lmdb_path)

    ensure_local_deps_on_path()
    from hamnet.data.dataset import build_graph_dataset

    dataset = build_graph_dataset(lmdb_path, source_format="lmdb", validate=False)
    train_idx, val_idx, test_idx = _build_train_val_split(len(dataset), seed=DEFAULT_TRAIN_SPLIT_SEED)
    meta = {
        "split_version": 1,
        "split_strategy": "from_file",
        "split_seed": DEFAULT_TRAIN_SPLIT_SEED,
        "dataset_len": len(dataset),
        "dataset_fingerprint": dataset.fingerprint(),
        "source_format": "lmdb",
        "data_source": str(lmdb_path),
        "train_ratio": float(len(train_idx) / len(dataset)),
        "val_ratio": float(len(val_idx) / len(dataset)),
        "test_ratio": 0.0,
    }
    _write_split_npz(
        split_path=split_path,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        meta=meta,
    )
    first = records[0]
    return PreparedTrainingDataset(
        lmdb_path=lmdb_path.resolve(),
        split_path=split_path.resolve(),
        num_graphs=len(records),
        train_count=len(train_idx),
        val_count=len(val_idx),
        metadata=dict(first["metadata"]),
        max_atomic_number=max(int(record["max_atomic_number"]) for record in records),
        nao_max=int(first["nao_max"]),
    )


def build_default_training_model_config(*, nao_max: int, max_atomic_number: int) -> dict[str, Any]:
    return {
        "representation": {
            "num_types": int(max_atomic_number) + 1,
            "irreps_node_features": DEFAULT_TRAIN_IRREPS,
            "irreps_edge_sh": "0e + 1o + 2e",
            "num_radial": 8,
            "cutoff": 5.0,
            "num_layers": 2,
            "rbf_func": "bessel",
        },
        "output": {
            "irreps_in_node": DEFAULT_TRAIN_IRREPS,
            "irreps_in_edge": DEFAULT_TRAIN_IRREPS,
            "nao_max": int(nao_max),
            "ham_type": "openmx",
            "ham_only": True,
            "symmetrize": True,
        },
    }


def _build_fresh_lit_module(model_config: dict[str, Any]) -> Any:
    ensure_local_deps_on_path()
    from e3nn import o3

    from hamnet.core import build_hamnet_core
    from hamnet.training.lightning_module import HamNetLitModule

    build_config = json.loads(json.dumps(model_config))
    build_config["output"]["irreps_in_node"] = o3.Irreps(model_config["output"]["irreps_in_node"])
    build_config["output"]["irreps_in_edge"] = o3.Irreps(model_config["output"]["irreps_in_edge"])
    model = build_hamnet_core(build_config)
    return HamNetLitModule(
        model=model,
        model_config=model_config,
        lr=DEFAULT_TRAIN_LR,
        lr_decay=DEFAULT_TRAIN_LR_DECAY,
        lr_patience=DEFAULT_TRAIN_LR_PATIENCE,
        weight_decay=DEFAULT_TRAIN_WEIGHT_DECAY,
        amsgrad=DEFAULT_TRAIN_AMSGRAD,
    )


def _load_lit_module_from_checkpoint(
    *,
    checkpoint_path: Path,
    model_path: Path | None,
    model_config: dict[str, Any],
) -> Any:
    if model_path is not None:
        module = _build_fine_tune_lit_module(model_path)
    else:
        module = _build_fresh_lit_module(model_config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state_dict, dict):
        raise ValueError(f"checkpoint missing state_dict: {checkpoint_path}")
    module.load_state_dict(state_dict)
    return module


def _build_fine_tune_lit_module(model_path: Path) -> Any:
    ensure_local_deps_on_path()
    from hamnet.training.lightning_module import HamNetLitModule

    return HamNetLitModule.from_artifact(
        model_path,
        lr=DEFAULT_TRAIN_LR,
        lr_decay=DEFAULT_TRAIN_LR_DECAY,
        lr_patience=DEFAULT_TRAIN_LR_PATIENCE,
        weight_decay=DEFAULT_TRAIN_WEIGHT_DECAY,
        amsgrad=DEFAULT_TRAIN_AMSGRAD,
    )


def _save_lit_module_artifact(module: Any, *, artifact_path: Path, save_inference_artifact: Any) -> Path:
    model = module.model.to("cpu")
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    return save_inference_artifact(model, module.model_config, artifact_path)


def _extract_model_config_from_artifact(meta: dict[str, Any], model_path: Path) -> dict[str, Any]:
    model_section = meta.get("model")
    if not isinstance(model_section, dict):
        raise ValueError(f"artifact missing model section: {model_path}")
    model_config = model_section.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError(f"artifact missing model_config: {model_path}")
    return json.loads(json.dumps(model_config))


def _validate_fine_tune_model_config(*, model_config: dict[str, Any], expected_nao_max: int) -> None:
    output = model_config.get("output")
    if not isinstance(output, dict):
        raise ValueError("fine-tune model_config missing output section")
    if bool(output.get("ham_only", True)) is not True:
        raise ValueError("train mode only supports ham_only=true HamNet artifacts")
    model_nao_max = int(output.get("nao_max"))
    if model_nao_max != int(expected_nao_max):
        raise ValueError(
            f"fine-tune model nao_max={model_nao_max} does not match prepared dataset nao_max={expected_nao_max}"
        )


def _load_training_graph_records(
    graph_paths: list[str | Path],
    *,
    expected_nao_max: int | None,
) -> list[dict[str, Any]]:
    if not graph_paths:
        raise ValueError("train job requires at least one prepared graph_data path")

    records: list[dict[str, Any]] = []
    reference_nao_max: int | None = None
    reference_units: dict[str, Any] | None = None
    reference_schema: str | None = None
    for raw_path in graph_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"prepared graph_data path not found: {path}")
        graph = load_graph_data_any(path)
        _validate_training_graph(graph=graph, graph_path=path)

        graph_nao_max = int(graph["nao_max"])
        if expected_nao_max is not None and graph_nao_max != int(expected_nao_max):
            raise ValueError(
                f"prepared graph_data nao_max={graph_nao_max} does not match requested nao_max={expected_nao_max}: {path}"
            )
        if reference_nao_max is None:
            reference_nao_max = graph_nao_max
        elif graph_nao_max != reference_nao_max:
            raise ValueError(
                f"all prepared graph_data samples must share one nao_max; got {graph_nao_max} and {reference_nao_max}"
            )

        units = graph.get("units")
        if not isinstance(units, dict):
            raise ValueError(f"graph_data units must be a mapping: {path}")
        if reference_units is None:
            reference_units = dict(units)
        elif dict(units) != reference_units:
            raise ValueError("all prepared graph_data samples must share one units definition")

        schema_version = str(graph.get("schema_version") or "")
        if not schema_version:
            raise ValueError(f"graph_data schema_version is missing: {path}")
        if reference_schema is None:
            reference_schema = schema_version
        elif schema_version != reference_schema:
            raise ValueError("all prepared graph_data samples must share one schema_version")

        z = np.asarray(graph["z"]).reshape(-1)
        records.append(
            {
                "graph": graph,
                "path": path,
                "nao_max": graph_nao_max,
                "max_atomic_number": int(z.max(initial=0)),
                "metadata": {
                    "ham_type": str(graph.get("ham_type") or "openmx"),
                    "units": dict(units),
                    "schema_version": schema_version,
                },
            }
        )
    return records


def _validate_training_graph(*, graph: dict[str, Any], graph_path: Path) -> None:
    missing = [key for key in ("z", "nao_max", "ham_type", "units", "schema_version", "Hon", "Hoff") if graph.get(key) is None]
    if missing:
        raise ValueError(f"prepared graph_data missing required training field(s) {missing}: {graph_path}")
    if graph.get("iHon") is not None or graph.get("iHoff") is not None:
        raise ValueError(f"train mode only supports non-SOC graph_data; found SOC labels in: {graph_path}")
    if np.asarray(graph["Hon"]).ndim != 2 or np.asarray(graph["Hoff"]).ndim != 2:
        raise ValueError(f"graph_data Hon/Hoff must be 2-D arrays: {graph_path}")


def _write_graph_lmdb(*, records: list[dict[str, Any]], lmdb_path: Path) -> None:
    try:
        import lmdb
    except ImportError as exc:
        raise ImportError("lmdb is required for Hambench train mode") from exc

    if lmdb_path.exists():
        for child in lmdb_path.iterdir():
            child.unlink()
    else:
        lmdb_path.mkdir(parents=True, exist_ok=True)

    total_bytes = sum(int(record["path"].stat().st_size) for record in records)
    map_size = max(1024**3, total_bytes * 8 + 16 * 1024**2)
    env = lmdb.open(str(lmdb_path), map_size=map_size)
    txn = env.begin(write=True)
    try:
        for idx, record in enumerate(records):
            txn.put(
                f"graph_{idx}".encode(),
                pickle.dumps(record["graph"], protocol=pickle.HIGHEST_PROTOCOL),
            )
            if (idx + 1) % DEFAULT_LMDB_BATCH_SIZE == 0:
                txn.commit()
                txn = env.begin(write=True)
        metadata = dict(records[0]["metadata"])
        metadata["num_graphs"] = len(records)
        metadata["writer"] = "hambench.runner.train"
        txn.put(b"num_graphs", str(len(records)).encode("utf-8"))
        txn.put(b"metadata_json", json.dumps(metadata, ensure_ascii=False).encode("utf-8"))
        txn.commit()
    finally:
        env.close()


def _build_train_val_split(num_graphs: int, *, seed: int) -> tuple[list[int], list[int], list[int]]:
    if num_graphs < 2:
        raise ValueError(f"train mode requires at least 2 prepared samples, got {num_graphs}")
    indices = list(range(num_graphs))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    if num_graphs == 2:
        val_count = 1
    else:
        val_count = max(1, int(round(num_graphs * 0.1)))
        val_count = min(val_count, num_graphs - 1)
    train_count = num_graphs - val_count
    train_idx = indices[:train_count]
    val_idx = indices[train_count:]
    return train_idx, val_idx, []


def _write_split_npz(
    *,
    split_path: Path,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    meta: dict[str, Any],
) -> None:
    split_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        split_path,
        train_idx=np.asarray(train_idx, dtype=np.int64),
        val_idx=np.asarray(val_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
        meta_json=np.asarray(json.dumps(meta, sort_keys=True, separators=(",", ":"))),
    )
