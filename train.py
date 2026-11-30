from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from .model import WaferBAG, WaferBAGConfig
    from .tabular_extractor import (
        TabPFNOOFConfig,
        TabPFNOOFFeatureExtractor,
        feature_fingerprint,
        load_feature_cache,
        save_feature_cache,
    )
else:
    from model import WaferBAG, WaferBAGConfig
    from tabular_extractor import (
        TabPFNOOFConfig,
        TabPFNOOFFeatureExtractor,
        feature_fingerprint,
        load_feature_cache,
        save_feature_cache,
    )


@dataclass
class LoadedSplit:
    wat: np.ndarray
    image: np.ndarray
    target: np.ndarray
    groups: np.ndarray | None = None


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("The top level of the JSON file must be an object.")
    return config


def resolve_path(config_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def load_split(config_path: Path, split_name: str, split: dict[str, Any]) -> LoadedSplit:
    required = {"path", "wat_key", "image_key", "target_key"}
    missing = sorted(required.difference(split))
    if missing:
        raise ValueError(f"Split '{split_name}' is missing JSON fields: {missing}.")
    path = resolve_path(config_path, split["path"])
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Split '{split_name}' must use an .npz file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Split '{split_name}' does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        keys = [split["wat_key"], split["image_key"], split["target_key"]]
        group_key = split.get("group_key")
        if group_key is not None:
            keys.append(group_key)
        absent = [key for key in keys if key not in archive]
        if absent:
            raise KeyError(f"Split '{split_name}' is missing NPZ arrays: {absent}.")
        wat = np.asarray(archive[split["wat_key"]], dtype=np.float32)
        image = np.asarray(archive[split["image_key"]], dtype=np.float32)
        target = np.asarray(archive[split["target_key"]], dtype=np.float32).reshape(-1)
        groups = None if group_key is None else np.asarray(archive[group_key]).reshape(-1)
    if wat.ndim != 2 or image.ndim != 3:
        raise ValueError(
            f"Split '{split_name}' requires WAT [N,q] and image [N,P,D]; "
            f"got {wat.shape} and {image.shape}."
        )
    if len(wat) != len(image) or len(wat) != len(target):
        raise ValueError(f"Split '{split_name}' arrays have different sample counts.")
    if groups is not None and len(groups) != len(wat):
        raise ValueError(f"Split '{split_name}' group array has a different sample count.")
    if len(wat) == 0:
        raise ValueError(f"Split '{split_name}' is empty.")
    if not np.isfinite(wat).all() or not np.isfinite(image).all() or not np.isfinite(target).all():
        raise ValueError(
            f"Split '{split_name}' contains NaN or infinite values. Handle them externally."
        )
    return LoadedSplit(wat=wat, image=image, target=target, groups=groups)


def validate_dataset_info(
    config: dict[str, Any],
    splits: dict[str, LoadedSplit],
    extraction_enabled: bool,
) -> tuple[int, int]:
    info = config.get("data_info")
    if not isinstance(info, dict):
        raise ValueError("JSON must contain a 'data_info' object.")
    required = {
        "image_patch_count",
        "image_patch_dim",
        "target_name",
        "target_unit",
        "target_transform",
    }
    missing = sorted(required.difference(info))
    if missing:
        raise ValueError(f"data_info is missing fields: {missing}.")
    wat_dimension_field = "wat_input_dim" if extraction_enabled else "wat_feature_dim"
    if wat_dimension_field not in info:
        raise ValueError(
            f"data_info must contain '{wat_dimension_field}' for the selected table feature mode."
        )
    wat_dim = int(info[wat_dimension_field])
    image_patch_count = int(info["image_patch_count"])
    image_dim = int(info["image_patch_dim"])
    for name, split in splits.items():
        wat, image = split.wat, split.image
        if wat.shape[1] != wat_dim:
            raise ValueError(
                f"{name} WAT dimension {wat.shape[1]} does not match data_info {wat_dim}."
            )
        if image.shape[2] != image_dim:
            raise ValueError(
                f"{name} image dimension {image.shape[2]} does not match data_info {image_dim}."
            )
        if image.shape[1] != image_patch_count:
            raise ValueError(
                f"{name} image patch count {image.shape[1]} does not match "
                f"data_info {image_patch_count}."
            )
    return wat_dim, image_dim


def build_tensor_datasets(
    splits: dict[str, LoadedSplit],
    table_features: dict[str, np.ndarray],
) -> dict[str, TensorDataset]:
    datasets = {}
    for name, split in splits.items():
        features = np.asarray(table_features[name], dtype=np.float32)
        if len(features) != len(split.target):
            raise ValueError(f"{name} table features and targets have different sample counts.")
        datasets[name] = TensorDataset(
            torch.from_numpy(features),
            torch.from_numpy(split.image),
            torch.from_numpy(split.target),
        )
    return datasets


def prepare_table_features(
    config_path: Path,
    config: dict[str, Any],
    splits: dict[str, LoadedSplit],
    output_dir: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    extraction = config.get("table_feature_extraction", {"mode": "precomputed"})
    if not isinstance(extraction, dict):
        raise ValueError("table_feature_extraction must be a JSON object.")
    mode = str(extraction.get("mode", "precomputed")).lower()
    if mode == "precomputed":
        return {name: split.wat for name, split in splits.items()}, {"mode": mode}
    if mode != "tabpfn_oof":
        raise ValueError("table_feature_extraction.mode must be 'precomputed' or 'tabpfn_oof'.")

    categorical = tuple(int(value) for value in extraction.get("categorical_features_indices", []))
    model_path = str(extraction.get("model_path", "env"))
    if model_path == "env":
        model_path = os.getenv("TABPFNV3_REGRESSOR_CKPT", "auto")
    if model_path != "auto":
        model_path = str(resolve_path(config_path, model_path))
    extractor_config = TabPFNOOFConfig(
        n_splits=int(extraction.get("n_splits", 5)),
        pca_components=int(extraction.get("pca_components", 128)),
        n_estimators=int(extraction.get("n_estimators", 8)),
        random_state=int(extraction.get("random_state", config.get("training", {}).get("seed", 42))),
        categorical_features_indices=categorical,
        model_path=model_path,
        device=str(extraction.get("device", config.get("training", {}).get("device", "auto"))),
        fit_mode=str(extraction.get("fit_mode", "fit_preprocessors")),
    )
    train_groups = splits["train"].groups
    fingerprint = feature_fingerprint(
        extractor_config,
        splits["train"].wat,
        splits["train"].target,
        splits["validation"].wat,
        splits["test"].wat,
        train_groups,
    )
    cache_value = extraction.get("cache_path")
    cache_path = (
        resolve_path(config_path, str(cache_value))
        if cache_value
        else output_dir / "tabpfn_oof_features.npz"
    )
    expected_sizes = tuple(len(splits[name].target) for name in ("train", "validation", "test"))
    if bool(extraction.get("reuse_cache", True)):
        cached = load_feature_cache(cache_path, fingerprint, expected_sizes)
        if cached is not None:
            features, metadata = cached
            metadata["cache_path"] = str(cache_path)
            metadata["cache_reused"] = True
            return {name: features[name] for name in ("train", "validation", "test")}, metadata

    extractor = TabPFNOOFFeatureExtractor(extractor_config)
    result = extractor.fit_transform(
        train_x=splits["train"].wat,
        train_y=splits["train"].target,
        validation_x=splits["validation"].wat,
        test_x=splits["test"].wat,
        groups=train_groups,
    )
    save_feature_cache(cache_path, result, fingerprint)
    print(f"Saved TabPFN OOF feature cache: {cache_path}")
    return {
        "train": result.train,
        "validation": result.validation,
        "test": result.test,
    }, {
        **result.metadata,
        "fingerprint": fingerprint,
        "cache_path": str(cache_path),
        "cache_reused": False,
    }


def make_loader(dataset: TensorDataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        drop_last=shuffle and len(dataset) >= batch_size and batch_size > 1,
    )


def pretrain(
    model: WaferBAG,
    dataset: TensorDataset,
    training: dict[str, Any],
    device: torch.device,
) -> list[dict[str, float]]:
    epochs = int(training.get("pretrain_epochs", 20))
    batch_size = int(training.get("batch_size", 128))
    loader = make_loader(dataset, batch_size=max(2, batch_size), shuffle=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("pretrain_learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 1e-5)),
    )
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        totals: list[float] = []
        rcl_values: list[float] = []
        itm_values: list[float] = []
        for wat, image, _ in loader:
            if len(wat) < 2:
                continue
            losses = model.pretraining_loss(wat.to(device), image.to(device))
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            optimizer.step()
            totals.append(float(losses["loss"].detach().cpu()))
            rcl_values.append(float(losses["rcl_loss"].detach().cpu()))
            itm_values.append(float(losses["itm_loss"].detach().cpu()))
        if not totals:
            raise RuntimeError("No pretraining batch contained at least two samples.")
        row = {
            "stage": "pretrain",
            "epoch": epoch,
            "loss": float(np.mean(totals)),
            "rcl_loss": float(np.mean(rcl_values)),
            "itm_loss": float(np.mean(itm_values)),
        }
        history.append(row)
        print(
            f"pretrain {epoch:04d}/{epochs}: loss={row['loss']:.6f}, "
            f"rcl={row['rcl_loss']:.6f}, itm={row['itm_loss']:.6f}"
        )
    return history


@torch.no_grad()
def mse_on_loader(model: WaferBAG, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    squared_error = 0.0
    samples = 0
    for wat, image, target in loader:
        prediction = model(wat.to(device), image.to(device))
        squared_error += float(F.mse_loss(prediction, target.to(device), reduction="sum").cpu())
        samples += len(target)
    return squared_error / samples


def finetune(
    model: WaferBAG,
    train_set: TensorDataset,
    val_set: TensorDataset,
    training: dict[str, Any],
    device: torch.device,
) -> list[dict[str, float]]:
    epochs = int(training.get("finetune_epochs", 100))
    patience = int(training.get("patience", 25))
    batch_size = int(training.get("batch_size", 128))
    train_loader = make_loader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = make_loader(val_set, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("finetune_learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 1e-5)),
    )
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    bad_epochs = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_squared_error = 0.0
        samples = 0
        for wat, image, target in train_loader:
            target = target.to(device)
            prediction = model(wat.to(device), image.to(device))
            loss = F.mse_loss(prediction, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_squared_error += float(
                F.mse_loss(prediction.detach(), target, reduction="sum").cpu()
            )
            samples += len(target)
        train_mse = total_squared_error / samples
        val_mse = mse_on_loader(model, val_loader, device)
        history.append(
            {"stage": "finetune", "epoch": epoch, "train_mse": train_mse, "val_mse": val_mse}
        )
        print(f"finetune {epoch:04d}/{epochs}: train_mse={train_mse:.6f}, val_mse={val_mse:.6f}")
        if val_mse < best_val:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping at epoch {epoch}; best val_mse={best_val:.6f}")
                break
    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict(model: WaferBAG, dataset: TensorDataset, batch_size: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    targets = []
    for wat, image, target in make_loader(dataset, batch_size, shuffle=False):
        predictions.append(model(wat.to(device), image.to(device)).cpu().numpy())
        targets.append(target.numpy())
    return np.concatenate(targets), np.concatenate(predictions)


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = target - prediction
    ss_res = float(np.square(residual).sum())
    ss_total = float(np.square(target - target.mean()).sum())
    return {
        "r2": 1.0 - ss_res / ss_total if ss_total > 0 else float("nan"),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.square(residual).mean())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train standalone WaferBAG from user-provided train/validation/test NPZ files."
    )
    parser.add_argument("--config", type=Path, required=True, help="Dataset/training JSON file.")
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    config = load_json(config_path)

    split_config = config.get("splits")
    if not isinstance(split_config, dict):
        raise ValueError("JSON must contain a 'splits' object.")
    missing_splits = [name for name in ("train", "validation", "test") if name not in split_config]
    if missing_splits:
        raise ValueError(f"JSON is missing pre-split datasets: {missing_splits}.")
    splits = {
        name: load_split(config_path, name, split_config[name])
        for name in ("train", "validation", "test")
    }
    extraction_config = config.get("table_feature_extraction", {"mode": "precomputed"})
    if not isinstance(extraction_config, dict):
        raise ValueError("table_feature_extraction must be a JSON object.")
    extraction_enabled = str(extraction_config.get("mode", "precomputed")).lower() == "tabpfn_oof"
    _, image_dim = validate_dataset_info(config, splits, extraction_enabled)
    output_dir = resolve_path(config_path, config.get("output_dir", "waferbag_output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    table_features, table_feature_metadata = prepare_table_features(
        config_path=config_path,
        config=config,
        splits=splits,
        output_dir=output_dir,
    )
    wat_dimensions = {features.shape[1] for features in table_features.values()}
    if len(wat_dimensions) != 1:
        raise ValueError("Train, validation, and test table feature dimensions do not match.")
    wat_dim = wat_dimensions.pop()
    configured_wat_dim = config["data_info"].get("wat_feature_dim")
    if configured_wat_dim is not None and int(configured_wat_dim) != wat_dim:
        raise ValueError(
            f"Extracted WAT feature dimension {wat_dim} does not match "
            f"data_info.wat_feature_dim {configured_wat_dim}."
        )
    datasets = build_tensor_datasets(splits, table_features)

    training = config.get("training", {})
    model_values = dict(config.get("model", {}))
    model_values["wat_dim"] = wat_dim
    model_values["image_dim"] = image_dim
    model_config = WaferBAGConfig(**model_values)

    seed = int(training.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    requested_device = str(training.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested in JSON but is not available.")
    device = torch.device(requested_device)
    model = WaferBAG(model_config).to(device)
    print(f"device={device}; samples=" + ", ".join(f"{k}:{len(v)}" for k, v in datasets.items()))

    history = pretrain(model, datasets["train"], training, device)
    history.extend(finetune(model, datasets["train"], datasets["validation"], training, device))
    target, prediction = predict(
        model, datasets["test"], int(training.get("batch_size", 128)), device
    )
    metrics = regression_metrics(target, prediction)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.get_config(),
            "table_feature_extraction": table_feature_metadata,
        },
        output_dir / "best_model.pt",
    )
    with (output_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2, ensure_ascii=False)
    result = {
        "metrics": metrics,
        "target_name": config["data_info"]["target_name"],
        "target_unit": config["data_info"]["target_unit"],
        "samples": {name: len(dataset) for name, dataset in datasets.items()},
        "model_config": model.get_config(),
        "table_feature_extraction": table_feature_metadata,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=True)
    with (output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["sample_index", "target", "prediction"])
        writer.writerows((index, float(y), float(y_hat)) for index, (y, y_hat) in enumerate(zip(target, prediction)))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=True))
    print(f"outputs: {output_dir}")


if __name__ == "__main__":
    main()

