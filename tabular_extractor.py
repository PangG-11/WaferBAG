from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion


@dataclass
class TabPFNOOFConfig:
    n_splits: int = 5
    pca_components: int = 128
    n_estimators: int = 8
    random_state: int = 42
    categorical_features_indices: tuple[int, ...] = ()
    model_path: str = "auto"
    device: str = "auto"
    fit_mode: str = "fit_preprocessors"

    def validate(self, n_samples: int, groups: np.ndarray | None) -> None:
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if groups is None and n_samples < self.n_splits:
            raise ValueError(
                f"Training samples ({n_samples}) must be >= n_splits ({self.n_splits})."
            )
        if groups is not None and np.unique(groups).size < self.n_splits:
            raise ValueError(
                f"Unique training groups ({np.unique(groups).size}) must be >= "
                f"n_splits ({self.n_splits})."
            )
        if self.pca_components < 1:
            raise ValueError("pca_components must be positive.")
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be positive.")


@dataclass
class TabPFNFeatureResult:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    fold_ids: np.ndarray
    scaler: StandardScaler
    pca: PCA
    metadata: dict[str, Any]


def _array_digest(array: np.ndarray | None) -> str | None:
    if array is None:
        return None
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def feature_fingerprint(
    config: TabPFNOOFConfig,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    test_x: np.ndarray,
    groups: np.ndarray | None,
) -> str:
    checkpoint = Path(config.model_path)
    checkpoint_info = None
    if checkpoint.is_file():
        stat = checkpoint.stat()
        checkpoint_info = {
            "path": str(checkpoint.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    payload = {
        "format_version": 1,
        "tabpfn_version": importlib.metadata.version("tabpfn"),
        "config": asdict(config),
        "checkpoint": checkpoint_info,
        "train_x": _array_digest(train_x),
        "train_y": _array_digest(train_y),
        "validation_x": _array_digest(validation_x),
        "test_x": _array_digest(test_x),
        "groups": _array_digest(groups),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()


class TabPFNOOFFeatureExtractor:
    """Leakage-safe TabPFN features for externally fixed data splits."""

    def __init__(
        self,
        config: TabPFNOOFConfig,
        model_factory: Callable[[], Any] | None = None,
    ):
        self.config = config
        self.model_factory = model_factory

    def fit_transform(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        validation_x: np.ndarray,
        test_x: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> TabPFNFeatureResult:
        train_x = np.asarray(train_x, dtype=np.float32)
        validation_x = np.asarray(validation_x, dtype=np.float32)
        test_x = np.asarray(test_x, dtype=np.float32)
        train_y = np.asarray(train_y, dtype=np.float32).reshape(-1)
        groups = None if groups is None else np.asarray(groups).reshape(-1)
        self._validate_arrays(train_x, train_y, validation_x, test_x, groups)
        self.config.validate(len(train_x), groups)

        if groups is None:
            splitter = KFold(
                n_splits=self.config.n_splits,
                shuffle=True,
                random_state=self.config.random_state,
            )
            splits = splitter.split(train_x)
            split_method = "KFold"
        else:
            splitter = GroupKFold(n_splits=self.config.n_splits)
            splits = splitter.split(train_x, train_y, groups)
            split_method = "GroupKFold"

        oof_embeddings: np.ndarray | None = None
        fold_ids = np.full(len(train_x), -1, dtype=np.int16)
        fold_sizes = []
        for fold, (fit_indices, held_out_indices) in enumerate(splits):
            print(
                f"TabPFN OOF fold {fold + 1}/{self.config.n_splits}: "
                f"context={len(fit_indices)}, query={len(held_out_indices)}"
            )
            model = self._create_model()
            model.fit(train_x[fit_indices], train_y[fit_indices])
            fold_embedding = self._get_test_embeddings(model, train_x[held_out_indices])
            if oof_embeddings is None:
                oof_embeddings = np.empty(
                    (len(train_x), fold_embedding.shape[1]), dtype=np.float32
                )
            if fold_embedding.shape[1] != oof_embeddings.shape[1]:
                raise RuntimeError("TabPFN embedding dimension changed between folds.")
            oof_embeddings[held_out_indices] = fold_embedding
            fold_ids[held_out_indices] = fold
            fold_sizes.append(
                {"fold": fold, "context": len(fit_indices), "query": len(held_out_indices)}
            )
            del model
            self._release_resources()

        if oof_embeddings is None or np.any(fold_ids < 0):
            raise RuntimeError("OOF extraction did not produce exactly one embedding per training row.")

        print("TabPFN full training context: extracting validation and test embeddings")
        full_model = self._create_model()
        full_model.fit(train_x, train_y)
        validation_embeddings = self._get_test_embeddings(full_model, validation_x)
        test_embeddings = self._get_test_embeddings(full_model, test_x)
        del full_model
        self._release_resources()

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(oof_embeddings)
        validation_scaled = scaler.transform(validation_embeddings)
        test_scaled = scaler.transform(test_embeddings)
        actual_components = min(
            self.config.pca_components,
            train_scaled.shape[1],
            max(1, train_scaled.shape[0] - 1),
        )
        pca = PCA(n_components=actual_components, random_state=self.config.random_state)
        train_features = pca.fit_transform(train_scaled).astype(np.float32)
        validation_features = pca.transform(validation_scaled).astype(np.float32)
        test_features = pca.transform(test_scaled).astype(np.float32)
        metadata = {
            "format_version": 1,
            "split_method": split_method,
            "n_splits": self.config.n_splits,
            "raw_embedding_dim": int(oof_embeddings.shape[1]),
            "output_feature_dim": int(actual_components),
            "fold_sizes": fold_sizes,
            "config": asdict(self.config),
        }
        return TabPFNFeatureResult(
            train=train_features,
            validation=validation_features,
            test=test_features,
            fold_ids=fold_ids,
            scaler=scaler,
            pca=pca,
            metadata=metadata,
        )

    def _create_model(self):
        if self.model_factory is not None:
            return self.model_factory()
        model_path = self.config.model_path
        if model_path == "env":
            model_path = os.getenv("TABPFNV3_REGRESSOR_CKPT", "auto")
        return TabPFNRegressor.create_default_for_version(
            version=ModelVersion.V3,
            n_estimators=self.config.n_estimators,
            random_state=self.config.random_state,
            categorical_features_indices=list(self.config.categorical_features_indices),
            ignore_pretraining_limits=True,
            model_path=model_path,
            device=self.config.device,
            fit_mode=self.config.fit_mode,
        )

    @staticmethod
    def _get_test_embeddings(model, x: np.ndarray) -> np.ndarray:
        embedding = np.asarray(model.get_embeddings(x, data_source="test"))
        if embedding.ndim == 3:
            embedding = embedding.mean(axis=0)
        if embedding.ndim != 2 or embedding.shape[0] != len(x):
            raise RuntimeError(
                f"Unexpected TabPFN embedding shape {embedding.shape} for {len(x)} rows."
            )
        return embedding.astype(np.float32)

    @staticmethod
    def _release_resources() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _validate_arrays(
        train_x: np.ndarray,
        train_y: np.ndarray,
        validation_x: np.ndarray,
        test_x: np.ndarray,
        groups: np.ndarray | None,
    ) -> None:
        arrays = {
            "train_x": train_x,
            "validation_x": validation_x,
            "test_x": test_x,
        }
        for name, array in arrays.items():
            if array.ndim != 2:
                raise ValueError(f"{name} must have shape [N,D], got {array.shape}.")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} contains NaN or infinite values.")
        if len(train_x) != len(train_y):
            raise ValueError("train_x and train_y have different sample counts.")
        if groups is not None and len(groups) != len(train_x):
            raise ValueError("Training groups and train_x have different sample counts.")
        if validation_x.shape[1] != train_x.shape[1] or test_x.shape[1] != train_x.shape[1]:
            raise ValueError("Train, validation, and test WAT dimensions must match.")


def save_feature_cache(
    cache_path: Path,
    result: TabPFNFeatureResult,
    fingerprint: str,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        train_features=result.train,
        validation_features=result.validation,
        test_features=result.test,
        fold_ids=result.fold_ids,
        fingerprint=np.asarray(fingerprint),
    )
    metadata = dict(result.metadata)
    metadata["fingerprint"] = fingerprint
    metadata_path = cache_path.with_suffix(".metadata.json")
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
    joblib.dump(
        {"scaler": result.scaler, "pca": result.pca, "metadata": metadata},
        cache_path.with_suffix(".transformers.joblib"),
    )


def load_feature_cache(
    cache_path: Path,
    expected_fingerprint: str,
    expected_sizes: tuple[int, int, int],
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as archive:
            stored_fingerprint = str(np.asarray(archive["fingerprint"]).item())
            if stored_fingerprint != expected_fingerprint:
                print("Existing TabPFN feature cache is stale; extracting features again.")
                return None
            features = {
                "train": np.asarray(archive["train_features"], dtype=np.float32),
                "validation": np.asarray(archive["validation_features"], dtype=np.float32),
                "test": np.asarray(archive["test_features"], dtype=np.float32),
                "fold_ids": np.asarray(archive["fold_ids"], dtype=np.int16),
            }
        for name, size in zip(("train", "validation", "test"), expected_sizes):
            if features[name].ndim != 2 or len(features[name]) != size:
                print("Existing TabPFN feature cache has incompatible shapes; extracting again.")
                return None
            if not np.isfinite(features[name]).all():
                print("Existing TabPFN feature cache contains invalid values; extracting again.")
                return None
        metadata_path = cache_path.with_suffix(".metadata.json")
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file()
            else {"fingerprint": expected_fingerprint}
        )
        print(f"Reusing cached TabPFN features: {cache_path}")
        return features, metadata
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Could not use TabPFN feature cache ({error}); extracting again.")
        return None
