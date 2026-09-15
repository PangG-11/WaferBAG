"""Standalone implementation of the TabPFNAAMTwoModal regressor.

The implementation is extracted from MulTaBench and keeps the full method:

1. obtain supervised TabPFN-v3 embeddings for the tabular modality;
2. project tabular and image embeddings into a shared space with symmetric
   cross-modal contrastive learning;
3. freeze the projection towers and train the two-modal AAM fusion network for
   regression.

The caller supplies tabular rows and precomputed image embeddings. Raw-image
encoding is intentionally outside this module so the method can be shared
without the rest of MulTaBench.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class AAMConfig:
    """Hyperparameters matching the MulTaBench implementation defaults."""

    projection_dim: int = 64
    hidden_dim: int = 256
    contrast_epochs: int = 50
    finetune_epochs: int = 200
    batch_size: int = 256
    contrast_lr: float = 1e-3
    finetune_lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.07
    patience: int = 25
    tabpfn_embedding_pca: int = 128
    token_count: int = 4
    attention_heads: int = 4
    attention_layers: int = 2
    dropout: float = 0.1
    validation_fraction: float = 0.2
    random_state: int = 42

    def validate(self) -> None:
        positive_ints = {
            "projection_dim": self.projection_dim,
            "hidden_dim": self.hidden_dim,
            "contrast_epochs": self.contrast_epochs,
            "finetune_epochs": self.finetune_epochs,
            "batch_size": self.batch_size,
            "patience": self.patience,
            "tabpfn_embedding_pca": self.tabpfn_embedding_pca,
            "token_count": self.token_count,
            "attention_heads": self.attention_heads,
            "attention_layers": self.attention_layers,
        }
        for name, value in positive_ints.items():
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}.")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive.")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1.")


class _ProjectionTower(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, projection_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


class _TwoModalAAMLayer(nn.Module):
    """One asymmetric cross-attention plus self-attention AAM block."""

    def __init__(self, projection_dim: int, hidden_dim: int, heads: int, dropout: float):
        super().__init__()
        self.img_from_tab = nn.MultiheadAttention(
            projection_dim, heads, dropout=dropout, batch_first=True
        )
        self.tab_from_img = nn.MultiheadAttention(
            projection_dim, heads, dropout=dropout, batch_first=True
        )
        self.tab_self = nn.MultiheadAttention(
            projection_dim, heads, dropout=dropout, batch_first=True
        )
        self.img_self = nn.MultiheadAttention(
            projection_dim, heads, dropout=dropout, batch_first=True
        )
        self.tab_cross_norm = nn.LayerNorm(projection_dim)
        self.img_cross_norm = nn.LayerNorm(projection_dim)
        self.tab_self_norm = nn.LayerNorm(projection_dim)
        self.img_self_norm = nn.LayerNorm(projection_dim)
        self.tab_ffn_norm = nn.LayerNorm(projection_dim)
        self.img_ffn_norm = nn.LayerNorm(projection_dim)
        self.tab_ffn = self._make_ffn(projection_dim, hidden_dim, dropout)
        self.img_ffn = self._make_ffn(projection_dim, hidden_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _make_ffn(projection_dim: int, hidden_dim: int, dropout: float) -> nn.Module:
        return nn.Sequential(
            nn.Linear(projection_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(
        self,
        tab_tokens: torch.Tensor,
        img_tokens: torch.Tensor,
        tab_alpha: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        img_context, _ = self.img_from_tab(
            query=img_tokens, key=tab_tokens, value=tab_tokens, need_weights=False
        )
        tab_context, _ = self.tab_from_img(
            query=tab_tokens, key=img_tokens, value=img_tokens, need_weights=False
        )
        img_tokens = self.img_cross_norm(img_tokens + self.dropout(img_context))
        tab_tokens = self.tab_cross_norm(
            tab_tokens + tab_alpha * self.dropout(tab_context)
        )

        img_self, _ = self.img_self(
            img_tokens, img_tokens, img_tokens, need_weights=False
        )
        tab_self, _ = self.tab_self(
            tab_tokens, tab_tokens, tab_tokens, need_weights=False
        )
        img_tokens = self.img_self_norm(img_tokens + self.dropout(img_self))
        tab_tokens = self.tab_self_norm(tab_tokens + self.dropout(tab_self))

        img_tokens = self.img_ffn_norm(
            img_tokens + self.dropout(self.img_ffn(img_tokens))
        )
        tab_tokens = self.tab_ffn_norm(
            tab_tokens + self.dropout(self.tab_ffn(tab_tokens))
        )
        return tab_tokens, img_tokens


class _TwoModalAAMRegressor(nn.Module):
    def __init__(
        self,
        projection_dim: int,
        hidden_dim: int,
        dropout: float,
        token_count: int,
        heads: int,
        layers: int,
    ):
        super().__init__()
        self.projection_dim = projection_dim
        self.token_count = token_count
        heads = max(1, min(heads, projection_dim))
        while projection_dim % heads != 0 and heads > 1:
            heads -= 1

        self.tab_tokenizer = nn.Linear(
            projection_dim, token_count * projection_dim
        )
        self.img_tokenizer = nn.Linear(
            projection_dim, token_count * projection_dim
        )
        self.tab_cls = nn.Parameter(torch.zeros(1, 1, projection_dim))
        self.img_cls = nn.Parameter(torch.zeros(1, 1, projection_dim))
        self.tab_type = nn.Parameter(
            torch.zeros(1, token_count + 1, projection_dim)
        )
        self.img_type = nn.Parameter(
            torch.zeros(1, token_count + 1, projection_dim)
        )
        self.layers = nn.ModuleList(
            [
                _TwoModalAAMLayer(
                    projection_dim=projection_dim,
                    hidden_dim=hidden_dim,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )

        # sigmoid(alpha) controls how strongly image context updates table tokens.
        self.tab_image_alpha = nn.Parameter(torch.tensor(0.0))
        self.gate = nn.Sequential(
            nn.Linear(projection_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.head = nn.Sequential(
            nn.Linear(projection_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _make_tokens(
        self,
        z: torch.Tensor,
        tokenizer: nn.Linear,
        cls_token: torch.Tensor,
        type_embedding: torch.Tensor,
    ) -> torch.Tensor:
        tokens = tokenizer(z).view(
            z.shape[0], self.token_count, self.projection_dim
        )
        cls = cls_token.expand(z.shape[0], -1, -1)
        return torch.cat([cls, tokens], dim=1) + type_embedding

    def forward(self, tab_z: torch.Tensor, img_z: torch.Tensor) -> torch.Tensor:
        tab_tokens = self._make_tokens(
            tab_z, self.tab_tokenizer, self.tab_cls, self.tab_type
        )
        img_tokens = self._make_tokens(
            img_z, self.img_tokenizer, self.img_cls, self.img_type
        )
        tab_alpha = torch.sigmoid(self.tab_image_alpha)
        for layer in self.layers:
            tab_tokens, img_tokens = layer(tab_tokens, img_tokens, tab_alpha)

        tab_cls = tab_tokens[:, 0]
        img_cls = img_tokens[:, 0]
        gate_input = torch.cat(
            [tab_cls, img_cls, tab_cls * img_cls, img_cls - tab_cls], dim=1
        )
        weights = torch.softmax(self.gate(gate_input), dim=1)
        fused = weights[:, :1] * tab_cls + weights[:, 1:] * img_cls
        return self.head(torch.cat([fused, tab_cls, img_cls], dim=1)).squeeze(1)


class TabPFNAAMTwoModal:
    """Two-stage TabPFN + image-embedding AAM regressor.

    Parameters
    ----------
    tabpfn_model_path:
        Optional local TabPFN-v3 checkpoint. If omitted, TabPFN applies its own
        default model-resolution behavior, which may download the checkpoint.
    categorical_features:
        Tabular column names or zero-based column indices treated as categorical.
    config:
        Training and architecture hyperparameters.
    device:
        PyTorch device used for projection and AAM training. ``None`` selects
        CUDA when available, otherwise CPU.
    verbose:
        Print periodic training progress.
    """

    MODEL_NAME = "TabPFNAAMTwoModal"
    SHORT_NAME = "tabpfnaamtwomodal"

    def __init__(
        self,
        tabpfn_model_path: str | Path | None = None,
        categorical_features: Sequence[str | int] | None = None,
        config: AAMConfig | None = None,
        device: str | torch.device | None = None,
        verbose: bool = False,
    ):
        self.tabpfn_model_path = (
            None if tabpfn_model_path is None else Path(tabpfn_model_path)
        )
        self.categorical_features = list(categorical_features or [])
        self.config = config or AAMConfig()
        self.config.validate()
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.verbose = verbose

        self.tabpfn_encoder_: TabPFNRegressor | None = None
        self.tab_embedding_scaler_: StandardScaler | None = None
        self.tab_embedding_pca_: PCA | None = None
        self.image_scaler_: StandardScaler | None = None
        self.target_scaler_: StandardScaler | None = None
        self.tab_tower_: _ProjectionTower | None = None
        self.image_tower_: _ProjectionTower | None = None
        self.aam_model_: _TwoModalAAMRegressor | None = None
        self.tabular_columns_: list[str] = []
        self.image_embedding_dim_: int | None = None
        self.best_validation_mse_: float | None = None
        self.history_: list[dict[str, float | int | str]] = []

    def fit(
        self,
        x_tabular: pd.DataFrame,
        x_image: np.ndarray | pd.DataFrame,
        y: Sequence[float] | np.ndarray | pd.Series,
        *,
        x_val_tabular: pd.DataFrame | None = None,
        x_val_image: np.ndarray | pd.DataFrame | None = None,
        y_val: Sequence[float] | np.ndarray | pd.Series | None = None,
    ) -> "TabPFNAAMTwoModal":
        """Fit the complete two-stage model.

        Validation inputs must either all be supplied or all be omitted. When
        omitted, ``validation_fraction`` of the rows is held out automatically.
        """

        x_tabular = self._validate_tabular(x_tabular, fitting=True)
        x_image_np = self._as_image_matrix(x_image)
        y_np = self._as_target(y)
        self._check_row_counts(x_tabular, x_image_np, y_np)
        if len(x_tabular) < 4:
            raise ValueError("At least four rows are required.")

        supplied = (x_val_tabular is not None, x_val_image is not None, y_val is not None)
        if any(supplied) and not all(supplied):
            raise ValueError(
                "Supply x_val_tabular, x_val_image and y_val together, or omit all three."
            )

        if all(supplied):
            train_tab = x_tabular.reset_index(drop=True)
            train_img = x_image_np
            train_y = y_np
            val_tab = self._validate_tabular(x_val_tabular, fitting=False).reset_index(drop=True)
            val_img = self._as_image_matrix(x_val_image)
            val_y_np = self._as_target(y_val)
            self._check_row_counts(val_tab, val_img, val_y_np)
        else:
            train_idx, val_idx = train_test_split(
                np.arange(len(x_tabular)),
                test_size=self.config.validation_fraction,
                random_state=self.config.random_state,
            )
            train_tab = x_tabular.iloc[train_idx].reset_index(drop=True)
            val_tab = x_tabular.iloc[val_idx].reset_index(drop=True)
            train_img, val_img = x_image_np[train_idx], x_image_np[val_idx]
            train_y, val_y_np = y_np[train_idx], y_np[val_idx]

        self.image_embedding_dim_ = train_img.shape[1]
        if val_img.shape[1] != self.image_embedding_dim_:
            raise ValueError("Training and validation image dimensions differ.")

        self._set_random_seeds()
        train_tab_emb = self._fit_tabpfn_embeddings(train_tab, train_y)
        val_tab_emb = self._transform_tabpfn_embeddings(val_tab)
        train_img_emb = self._fit_image_embeddings(train_img)
        val_img_emb = self._transform_image_embeddings(val_img)

        self.history_ = []
        self._fit_contrastive_stage(train_tab_emb, train_img_emb)
        self._fit_aam_stage(
            train_tab_emb,
            train_img_emb,
            train_y,
            val_tab_emb,
            val_img_emb,
            val_y_np,
        )
        return self

    def predict(
        self,
        x_tabular: pd.DataFrame,
        x_image: np.ndarray | pd.DataFrame,
    ) -> np.ndarray:
        """Predict continuous targets for paired tabular/image rows."""

        self._require_fitted()
        tabular = self._validate_tabular(x_tabular, fitting=False)
        image = self._as_image_matrix(x_image)
        if len(tabular) != len(image):
            raise ValueError("x_tabular and x_image must contain the same number of rows.")
        if image.shape[1] != self.image_embedding_dim_:
            raise ValueError(
                f"Expected {self.image_embedding_dim_} image features, got {image.shape[1]}."
            )

        tab_emb = self._transform_tabpfn_embeddings(tabular)
        img_emb = self._transform_image_embeddings(image)
        loader = self._loader(tab_emb, img_emb, shuffle=False)
        predictions: list[np.ndarray] = []
        assert self.tab_tower_ is not None
        assert self.image_tower_ is not None
        assert self.aam_model_ is not None
        assert self.target_scaler_ is not None
        self.tab_tower_.eval()
        self.image_tower_.eval()
        self.aam_model_.eval()
        with torch.no_grad():
            for tab_batch, img_batch in loader:
                tab_z = self.tab_tower_(tab_batch.to(self.device))
                img_z = self.image_tower_(img_batch.to(self.device))
                predictions.append(self.aam_model_(tab_z, img_z).cpu().numpy())
        scaled = np.concatenate(predictions).reshape(-1, 1)
        return self.target_scaler_.inverse_transform(scaled).ravel()

    def _fit_tabpfn_embeddings(
        self, x_tabular: pd.DataFrame, y: np.ndarray
    ) -> np.ndarray:
        categorical_indices = self._categorical_indices(x_tabular)
        kwargs = dict(
            version=ModelVersion.V3,
            random_state=self.config.random_state,
            categorical_features_indices=categorical_indices,
            ignore_pretraining_limits=True,
        )
        if self.tabpfn_model_path is not None:
            if not self.tabpfn_model_path.is_file():
                raise FileNotFoundError(
                    f"TabPFN-v3 checkpoint not found: {self.tabpfn_model_path}"
                )
            kwargs["model_path"] = self.tabpfn_model_path
        self.tabpfn_encoder_ = TabPFNRegressor.create_default_for_version(**kwargs)
        self.tabpfn_encoder_.fit(x_tabular, y)
        embeddings = self._get_tabpfn_embeddings(x_tabular, data_source="train")

        self.tab_embedding_scaler_ = StandardScaler()
        scaled = self.tab_embedding_scaler_.fit_transform(embeddings)
        components = min(
            self.config.tabpfn_embedding_pca,
            scaled.shape[1],
            max(1, scaled.shape[0] - 1),
        )
        self.tab_embedding_pca_ = PCA(
            n_components=components, random_state=self.config.random_state
        )
        return self.tab_embedding_pca_.fit_transform(scaled).astype(np.float32)

    def _transform_tabpfn_embeddings(self, x_tabular: pd.DataFrame) -> np.ndarray:
        assert self.tab_embedding_scaler_ is not None
        assert self.tab_embedding_pca_ is not None
        embeddings = self._get_tabpfn_embeddings(x_tabular, data_source="test")
        scaled = self.tab_embedding_scaler_.transform(embeddings)
        return self.tab_embedding_pca_.transform(scaled).astype(np.float32)

    def _get_tabpfn_embeddings(
        self, x_tabular: pd.DataFrame, data_source: str
    ) -> np.ndarray:
        assert self.tabpfn_encoder_ is not None
        embeddings = np.asarray(
            self.tabpfn_encoder_.get_embeddings(
                x_tabular, data_source=data_source
            )
        )
        if embeddings.ndim == 3:
            embeddings = embeddings.mean(axis=0)
        if embeddings.ndim != 2:
            raise RuntimeError(
                f"Expected 2-D TabPFN embeddings, got shape {embeddings.shape}."
            )
        return embeddings.astype(np.float32)

    def _fit_image_embeddings(self, image: np.ndarray) -> np.ndarray:
        self.image_scaler_ = StandardScaler()
        return self.image_scaler_.fit_transform(image).astype(np.float32)

    def _transform_image_embeddings(self, image: np.ndarray) -> np.ndarray:
        assert self.image_scaler_ is not None
        return self.image_scaler_.transform(image).astype(np.float32)

    def _fit_contrastive_stage(
        self, tab_embeddings: np.ndarray, image_embeddings: np.ndarray
    ) -> None:
        cfg = self.config
        self.tab_tower_ = _ProjectionTower(
            tab_embeddings.shape[1], cfg.hidden_dim, cfg.projection_dim
        ).to(self.device)
        self.image_tower_ = _ProjectionTower(
            image_embeddings.shape[1], cfg.hidden_dim, cfg.projection_dim
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            list(self.tab_tower_.parameters())
            + list(self.image_tower_.parameters()),
            lr=cfg.contrast_lr,
            weight_decay=cfg.weight_decay,
        )
        loader = self._loader(tab_embeddings, image_embeddings, shuffle=True)

        for epoch in range(cfg.contrast_epochs):
            self.tab_tower_.train()
            self.image_tower_.train()
            losses: list[float] = []
            for tab_batch, img_batch in loader:
                if len(tab_batch) < 2:
                    continue
                tab_z = self.tab_tower_(tab_batch.to(self.device))
                img_z = self.image_tower_(img_batch.to(self.device))
                logits = tab_z @ img_z.T / cfg.temperature
                labels = torch.arange(len(tab_batch), device=self.device)
                loss = 0.5 * (
                    F.cross_entropy(logits, labels)
                    + F.cross_entropy(logits.T, labels)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            mean_loss = float(np.mean(losses)) if losses else float("nan")
            self.history_.append(
                {"stage": "contrastive", "epoch": epoch + 1, "train_loss": mean_loss}
            )
            if self.verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
                print(
                    f"Contrastive epoch {epoch + 1}/{cfg.contrast_epochs}: "
                    f"loss={mean_loss:.6f}"
                )

    def _fit_aam_stage(
        self,
        train_tab: np.ndarray,
        train_img: np.ndarray,
        train_y: np.ndarray,
        val_tab: np.ndarray,
        val_img: np.ndarray,
        val_y: np.ndarray,
    ) -> None:
        cfg = self.config
        assert self.tab_tower_ is not None
        assert self.image_tower_ is not None
        for parameter in self.tab_tower_.parameters():
            parameter.requires_grad = False
        for parameter in self.image_tower_.parameters():
            parameter.requires_grad = False

        self.aam_model_ = _TwoModalAAMRegressor(
            projection_dim=cfg.projection_dim,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            token_count=cfg.token_count,
            heads=cfg.attention_heads,
            layers=cfg.attention_layers,
        ).to(self.device)
        self.target_scaler_ = StandardScaler()
        train_y_scaled = self.target_scaler_.fit_transform(
            train_y.reshape(-1, 1)
        ).ravel().astype(np.float32)
        val_y_scaled = self.target_scaler_.transform(
            val_y.reshape(-1, 1)
        ).ravel().astype(np.float32)

        train_loader = self._loader(
            train_tab, train_img, train_y_scaled, shuffle=True
        )
        val_loader = self._loader(val_tab, val_img, val_y_scaled, shuffle=False)
        optimizer = torch.optim.AdamW(
            self.aam_model_.parameters(),
            lr=cfg.finetune_lr,
            weight_decay=cfg.weight_decay,
        )

        best_state: dict[str, torch.Tensor] | None = None
        best_loss = float("inf")
        bad_epochs = 0
        for epoch in range(cfg.finetune_epochs):
            self.tab_tower_.eval()
            self.image_tower_.eval()
            self.aam_model_.train()
            losses: list[float] = []
            for tab_batch, img_batch, target_batch in train_loader:
                with torch.no_grad():
                    tab_z = self.tab_tower_(tab_batch.to(self.device))
                    img_z = self.image_tower_(img_batch.to(self.device))
                prediction = self.aam_model_(tab_z, img_z)
                loss = F.mse_loss(prediction, target_batch.to(self.device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))

            validation_loss = self._validation_mse(val_loader)
            train_loss = float(np.mean(losses)) if losses else float("nan")
            self.history_.append(
                {
                    "stage": "aam_regression",
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                }
            )
            if self.verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
                print(
                    f"AAM epoch {epoch + 1}/{cfg.finetune_epochs}: "
                    f"train_mse={train_loss:.6f}, val_mse={validation_loss:.6f}"
                )

            if validation_loss < best_loss:
                best_loss = validation_loss
                bad_epochs = 0
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in self.aam_model_.state_dict().items()
                }
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    break

        if best_state is None:
            raise RuntimeError("AAM training did not produce a valid checkpoint.")
        self.aam_model_.load_state_dict(best_state)
        self.best_validation_mse_ = best_loss

    def _validation_mse(self, loader: DataLoader) -> float:
        assert self.tab_tower_ is not None
        assert self.image_tower_ is not None
        assert self.aam_model_ is not None
        self.tab_tower_.eval()
        self.image_tower_.eval()
        self.aam_model_.eval()
        losses: list[float] = []
        with torch.no_grad():
            for tab_batch, img_batch, target_batch in loader:
                tab_z = self.tab_tower_(tab_batch.to(self.device))
                img_z = self.image_tower_(img_batch.to(self.device))
                prediction = self.aam_model_(tab_z, img_z)
                losses.append(
                    float(
                        F.mse_loss(
                            prediction, target_batch.to(self.device)
                        ).cpu()
                    )
                )
        return float(np.mean(losses))

    def _loader(
        self,
        tab_embeddings: np.ndarray,
        image_embeddings: np.ndarray,
        targets: np.ndarray | None = None,
        *,
        shuffle: bool,
    ) -> DataLoader:
        tensors = [
            torch.from_numpy(tab_embeddings.astype(np.float32, copy=False)),
            torch.from_numpy(image_embeddings.astype(np.float32, copy=False)),
        ]
        if targets is not None:
            tensors.append(torch.from_numpy(targets.astype(np.float32, copy=False)))
        dataset = TensorDataset(*tensors)
        generator = torch.Generator().manual_seed(self.config.random_state)
        return DataLoader(
            dataset,
            batch_size=min(self.config.batch_size, len(dataset)),
            shuffle=shuffle,
            drop_last=shuffle and len(dataset) >= self.config.batch_size,
            generator=generator if shuffle else None,
        )

    def _categorical_indices(self, x_tabular: pd.DataFrame) -> list[int]:
        indices: list[int] = []
        for feature in self.categorical_features:
            if isinstance(feature, str):
                if feature not in x_tabular.columns:
                    raise ValueError(f"Unknown categorical feature: {feature}")
                index = x_tabular.columns.get_loc(feature)
                if not isinstance(index, (int, np.integer)):
                    raise ValueError(f"Duplicate tabular column name: {feature}")
                indices.append(int(index))
            else:
                index = int(feature)
                if not 0 <= index < x_tabular.shape[1]:
                    raise ValueError(f"Categorical feature index out of range: {index}")
                indices.append(index)
        return sorted(set(indices))

    def _validate_tabular(
        self, x_tabular: pd.DataFrame | None, *, fitting: bool
    ) -> pd.DataFrame:
        if not isinstance(x_tabular, pd.DataFrame):
            raise TypeError("x_tabular must be a pandas DataFrame.")
        if x_tabular.empty:
            raise ValueError("x_tabular must not be empty.")
        if fitting:
            if not x_tabular.columns.is_unique:
                raise ValueError("Tabular column names must be unique.")
            self.tabular_columns_ = list(x_tabular.columns)
        elif list(x_tabular.columns) != self.tabular_columns_:
            raise ValueError(
                "Tabular columns and their order must match the training data."
            )
        return x_tabular.copy()

    @staticmethod
    def _as_image_matrix(
        x_image: np.ndarray | pd.DataFrame | None,
    ) -> np.ndarray:
        if x_image is None:
            raise TypeError("x_image must be supplied.")
        image = (
            x_image.to_numpy(dtype=np.float32)
            if isinstance(x_image, pd.DataFrame)
            else np.asarray(x_image, dtype=np.float32)
        )
        if image.ndim != 2 or image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("x_image must be a non-empty 2-D embedding matrix.")
        if not np.isfinite(image).all():
            raise ValueError("x_image contains NaN or infinite values.")
        return image

    @staticmethod
    def _as_target(
        y: Sequence[float] | np.ndarray | pd.Series | None,
    ) -> np.ndarray:
        if y is None:
            raise TypeError("y must be supplied.")
        target = np.asarray(y, dtype=np.float32).reshape(-1)
        if len(target) == 0 or not np.isfinite(target).all():
            raise ValueError("y must contain finite regression targets.")
        return target

    @staticmethod
    def _check_row_counts(
        x_tabular: pd.DataFrame, x_image: np.ndarray, y: np.ndarray
    ) -> None:
        if not (len(x_tabular) == len(x_image) == len(y)):
            raise ValueError(
                "x_tabular, x_image and y must contain the same number of rows."
            )

    def _set_random_seeds(self) -> None:
        np.random.seed(self.config.random_state)
        torch.manual_seed(self.config.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.random_state)

    def _require_fitted(self) -> None:
        if self.aam_model_ is None or self.tabpfn_encoder_ is None:
            raise RuntimeError("Call fit before predict.")
