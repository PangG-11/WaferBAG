"""Minimal example using precomputed image embeddings."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from tabpfnaamtwomodal import AAMConfig, TabPFNAAMTwoModal


def main() -> None:
    rng = np.random.default_rng(42)
    row_count = 120
    x_tabular = pd.DataFrame(
        {
            "temperature": rng.normal(size=row_count),
            "pressure": rng.normal(size=row_count),
            "material": rng.choice(["A", "B", "C"], size=row_count),
        }
    )
    # Replace this matrix with DINO/CLIP/etc. embeddings paired row-by-row.
    x_image = rng.normal(size=(row_count, 30)).astype(np.float32)
    y = (
        2.0 * x_tabular["temperature"].to_numpy()
        - 0.8 * x_tabular["pressure"].to_numpy()
        + 0.3 * x_image[:, 0]
        + rng.normal(scale=0.1, size=row_count)
    ).astype(np.float32)

    # For a quick demonstration only. Use AAMConfig() for the original defaults.
    config = AAMConfig(contrast_epochs=2, finetune_epochs=5, patience=3)
    model = TabPFNAAMTwoModal(
        tabpfn_model_path=os.getenv("TABPFNV3_REGRESSOR_CKPT"),
        categorical_features=["material"],
        config=config,
        verbose=True,
    )
    model.fit(x_tabular, x_image, y)
    predictions = model.predict(x_tabular.iloc[:5], x_image[:5])
    print("Predictions:", predictions)


if __name__ == "__main__":
    main()
