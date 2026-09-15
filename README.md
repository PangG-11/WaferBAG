# TabPFNAAMTwoModal

这是WaferBAG实现。


## 文件

- `tabpfnaamtwomodal.py`：完整方法实现。
- `example.py`：最小可运行示例。
- `requirements.txt`：与原项目一致的核心依赖版本。
- `pyproject.toml`：可安装包配置。

## 安装

```bash
python -m pip install .
```

如果只想在当前目录直接运行，也可以使用
`python -m pip install -r requirements.txt`，然后执行 `python example.py`。

如果已有本地 TabPFN-v3 回归 checkpoint，可设置：

```powershell
$env:TABPFNV3_REGRESSOR_CKPT = "D:\path\to\tabpfn-v3-regressor.ckpt"
```

也可以直接把路径传给 `TabPFNAAMTwoModal(tabpfn_model_path=...)`。如果不提供路径，TabPFN 将采用自身的默认模型解析方式，必要时可能访问网络下载模型。

## 输入格式

- `x_tabular`：`pandas.DataFrame`，原始数值/类别表格特征。
- `x_image`：形状为 `[样本数, 图像特征维度]` 的 NumPy 数组或 DataFrame。
- `y`：连续回归目标。
- 三者必须严格按行对应。

共享版接收预计算图像 embedding，不绑定具体视觉编码器。可以使用 DINO、CLIP 或其他视觉模型；训练集、验证集和测试集必须采用相同编码器和维度。

## 使用

```python
from tabpfnaamtwomodal import AAMConfig, TabPFNAAMTwoModal

model = TabPFNAAMTwoModal(
    tabpfn_model_path="path/to/tabpfn-v3-regressor.ckpt",
    categorical_features=["material_type"],
    config=AAMConfig(),
    device="cuda",
)

model.fit(train_table, train_image_embeddings, train_y)
predictions = model.predict(test_table, test_image_embeddings)
```

如果不显式提供验证集，`fit` 会按 `validation_fraction=0.2` 自动划分。也可以传入：

```python
model.fit(
    train_table,
    train_image_embeddings,
    train_y,
    x_val_tabular=val_table,
    x_val_image=val_image_embeddings,
    y_val=val_y,
)
```

运行示例：

```bash
python example.py
```

## 当前限制

- 仅实现回归任务。
- 至少需要 4 个配对样本；实际训练建议使用更多数据。
- 不包含原始图像读取和视觉编码器，调用者应提前生成图像 embedding。
- TabPFN-v3 checkpoint 的许可和分发条件需由使用者单独确认；本目录不包含模型权重。
