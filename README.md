# WaferBAG 独立实现

本目录包含可独立运行的 WaferBAG 图像-表格回归代码。将整个目录复制到新的 GitHub 仓库后，不需要导入 MulTaBench 项目的其他源码。

## 重要：数据划分必须由使用者提供

使用者必须在运行前自行准备并提供以下三个已经划分好的数据集：

1. 训练集 `train.npz`
2. 验证集 `validation.npz`
3. 测试集 `test.npz`

本代码不会将一个完整数据集自动划分为训练集、验证集和测试集，也不会在三个集合之间移动样本。验证集仅用于早停和最优模型选择，测试集仅在训练结束后用于最终评估。TabPFN、StandardScaler、PCA和WaferBAG的拟合均不会使用验证集或测试集标签。

使用者需要自行保证数据划分符合实验协议。对于半导体晶圆数据，建议使用LOT互斥划分，避免同一个生产LOT的晶圆同时出现在训练集、验证集和测试集中。

## 目录结构

```text
WaferBAG/
|-- __init__.py
|-- model.py                 # WaferBAG模型
|-- tabular_extractor.py     # TabPFN五折OOF提取和缓存
|-- train.py                 # 训练、验证和测试入口
|-- config.example.json      # 配置模板
|-- requirements.txt
|-- pyproject.toml
|-- run.bat
|-- .gitignore
`-- README.md
```

## 模型功能

代码包含：

- DINOv2 patch token的一维自适应平均池化；
- 默认16个图像token和16个表格token；
- 图像到表格、表格到图像的双向Cross-Attention；
- 表示级对比学习RCL；
- 使用批内均匀负样本的图像-表格匹配ITM；
- 任务感知的特征级门控融合；
- 基于验证集早停的回归训练。

表格分支提供无目标泄漏的TabPFN-v3特征提取。训练集采用五折OOF方式：每个训练样本都作为无标签查询，其对应的TabPFN上下文不包含该样本。验证集和测试集作为无标签查询，仅使用完整训练集及训练标签构建上下文。

## 使用者必须提供的内容

本代码不负责：

- train/validation/test数据划分；
- 原始WAT数据清洗和缺失值填充；
- 类别变量数值化；
- 目标变换和逆变换；
- DINOv2图像预处理和patch特征提取；
- TabPFN-v3检查点的训练。

使用者必须提供：

- 三个已经划分好的NPZ文件；
- 三个集合中有限值、数值化的WAT矩阵；
- 三个集合中预先提取的图像patch特征；
- 三个集合的目标值；
- 可选的训练集LOT或分组编号；
- 可用的TabPFN-v3检查点，或可正常工作的TabPFN自动模型配置。

## NPZ数据格式

### 训练集

```text
wat_raw                 [N_train, D_wat]
image_patch_features   [N_train, P, D_image]
targets                 [N_train] 或 [N_train, 1]
lot_ids                 [N_train]，可选
```

### 验证集

```text
wat_raw                 [N_validation, D_wat]
image_patch_features   [N_validation, P, D_image]
targets                 [N_validation] 或 [N_validation, 1]
```

### 测试集

```text
wat_raw                 [N_test, D_wat]
image_patch_features   [N_test, P, D_image]
targets                 [N_test] 或 [N_test, 1]
```

同一文件中的WAT、图像、目标和可选分组数组必须按第0维严格对齐。输入不能包含NaN或无穷值。DINOv2 ViT-S/14的典型图像特征形状为`[N, 256, 384]`，不包含CLS token。

NPZ文件需要在本项目外部准备。例如：

```python
import numpy as np

np.savez_compressed(
    "train.npz",
    wat_raw=wat_train.astype("float32"),
    image_patch_features=image_train.astype("float32"),
    targets=y_train.astype("float32"),
    lot_ids=lot_train,
)
```

## 安装

要求Python 3.10或更高版本：

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

需要GPU时，应根据本机CUDA版本安装对应的PyTorch版本。

## TabPFN检查点

示例配置使用：

```json
"model_path": "env"
```

运行前设置检查点环境变量：

```powershell
$env:TABPFNV3_REGRESSOR_CKPT = "D:\path\to\tabpfn-v3-regressor-v3_default.ckpt"
```

也可以将JSON中的`env`改成检查点路径或`auto`。相对路径以JSON配置文件所在目录为基准。

## 配置

复制配置模板：

```powershell
Copy-Item config.example.json config.json
```

然后修改`config.json`中的数据路径和维度。

| 配置字段 | 含义 |
|---|---|
| `data_info.wat_input_dim` | 使用者提供的原始数值化WAT维数 |
| `data_info.wat_feature_dim` | TabPFN、标准化和PCA后的预期维数 |
| `data_info.image_patch_count` | 外部图像patch token数量 |
| `data_info.image_patch_dim` | 每个图像patch token的维数 |
| `splits.*.path` | 使用者提供的固定数据集路径 |
| `splits.train.group_key` | 可选的训练集LOT/分组数组键 |
| `table_feature_extraction.mode` | `tabpfn_oof`或`precomputed` |
| `table_feature_extraction.cache_path` | 表格特征缓存位置 |
| `table_feature_extraction.reuse_cache` | 是否复用指纹一致的已有特征 |
| `output_dir` | 模型和结果保存目录 |

提供`splits.train.group_key`时使用五折`GroupKFold`，确保同一LOT不会同时进入某一折的TabPFN上下文和查询集。训练文件没有分组编号时，应删除`group_key`字段，此时使用带固定随机种子的普通五折`KFold`。

## 特征保存与复用

首次以`tabpfn_oof`模式运行时保存：

```text
tabpfn_oof_features.npz
tabpfn_oof_features.metadata.json
tabpfn_oof_features.transformers.joblib
```

文件包含训练集OOF特征、验证集特征、测试集特征、训练折号、StandardScaler、PCA、提取配置和SHA-256数据指纹。

当`reuse_cache=true`时，后续运行只有在以下内容均未改变时才复用已有特征：

- 训练、验证和测试WAT数组；
- 训练标签；
- 训练LOT/分组编号；
- TabPFN版本和检查点信息；
- 折数、PCA维数、估计器数量、随机种子和类别列配置。

任一内容发生变化时，缓存会被判定为过期并自动重新提取。

若使用者已经通过其他流程提取好最终表格特征，可以设置：

```json
"table_feature_extraction": {
  "mode": "precomputed"
}
```

此时三个split中的`wat_key`应直接指向形状为`[N, q]`的最终特征，`data_info.wat_feature_dim`必须等于`q`。

## 运行

在本目录中执行：

```powershell
python train.py --config config.json
```

Windows也可以使用：

```powershell
run.bat config.json
```

## 输出文件

| 文件 | 内容 |
|---|---|
| `best_model.pt` | 最佳验证集检查点、模型配置和表格提取信息 |
| `history.json` | 预训练和微调损失 |
| `metrics.json` | 测试集R2、MAE、RMSE、样本量和配置 |
| `test_predictions.csv` | 测试集真实值与预测值 |
| `tabpfn_oof_features.npz` | 可复用的表格特征缓存 |

代码不会自动执行目标逆变换。如果使用者提供的是外部变换后的目标，预测值和评估指标也处于该变换空间，需要使用者自行执行逆变换。

## 直接调用模型

```python
import torch
from model import WaferBAG, WaferBAGConfig

model = WaferBAG(WaferBAGConfig(wat_dim=128, image_dim=384))
wat = torch.randn(8, 128)
image = torch.randn(8, 256, 384)

pretraining_losses = model.pretraining_loss(wat, image)
prediction = model(wat, image)
details = model(wat, image, return_details=True)
```

## 独立运行边界

本目录在源码层面不依赖MulTaBench，但仍依赖`requirements.txt`中的第三方Python库，以及使用者提供的数据文件、图像特征和模型检查点。复现实验结果还需要使用完全一致的数据划分、目标定义、检查点、特征提取参数和训练预算。
