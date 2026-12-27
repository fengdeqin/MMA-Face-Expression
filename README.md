# FER2013 论文三分类基线

[![FER2013 tests](https://github.com/fengdeqin/MMA-Face-Expression/actions/workflows/tests.yml/badge.svg?branch=release%2F1.0.1-paper-3class)](https://github.com/fengdeqin/MMA-Face-Expression/actions/workflows/tests.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)](requirements.txt)
[![PyTorch 2.6.0](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C)](requirements.txt)

使用 PyTorch 和 DenseNet121 区分 FER2013 中的 **开心（happy）、中性（neutral）和惊讶（surprise）**。三种表情保留原始标签。默认流程跳过另外四类的目录，原始图片与标签均保留。

[实验指南](docs/experiments.md) · [训练入口](build_densenet.py) · [主分支的三组对照实验](https://github.com/fengdeqin/MMA-Face-Expression/tree/main)

## 研究背景与个人工作

本项目从硕士阶段的团队七分类实验发展而来。我将论文三分类方案整理为独立基线，加入训练数据去重、分阶段微调和逐类评估。早期脚本和 Notebook 已整理到[历史实验目录](legacy/README.md)。

## 训练与验证流程

```mermaid
flowchart TD
    A["FER2013 · 开心、中性、惊讶"] --> B["按 SHA-256 比对图片 · 从训练侧排除测试集副本"]
    B --> C["按类别留出验证集 · 仅对训练集采样和增强"]
    C --> D["DenseNet121 · 先训练分类头，再微调最后一个稠密块"]
    D --> E["按验证损失选择 best.pth"]
    E --> F["在原始测试集评估 Accuracy / Macro-F1 / Macro-AUC"]
```

- **数据检查**　训练侧去除字节完全相同的副本和标签冲突文件。原始测试集保留 3,838 张图片。该检查无法识别同一人的不同照片。
- **迁移学习**　将图像转换为 224 × 224 RGB，使用 ImageNet 预训练参数、标签平滑、余弦退火与早停。
- **对照方法**　七分类模型也可以在这 3,838 张图片上只保留三类候选，重新计算概率。这样两种方案具有相同的测试图片和答案范围。

## 快速开始

使用 Python 3.11 或 3.12，在仓库根目录运行以下命令。离线测试使用临时图片，无需下载 FER2013 或模型权重。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

已有 FER2013 数据时，可使用以下命令检查划分。该操作不会启动训练。

```bash
python build_densenet.py --prepare-only --data-dir data/fer2013
```

在 `runs/` 中查看 `excluded.csv`、`splits.csv` 和 `counts.json`，分别核对排除原因、样本归属与类别数量。训练、可选 Optuna 调参与复评步骤见[实验指南](docs/experiments.md)。

## 代码导航

| 入口 | 用途 |
| --- | --- |
| [fer2013.py](fer2013.py) | 选择类别、去重、划分和增强 |
| [build_densenet.py](build_densenet.py) | 三分类与七分类训练、候选限制和复评 |
| [fer_report.py](fer_report.py) | 逐类指标、混淆矩阵和 ROC 曲线 |
| [tests/](tests/) | 数据隔离、类别顺序、模型加载与下载校验测试 |

## 适用范围与权重

三分类假设输入属于上述三类。遇到其他表情时，模型仍会返回三者之一。历史测试集参与过类别选择，独立验证需另用未参与决策的样本。

[v1.0.1](https://github.com/fengdeqin/MMA-Face-Expression/releases/tag/v1.0.1) 未发布配套的 PyTorch 检查点。复评需要本地 `best.pth` 和测试图片。使用 `python download_weights.py --list` 可查看权重发布状态。历史标签中的 `.keras` 与当前评估入口不兼容。
