# FER2013 人脸表情识别与分类策略对照

[![FER2013 tests](https://github.com/fengdeqin/MMA-Face-Expression/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/fengdeqin/MMA-Face-Expression/actions/workflows/tests.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)](requirements.txt)
[![PyTorch 2.6.0](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C)](requirements.txt)

**当任务只关心开心、中性和惊讶三种表情时，值得为它们单独训练一个模型吗？** 这个项目用 PyTorch 和 DenseNet121 在 FER2013 上比较两种做法。一个模型只学习这三类，另一个学习全部七类，再在预测时限制候选答案。

[实验指南](docs/experiments.md) · [对照实验代码](compare_fer2013.py) · [论文三分类分支](https://github.com/fengdeqin/MMA-Face-Expression/tree/release/1.0.1-paper-3class)

## 如何让两种方法回答同一个问题

直接比较七分类和三分类的准确率会把任务难度混在一起。这里先固定测试图片和候选答案，再逐图统计两种方法都答对、都答错和只有一方答对的样本数。

| 对照任务 | 直接训练 | 从七分类模型得到答案 | 测试范围 |
| --- | --- | --- | --- |
| 具体表情 | 学习开心、中性、惊讶 | 取这三类的原始分数，重新计算 softmax | 仅这三类，共 3,838 张 |
| 情绪倾向 | 学习负向、中性、正向 | 对同组表情的预测概率求和 | 全部七类，共 7,178 张 |

**为什么要合并概率？** 假设一张图的开心概率是 0.35，愤怒、厌恶、恐惧、悲伤各为 0.12，中性和惊讶合计 0.17。概率最高的单一表情是开心，但四种负向表情合计为 0.48，负向组反而最高。[倾向映射](fer2013.py)还支持将惊讶从中性改归正向，检查结论对分组方式的敏感程度。

## 从数据到评估

```mermaid
flowchart TD
    A["FER2013 原始七类"] --> B["按文件内容去重 · 训练侧排除冲突与测试集副本"]
    B --> C["分层划分训练集与验证集 · 仅对训练集采样"]
    C --> D["只保留论文三类"]
    C --> E["保留七种表情"]
    C --> F["映射为三种倾向"]
    D --> G["分别微调 DenseNet121 · 按验证损失选择检查点"]
    E --> G
    F --> G
    G --> H["同一批测试图逐图配对 · Accuracy / Macro-F1 / Macro-AUC"]
```

- **数据隔离**　对照实验统一在七类上计算 SHA-256，保留原始测试集。在本次数据检查中，训练目录有 **703 份文件**与测试图片完全相同。程序从训练侧排除这些文件，合并其余同标签副本，整组排除冲突标注，并记录原因。
- **分阶段微调**　将灰度图转为 224 × 224 RGB。先训练分类头，再解冻最后一个稠密块和归一化层，保持其余冻结层的 BatchNorm 统计量不变。
- **误差分析**　除总体准确率外，报告逐类 F1、One-vs-Rest AUC 和混淆矩阵。结合逐图预测和配对计数，定位两套方案产生差异的样本。

## 项目背景与个人工作

项目源于硕士阶段的团队七分类实验。论文聚焦开心、中性和惊讶，保留其原始标签。我将项目迁移到个人仓库，整理了论文三分类基线，并扩展为七分类、论文三分类与情绪倾向的对照实验。后续工作包括数据去重、统一划分、逐图配对分析和自动化测试。

[早期实验归档](legacy/README.md)保留了团队阶段的脚本和 Notebook，便于追溯模型与数据处理方式的变化。

## 快速开始

在项目根目录使用 Python 3.11 或 3.12。以下命令运行离线单元测试，不需要下载数据集或模型权重。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

已有 FER2013 时，可先检查七类划分。数据目录下应有 `train/<类别>/` 和 `test/<类别>/`。此命令不会训练模型。

```bash
python build_densenet.py --classes 7 --prepare-only --data-dir data/fer2013
```

输出位于 `runs/`。先看 `excluded.csv` 中每个文件的排除原因，再用 `splits.csv` 核对最终划分。自动下载、独立训练、三组对照及复评命令见[实验指南](docs/experiments.md)。

## 代码导航

| 入口 | 用途 |
| --- | --- |
| [fer2013.py](fer2013.py) | 标签定义、去重、分层划分、数据增强和倾向映射 |
| [build_densenet.py](build_densenet.py) | 单模型训练、可选 Optuna 调参和本地检查点复评 |
| [compare_fer2013.py](compare_fer2013.py) | 统一划分、三组训练、候选限制和配对分析 |
| [fer_report.py](fer_report.py) | 分类报告、混淆矩阵、ROC 曲线和指标汇总 |
| [tests/](tests/) | 数据隔离、标签映射、模型加载与下载校验测试 |

## 版本与研究边界

- [v1.0.1](https://github.com/fengdeqin/MMA-Face-Expression/releases/tag/v1.0.1) 保留论文三分类基线，默认只在三类内去重。[v1.0.2](https://github.com/fengdeqin/MMA-Face-Expression/releases/tag/v1.0.2) 增加统一划分与[探索性实验记录](experiments/1.0.2/README.md)。
- 三类限选只适用于已知输入属于这三种表情的场景。倾向标签来自人为分组，不能据此判断人物的真实感受。
- 七分类训练使用更多图片和更新步数。历史测试集也参与过类别选择，现有记录用于内部比较。独立验证还需控制训练预算、重复多个随机种子并使用未参与决策的数据。
- 两个版本均未发布配套的 PyTorch 权重。复评需要本地 `best.pth` 和测试图片。用 `python download_weights.py --list` 可离线查看发布状态。历史标签中的 `.keras` 与当前评估入口不兼容。
