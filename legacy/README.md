# 早期实验归档

这里保留团队早期的人脸表情识别代码和 Notebook。当前的 FER2013 实验从[根目录运行](../README.md)，无需执行下表中的文件。历史输出沿用当时的数据和划分方式，不能直接与当前实验比较。

| 文件 | 实验内容 | 依赖或产物 |
| --- | --- | --- |
| [preprocessing.ipynb](preprocessing.ipynb) | 查看 MMAFEDB 样本与类别分布 | 依赖 TensorFlow、Keras 等历史环境 |
| [build_resnet18.py](build_resnet18.py) | 在 MMAFEDB 与 FER2013 上训练 ResNet18，原名 `build_Model.py` | 保存 `best_resnet_model.pth` |
| [evaluate.ipynb](evaluate.ipynb) | 评估上述 ResNet18 | 需提供相应的 `best_resnet_model.pth` |
| [build_densenet.py](build_densenet.py) | 在两个数据集上训练 DenseNet121 | 保存 `best_densenet_model.pth` |
| [build_model_ds121.ipynb](build_model_ds121.ipynb) | 在 FER2013 上探索七分类与采样策略 | 保存 `best_densenet_targeted_model.pth` |

根目录的依赖清单只覆盖当前流程。早期脚本保存模型参数，当前 [训练入口](../build_densenet.py) 还会保存类别顺序、训练配置和最佳轮次。即使后缀同为 `.pth`，旧文件也不能直接交给当前的 `--evaluate`。

归档时保留了原有代码、分类报告和图表，清理了本机路径、运行警告和进度条。标签中的源码快照保留原始版本。
