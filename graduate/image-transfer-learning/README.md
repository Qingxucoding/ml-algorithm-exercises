# 图像迁移学习与神经网络基础

比较冻结视觉特征和端到端微调在多标签图像任务中的用法，并用一个小型网络检查前向计算和梯度。

| 入口 | 内容 | 输入 |
| --- | --- | --- |
| [VGG16 图像迁移学习](vgg16_transfer_learning.ipynb) | 预训练特征提取、相似图像检索、冻结特征的多标签分类头、端到端微调 | MS COCO 格式的训练和验证图片、标注及 ImageNet 类别表 |
| [神经网络基础](neural_network_fundamentals.ipynb) | NumPy 实现线性层、激活和损失，数值检查梯度，再用 PyTorch 训练平面分类网络 | Notebook 生成的样例 |

## 查看方式

推荐先查看纯样例的基础 Notebook，需要 NumPy、scikit-learn、Matplotlib、PyTorch。VGG16 部分还需要 torchvision、Pillow、pandas 和 VGG16 预训练权重。将有使用权限的输入整理为 `data/data_sampled/{train2014,val2014,annotations}`，标注文件按入口中的 `train2014.json`、`val2014.json` 命名，并匹配演示单元所引用的样例图像。图像输入需自行准备。VGG16 微调建议使用 CUDA。
