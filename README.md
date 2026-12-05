# 机器学习与人工智能算法练习

使用 Python、NumPy、scikit-learn 和 PyTorch 完成的本科算法练习。源码按方向收录在 `undergraduate/`，后续研究生项目会以单独的目录和说明加入索引。

## 本科项目索引

| 方向 | 源码 | 实验内容与输入 |
| --- | --- | --- |
| 分类 | [线性分类与损失函数](undergraduate/classification/linear-loss/Linear_Classifier.py) | 使用 Hinge 损失和交叉熵做 MNIST 0/1 二分类，读取对应的 MNIST CSV |
| 分类 | [Softmax 分类练习](undergraduate/classification/softmax/softmax.py) | 在 CIFAR-10 上比较交叉熵分类的网络配置和优化器。单隐藏层配置的两个线性层之间没有激活函数 |
| 分类 | [SVM 核函数对比](undergraduate/classification/svm/SVM.py) | 调用 scikit-learn 的线性核和 RBF 核 SVM，使用 MNIST 0/1 CSV，记录分类准确率和训练耗时 |
| 聚类 | [K-means](undergraduate/clustering/kmeans/kmeans.py) | 实现随机初始化与 K-means++，对 MNIST 样本聚类，用最优匹配对齐簇与类别标签，记录耗时和迭代次数 |
| 聚类 | [GMM 与 EM](undergraduate/clustering/gmm-em/GMM.py) | 对 MNIST 做 PCA 降维，以 EM 更新混合权重、均值和协方差，对比均值与协方差初始化方式 |
| 神经网络 | [MLP](undergraduate/neural-networks/mlp/MLP.py) | 对比不同层数、宽度和优化器的 CIFAR-10 分类实验 |
| 神经网络 | [CNN](undergraduate/neural-networks/cnn/CNN.py) · [带池化的 CNN](undergraduate/neural-networks/cnn/CNN_pool.py) | 用 CIFAR-10 比较固定卷积结构与可配置卷积层数、通道数和池化的实现 |
| 神经网络 | [自编码器](undergraduate/neural-networks/autoencoder/AE.py) | 用全连接编码器和解码器重建 MNIST 图像，以均方误差衡量重建损失 |
| 强化学习 | [CartPole DQN](undergraduate/reinforcement-learning/cartpole-dqn/main.py) | 实现经验回放、目标网络、ε-greedy 探索与回合奖励记录 |
| 搜索 | [中国象棋博弈搜索](undergraduate/search-and-optimization/xiangqi-minimax/MyAI.py) | 基于课程提供的局面评分框架，实现 Minimax、Alpha-Beta 剪枝和走棋回溯 |
| 组合优化 | [遗传算法路径搜索](undergraduate/search-and-optimization/genetic-tsp/main.py) | 使用轮盘赌选择、排列交叉、逆序变异和精英保留，输出历史路径动图 |

## 实验展示

### CartPole 奖励曲线

![CartPole DQN 历史训练中的每回合累计奖励](undergraduate/reinforcement-learning/cartpole-dqn/media/training-rewards.png)

曲线记录一次历史训练中的每回合累计奖励。

### 遗传算法路径变化

![遗传算法在 38 个节点上的历史路径迭代](undergraduate/search-and-optimization/genetic-tsp/media/djibouti-20-1-9999.gif)

<details>
<summary>查看其他参数和地图的路径动图</summary>

| 历史配置 | 动图 |
| --- | --- |
| Djibouti，种群 10，变异概率 1，9,999 次 | ![种群 10 的 Djibouti 路径](undergraduate/search-and-optimization/genetic-tsp/media/djibouti-10-1-9999.gif) |
| Djibouti，种群 20，变异概率 0.5，9,999 次 | ![变异概率 0.5 的 Djibouti 路径](undergraduate/search-and-optimization/genetic-tsp/media/djibouti-20-0.5-9999.gif) |
| Djibouti，种群 20，变异概率 1，4,999 次 | ![4,999 次迭代的 Djibouti 路径](undergraduate/search-and-optimization/genetic-tsp/media/djibouti-20-1-4999.gif) |
| 日本地图 | ![日本地图上的历史路径](undergraduate/search-and-optimization/genetic-tsp/media/japan.gif) |

</details>

表中迭代编号沿用历史动图的文件名。归档脚本的目标函数累加路径中相邻节点之间的距离，末点回到起点的距离未计入目标函数。

## 使用源码

在相应练习目录查看入口脚本。图像分类、聚类和自编码器实验按脚本中的文件名读取数据。MNIST 的 CSV 格式为首列标签，其余列为像素。CIFAR-10 实验从该练习的 `data/` 目录读取 Python 批文件 `data_batch_1` 至 `data_batch_5` 和 `test_batch`。

- 按脚本导入安装依赖。图像与聚类实验使用 PyTorch、NumPy、pandas、SciPy、scikit-learn 或 Matplotlib，遗传算法动图导出使用 Matplotlib 和 Pillow。
- CartPole 脚本使用返回 `(observation, info)` 的 `reset()` 和返回五项的 `step()` 接口。归档默认环境名为 `CartPole-v0`，请按所用 Gym 版本选择兼容环境。
- 象棋目录保存搜索与评分模块。该模块依赖原课程的棋盘框架，可独立阅读搜索逻辑。完整对弈界面需要课程配套材料。
- 遗传算法脚本读取同目录的 `city.txt`，每行依次为从 1 开始的节点编号、横坐标、纵坐标，以空白分隔。

公开版包含源码和历史展示用图。训练数据、检查点、课程配套文件及 IDE 配置保存在本地。
