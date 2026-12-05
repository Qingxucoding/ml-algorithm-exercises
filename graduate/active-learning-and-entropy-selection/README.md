# 主动学习与熵筛选

用两个实验考察样本选择策略。图像任务比较标注预算下的主动采样，文本任务比较固定训练预算下的微调样本筛选。

| 入口 | 方法 |
| --- | --- |
| [图像主动学习](active_learning.ipynb) | 逻辑回归、最大熵采样和随机采样；用 FAISS 近邻检索实现 SEALS 式候选池扩展，按标注成本记录平均精度。 |
| [微调数据熵筛选](entropy_selection.ipynb) | 用预训练模型的交叉熵给候选样本打分，对比筛选和随机子集训练的 LoRA 适配器，记录 ROUGE-L。 |

## 查看方式

图像 Notebook 的小样例由代码生成。完整图像实验需准备 Open Images 标注元数据与配套 Parquet 表征，将 `OPENIMAGES_DATA_ROOT` 指向数据根目录，或使用项目下的 `data/`。在其下放置 `saved_metadata/` 和 `saved_embeddings/{train,test}/`。依赖包括 NumPy、scikit-learn、FAISS 与 PyArrow。

文本 Notebook 的模型、数据来源、数据划分和训练参数集中在配置单元。需有权访问对应资源，并准备 PyTorch、Transformers、PEFT、TRL 和支持低比特训练的 CUDA 环境。缓存、原始样本和适配器权重保存在各自的实验目录。
