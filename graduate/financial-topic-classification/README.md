# 金融短文本主题分类

将金融短文本划分为四个主题，对比稀疏词项特征与轻量预训练语言模型。

## 实现

- 以 TF-IDF 加逻辑回归建立基线，查看词项系数及单条预测的贡献。
- 使用两层 BERT-Tiny，冻结嵌入及底层 Transformer，训练顶层和分类头。编码器和分类头用不同学习率，以验证集 Macro-F1 选 checkpoint。
- 用相同测试集比较准确率、Macro-F1 与混淆矩阵，通过代表性分歧样例检查分类错误。

## 查看方式

打开 [金融主题分类 Notebook](financial_topic_classification.ipynb)，检查环境与配置单元。[依赖清单](requirements.txt) 来自历史 Notebook 的环境记录。原实验的 PyTorch 构建为 `2.3.0+cu121`，请按设备选择对应构建。运行需要具备对应 `train.csv`、`validation.csv`、`test.csv` 的访问权限，Notebook 校验数据指纹。可用 `FINANCIAL_BERT_DIR` 指向匹配版本的本地模型目录，也可由代码获取固定快照。原始文本、训练权重和逐条预测保存在内部归档。
