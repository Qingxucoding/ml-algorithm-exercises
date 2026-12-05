# 影评情感分类

将影评划分为正负两类，通过线性模型的词项权重解释一条评论的预测。

## 实现

- 清洗文本、构造划分并在 TF-IDF 空间拟合带交叉验证的逻辑回归。
- 导出预测，并用 ELI5 及 HTML 展示看高权重词项和单条评论的分类依据。

## 查看方式

打开 [文本分类与解释 Notebook](sentiment_classification.ipynb)。准备 NumPy、pandas、scikit-learn、ELI5、Beautiful Soup 和 IPython。将获准使用的 `movie_reviews.csv` 和 `test_data.csv` 放入 `data/`，训练文件需要 `text`、`label`，测试文件需要 `text`、`Id`。末尾的案例单元按原数据中的索引和关键词取样，替换数据后可改成其中实际存在的案例。在 Kaggle 环境可挂载私有数据，用本地 Jupyter 时从项目根目录启动。
