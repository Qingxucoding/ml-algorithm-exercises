# 树模型与集成学习对比

在 Titanic 二分类基线上扩展特征、分组填补与模型比较，观察决策树和随机森林在多次分层划分中的差异。

## 实现

- 提取称谓、票号和同伴等信息，使用 `GroupMedianImputer` 学习分组中位数并处理未见组合。
- 在统一流水线下用重复分层交叉验证对比候选决策树和随机森林。
- 保留验证摘要与最终预测两个输出，便于对照特征和模型配置。

## 查看方式

打开 [树模型比较 Notebook](tree_ensemble_comparison.ipynb)，准备 Python 3.10+、NumPy、pandas 和 scikit-learn。从 Kaggle Titanic 数据页获取 `train.csv`、`test.csv` 后放入 `data/`。执行环境会生成 `model_comparison.csv` 与 `submission.csv`。
