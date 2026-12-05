# 表格生存预测基线

使用 Titanic 乘客表格建立二分类基线，比较决策树和随机森林在同一分层交叉验证设置下的准确率。

## 实现

- 从乘客姓名和同行信息构造称谓、家庭规模等特征。
- 用 scikit-learn 流水线处理缺失值与类别编码，使预处理在各训练折内拟合。
- 比较候选模型后用全量训练数据拟合选中配置，导出带乘客 ID 的预测。

## 查看方式

打开 [生存预测 Notebook](survival_baseline.ipynb)。环境使用 Python 3.10+、NumPy、pandas 和 scikit-learn。自行从 Kaggle Titanic 数据页获取 `train.csv` 和 `test.csv` 并放入项目的 `data/`，从上到下执行 Notebook。交叉验证结果会在单元输出中显示，逐行预测写入 `submission.csv`。
