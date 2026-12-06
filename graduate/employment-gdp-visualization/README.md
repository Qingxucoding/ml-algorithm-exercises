# 就业结构与全球 GDP 可视化

从国家或地区年度数据生成分组就业柱状图和 GDP 分级设色地图。使用 pandas、Matplotlib、GeoPandas 和 Natural Earth 底图，分开记录数据审计、地理连接与图形输出。

## 个人贡献

负责从数据审计、底图连接到图形输出和结果核验的全流程。用 pandas 检查国家和年份覆盖、缺失值与产业占比，通过别名和 ISO3 将 172 条 GDP 记录匹配到底图，再用 Matplotlib 和 GeoPandas 生成两张图，核对产出和缺失区域的呈现。

## 展示

![2020 年五国三个产业的就业占比](media/employment-by-sector-2020.png)

![1991 年全球 GDP 的对数分级设色地图](media/world-gdp-1991.png)

## 方法与历史核对

- 2020 年选取五国，以并排柱的高度比较三个产业的就业占比。Okabe–Ito 分类色区分产业。
- 以显式别名和 ISO3 键连接 1991 年 GDP 与 Natural Earth 边界。历史归档中 172 条 GDP 记录均完成匹配，连接得到 178 个有数据的边界要素，80 个无数据要素单独用浅灰标记。
- GDP 总量以 cividis 顺序色和对数归一化表示。地图使用当代边界呈现历史观测。源表的现价或不变价口径待核实。

## 查看与生成

[数据审计](audit_data.py) · [就业图](plot_employment.py) · [边界连接](prepare_gdp_map.py) · [GDP 地图](plot_gdp_map.py) · [绘图配置](analysis_config.json)

使用 Python 3.12 和[依赖清单](requirements-lock.txt)。准备有使用权限的 `Employment_Unemployment_GDP_data.csv` 放在项目根目录，SHA-256 为 `c18ab5b555c2345ce2bd1797a3dcee28c2cbc38d3b3983e92bbdaed3cb8f8232`。该文件的原 Kaggle 入口在此次整理中返回 404，已有副本可用哈希核对。将 Natural Earth 5.1.1 边界 ZIP 放在 `data/ne_10m_admin_0_countries.zip`，来源和指纹见[底图说明](data/boundary_source.json)。

```bash
python -m pip install -r requirements-lock.txt
python audit_data.py
python plot_employment.py
python prepare_gdp_map.py
python plot_gdp_map.py
python -m unittest discover -v
```

自动测试需要相同的输入及前四个脚本生成的 `outputs/` 文件。包内两张预览是原有制图结果，引用了原图保留的来源标注。
