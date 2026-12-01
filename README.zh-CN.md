# 用成分与晶体图模型做带隙筛选

<p align="center">
  <a href="./README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/dataset-matbench%20mp__gap-1f6feb" alt="dataset">
  <img src="https://img.shields.io/badge/structures-106%2C113-c8553d" alt="structures">
  <img src="https://img.shields.io/badge/MAE-0.355%20eV-4a8c5c" alt="MAE">
  <img src="https://img.shields.io/badge/license-MIT-8a8f96" alt="license">
</p>

对 106,113 个无机晶体做 DFT 带隙回归：用成分与结构描述符建模，按化学式分组划分数据集，
显式量化随机划分会引入多少泄漏，并从零训练一个 CGCNN 作为对照。

---

## 目录

- [为什么做这个](#为什么做这个)
- [做了什么](#做了什么)
- [安装](#安装)
- [快速开始](#快速开始)
- [结果](#结果)
- [仓库结构](#仓库结构)
- [局限](#局限)
- [参与贡献](#参与贡献)
- [许可证](#许可证)

---

## 为什么做这个

matbench 上的带隙回归是个已经"做完了"的基准——已发表模型的 MAE 大致在 0.25–0.30 eV，
每篇论文都会报一个数字。但有三件事常常被漏掉，而这个仓库把三件都量了一遍：

1. **划分协议会改变头条数字。** matbench 里含有大量同分异构体（多晶型）和同一化学式的
   重复计算结果。随机划分会把它们撒到训练集和测试集两边，于是模型是在它已经见过的成分上
   被打分的。按约化化学式分组能去掉这一点，实测代价约为报告 MAE 的 11 %。
2. **结构描述符的收益常常低于它的成本。** 为 106 k 个晶体计算近邻统计要 90 秒和 27 个额外列。
   消融实验说明它只买到 **0.015 eV**——相对提升 4 %，远低于这项工作看起来应得的回报。
3. **GNN 不一定更好。** 用 8,000 个晶体从零训练的 CGCNN 与同数据上的梯度提升树直接对比，
   这样"图网络更强"这个说法是被检验过的，而不是被假设的。

## 做了什么

- **数据**：真实的 `matbench_mp_gap` 任务，106,113 个结构，直接从 matbench 的 JSON 解析，
  不依赖 `pymatgen`。
- **特征**：121 个描述符——其中 94 个纯成分列（85 个 Magpie 统计量：17 个元素性质 ×
  均值/标准差/最小/最大/极差，加 9 个成分层面项如混合熵、原子分数统计、电负性离散度），
  27 个结构列来自 3×3×3 超胞近邻分析（晶格参数、配位数、最近邻距离、键长、堆积分数）。
- **模型**：均值基线、岭回归、随机森林、LightGBM、XGBoost，以及一个从零写的 CGCNN。
- **协议**：按约化化学式做 `GroupShuffleSplit`；另做一次配对的随机划分，**只**用来量化泄漏。
- **产出**：一份宽禁带（≥ 3 eV）候选排名，带实用性过滤（排除放射性、有毒、贵金属元素）
  和集成不确定度闸门。

## 安装

```bash
git clone https://github.com/ilo-love7/semiconductor-bandgap-ml.git
cd semiconductor-bandgap-ml
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

数据集不提交进仓库。先下载，再构建特征表：

```bash
python src/download_data.py --all          # matbench JSON + 元素性质
python src/build_features.py               # -> data/processed/*_features.csv.gz
```

`build_features.py` 处理完整的 106,113 个结构约需 90 秒。

## 快速开始

```bash
python src/run_all.py
```

在 8 核 CPU 上完整跑一遍约 20 分钟，大头是 CGCNN。加 `--skip-gnn` 约 4 分钟，
或用 `--quick` 做冒烟测试：

```bash
python src/run_all.py --skip-gnn
python src/run_all.py --quick --skip-gnn
```

内存紧张的机器上，把 GNN 放到独立进程训练并复用缓存——基准测试和图网络不必共用一个进程：

```bash
python src/run_all.py --gnn-only      # 训练 CGCNN，写 reports/gnn_results.json
python src/run_all.py --skip-gnn      # 基准 + 报告，自动读取缓存
python src/run_all.py --figures-only  # 从已存 CSV 重建图和 REPORT.md
```

预期输出（节选）：

```
[data] 106113 structures x 125 columns
[split] train 85035 / test 21078, formulas shared: 0

[2/7] benchmark
  mean             MAE 1.327  RMSE 1.586  R2 -0.0004  metal-acc 0.529
  ridge            MAE 0.766  RMSE 1.071  R2  0.5440  metal-acc 0.697
  random_forest    MAE 0.401  RMSE 0.686  R2  0.8129  metal-acc 0.824
  lightgbm         MAE 0.355  RMSE 0.620  R2  0.8474  metal-acc 0.827
  xgboost          MAE 0.354  RMSE 0.623  R2  0.8458  metal-acc 0.836
```

## 结果

### 纯成分 vs 成分 + 结构

| 模型 | MAE (eV) | R² | 金属判别准确率 |
|---|---|---|---|
| 均值基线 | 1.327 | −0.000 | 0.529 |
| 岭回归 | 0.766 | 0.544 | 0.697 |
| 随机森林 | 0.401 | 0.813 | 0.824 |
| LightGBM | **0.355** | **0.847** | 0.827 |
| XGBoost | **0.354** | 0.846 | 0.836 |

同样这些模型，只喂 94 个纯成分列：

| 模型 | MAE (eV) | R² | 金属判别准确率 |
|---|---|---|---|
| 岭回归 | 0.788 | 0.528 | 0.692 |
| 随机森林 | 0.411 | 0.805 | 0.828 |
| LightGBM | 0.370 | 0.836 | 0.823 |
| XGBoost | 0.379 | 0.832 | 0.828 |

**结构描述符值 0.015 eV**（LightGBM 从 0.370 → 0.355；XGBoost 上是 0.025 eV）。
这是 27 个额外列和 90 秒近邻分析换来的 4 % 相对提升。它是真实的、在两个提升器上都一致的，
但比"加上结构就能涨点"的叙事小得多——无机晶体的带隙主要由**有哪些元素**决定，
**它们怎么排列**只是次要因素。

### 划分协议值约 11 %

| 划分方式 | MAE (eV) | 训练/测试共享的化学式数 |
|---|---|---|
| 按化学式分组 | 0.368 | 0 |
| 随机 | 0.328 | 4,971 |

同一个模型、同一套特征、同一份数据——只有划分不同。随机划分看起来好 11 %，
因为它是在自己已经记住的成分的多晶型上被打分的。机制在数量上很清楚：106,113 个结构
只对应 **78,164 个不同化学式**，所以随机划分必然把同一化学式的结构放到两边。
**任何没有交代划分协议的 matbench 带隙数字都不可横向比较。**

### 学习曲线

| 训练晶体数 | MAE (eV) |
|---|---|
| 2,000 | 0.624 |
| 5,000 | 0.534 |
| 10,000 | 0.493 |
| 25,000 | 0.431 |
| 50,000 | 0.395 |

曲线在 50 k 处仍在下降，这才是已发表模型能到 0.25 eV 的诚实原因：它们在全部 106 k 上训练，
而且常常还加了无监督预训练。把 2 k 晶体上的结果外推成"带隙预测已被解决"，这条曲线不支持。

### 误差分布在哪

误差集中在金属/非金属边界和窄禁带区间，而不是在全区均匀分布。0.355 eV MAE 的模型适合做
**筛选**——把可能的宽禁带候选和可能的金属分开——但对任何单个候选，它不能替代一次 DFT 计算。

### 晶体图网络 vs 描述符模型

同样的数据预算、同样的划分、同样的测试集——7,334 个训练晶体、2,000 个留出晶体：

| 模型 | MAE (eV) | R² | 训练耗时 |
|---|---|---|---|
| LightGBM + 121 个描述符 | **0.527** | **0.714** | 约 30 s |
| CGCNN，10 个 epoch，从零训练 | 0.579 | 0.649 | 1,034 s |

**图网络在这里输了**，差 0.052 eV，训练成本却高约 35 倍。
这不说明 GNN 不行，而说明**数据规模**的问题：CGCNN 要从零学出自己的表示，手里只有 7 k 个晶体；
描述符模型直接拿到 121 个在整张元素周期表上调过的、有物理含义的特征。
那些在已发表结果里赢过描述符的 CGCNN，用的是全部 106 k 加更长的训练。

关于这个对比，两点必须说清楚：

- **CGCNN 还没收敛。** 验证 MAE 在最后一个 epoch 仍在下降（第 10 轮 0.563，第 1 轮 0.835）。
  多训几轮差距会缩小；这里报的是"固定 CPU 预算能买到什么"，不是这个架构的天花板。
- **这不是等算力的对比。** 1,034 秒 CGCNN 对 30 秒 LightGBM，是使用者真实面对的取舍，
  不是两个架构之间的公平比武。

### 宽禁带筛选——以及为什么这份排名是警示而不是发现

筛选条件：预测带隙 ≥ 3.0 eV、集成离散度 ≤ 0.35 eV、化学式不在训练集、且不含放射性/剧毒/贵金属。

| 阶段 | 结构数 |
|---|---|
| 预测 ≥ 3 eV 且离散度 ≤ 0.35 eV | 2,395 |
| 通过实用性过滤 | 2,124 |
| 写入 `candidates.csv` 的排名名单 | 40 |

候选池以氧化物（1,304）和氟化物（231）为主，这在化学上是合理的。但**前 40 名是
35 个氟化物 + 5 个氢化物，预测带隙全部落在 6.2–7.5 eV**——而这才是有意思的地方。

一个全局 MAE 0.355 eV 的模型，没有资格为一个它从没见过的化合物断言 7.5 eV。
真实发生的是：名单按预测带隙排序、只加了很弱的不确定度惩罚，而模型在**富氟成分**上
外推得最自信——那恰恰是训练数据最稀疏的区域。LiBF₄ 类氟化物确实是宽禁带，
所以**排序**不是胡说，但**绝对值**被系统性地抬高了。

由此得到两个结论，这就是这个阶段的诚实产出：

1. **只按预测值排序，找到的是外推，不是候选。** 收紧离散度门槛确实会改变构成，
   但必须收得很紧才有效——在同一候选池上实测：

   | 离散度门槛 | 前 40 名构成 |
   |---|---|
   | ≤ 0.35 eV | 35 氟化物、5 氢化物 |
   | ≤ 0.15 eV | 33 氟化物、7 氢化物 |
   | ≤ 0.08 eV | 22 氟化物、12 氧化物、6 氢化物 |

   宽到能留下 2,000 个候选的门槛几乎约束不住排序；只有收得很紧才会浮出氧化物。
   这是这个阶段**暴露**出来而不是**解决**掉的取舍。
2. **这是产出假设的筛选工具，不是材料发现的结论。**
   `matbench_mp_gap` 只有 PBE 带隙——没有直接/间接带隙标记，也没有热力学稳定性。
   真正的器件级筛选需要 Materials Project 的 `is_direct`、`e_above_hull`
   再加实验带隙，而这份数据集一个都不提供。

### 图

| | |
|---|---|
| ![带隙分布](./reports/figures/01_gap_distribution.png) | ![奇偶图与残差](./reports/figures/02_parity_and_residuals.png) |
| 目标分布：45.8 % 金属、21.5 % 宽禁带 | 最优模型的奇偶图与残差结构 |
| ![模型对比](./reports/figures/03_model_comparison.png) | ![特征重要性](./reports/figures/04_feature_importance.png) |
| 各模型、各特征集的 MAE | 排名靠前的描述符 |
| ![学习曲线](./reports/figures/05_learning_curve.png) | ![划分泄漏](./reports/figures/06_split_leakage.png) |
| MAE 随训练集规模的变化 | **分组 vs 随机划分**，同一个模型 |
| ![CGCNN vs LightGBM](./reports/figures/07_gnn_vs_gbm.png) | ![筛选](./reports/figures/08_screening.png) |
| CGCNN 训练曲线与描述符模型的对比 | 候选池的预测带隙 vs 集成离散度 |
| ![按族分布](./reports/figures/09_family_gap.png) | |
| 各族化学体系的预测带隙分布 | |

完整 9 张图见 [`reports/figures/`](./reports/figures)。

## 仓库结构

```
src/
  download_data.py    matbench JSON + Periodic-Table-JSON，带校验
  data.py             matbench 解析器（不依赖 pymatgen）、结构与成分工具
  features.py         Magpie 成分统计 + 超胞近邻描述符
  build_features.py   CLI：原始 JSON -> 特征表
  models.py           划分协议、基准测试框架、泄漏检查、学习曲线
  gnn.py              CGCNN：构图、门控消息传递、训练器
  screening.py        集成预测、实用性过滤、候选排序
  plots.py            9 张图
  run_all.py          7 阶段流水线 + 自动生成报告
data/                 raw/ 与 processed/（不提交）
reports/              REPORT.md、CSV、figures/
```

## 局限

- **这是筛选工具，不是预测器。** 0.355 eV 的 MAE 比很多有意思的候选之间的带隙差还大。
  用它排序，然后靠 DFT 或实验验证。
- **`matbench_mp_gap` 是 PBE 值，不是实验值。** PBE 系统性低估带隙，模型原样继承了这个偏差。
  这里的任何结论都不能不加修正地迁移到光学带隙。
- **CGCNN 是刻意做小的。** 8,000 个训练晶体、10 个 epoch、8 Å 截断、每原子 ≤ 12 个近邻——
  尺寸是按纯 CPU 机器定的。已发表的 CGCNN 结果用的算力远大于此；这里是受控对比，不是复现。
- **候选过滤是启发式的。** 放射性/有毒/贵金属名单是判断而非定律，"practical" 在这里的意思是
  "不显然不可行"，不是"可合成"。
- **结构描述符需要结构。** 0.355 eV 的模型要求弛豫后的坐标，所以它筛不了还没有结构的假想成分——
  那种情况请用纯成分模型（0.370 eV）。

## 参与贡献

欢迎 issue 和 PR。如果改动了划分协议或特征集，请重跑 `python src/run_all.py` 并在 PR 里附上新的
`reports/benchmark.csv`——本 README 里的数字是生成的，不是手打的。

## 许可证

MIT，见 [`LICENSE`](./LICENSE)。
