# 知识表达与推理实验：疾病诊断系统

本项目是 AI 导论课「知识表达与推理」章节的实验作业，用 **贝叶斯网络** 与 **ID3 决策树** 两种方法，在 DDXPlus 教学子集上完成症状 → 疾病的五分类诊断，并对比两种模型的推理过程与留出集表现。

> 仅用于教学，不构成医疗建议或临床决策依据。

## 一、环境依赖

- Python 3.9 或更高版本
- 仅使用 Python 标准库（`json` / `collections` / `math` / `argparse` / `html` / `pathlib` / `functools`），无需安装第三方包。

## 二、目录结构

```
my-knowledge-lab/
├── data/
│   └── ddxplus.js            # 课程提供的数据集（JSON 包装）
├── python-lab/
│   ├── data.py               # 数据读取与解码
│   ├── bayes.py              # 贝叶斯网络：CPT 估计 + 变量消元推理
│   ├── tree.py               # ID3 决策树：信息增益、预剪枝、预测与规则提取
│   └── run.py                # 主程序：训练、预测、留出集评估、生成 HTML 报告
├── reports/
│   ├── report.html           # 完整病例 test-156 报告
│   ├── missing.html          # 隐藏 E_123（COPD 史）后的缺失证据报告
│   ├── evaluation.html       # 1000 例留出集评估报告（三种模型对比）
│   ├── case1.html            # 额外推导案例 test-1（流感）
│   └── figures/              # 报告截图
└── README.md
```

## 三、数据集

取自课程提供的 DDXPlus 五分类教学子集：

- 训练集 4000 例，测试集 1000 例，类别均衡抽样；
- 16 个二值症状 / 风险因素，外加年龄段与性别；
- 5 个互斥疾病类别：

| 代码 | 疾病 |
|---|---|
| urti | 上呼吸道感染 |
| bron | 支气管炎 |
| pneu | 肺炎 |
| flu | 流感 |
| sinu | 过敏性鼻窦炎 |

## 四、运行方式

在项目根目录（`my-knowledge-lab`）下执行：

```bash
# 1. 跑完整病例 156，生成正常报告
python python-lab/run.py --case 156 --html reports/report.html

# 2. 隐藏 E_123（COPD 史），观察缺失证据时的推理与回退
python python-lab/run.py --case 156 --hide E_123 --html reports/missing.html

# 3. 在 1000 例测试集上评估三种模型，生成混淆矩阵
python python-lab/run.py --case 156 --evaluate --html reports/evaluation.html

# 4. 额外案例：test-1（流感）
python python-lab/run.py --case 1 --html reports/case1.html
```

> Windows 若 `python` 不可用，可换成 `py -3`。

常用参数：

| 参数 | 含义 |
|---|---|
| `--case N` | 选择测试集本地行号（0–999） |
| `--hide 特征` | 将指定特征设为未观测 |
| `--depth N` | 决策树最大深度（默认 4） |
| `--min-leaf N` | 最小叶样本数（默认 8） |
| `--evaluate` | 运行完整留出集评估 |
| `--html 路径` | 输出可离线打开的 HTML 报告 |

## 五、主要结果（留出集 1000 例）

| 模型 | 准确率 | 规模 |
|---|---|---|
| 贝叶斯网络 | 97.80% | 17 节点 |
| 预剪枝决策树 | 85.80% | 17 节点 / 9 叶 / 深度 4 |
| 未设预剪枝限制的决策树 | 96.50% | 334 节点 / 180 叶 / 深度 18 |

## 六、方法概述

- **贝叶斯网络**：五值疾病节点指向 16 个二值观测，给定疾病后各症状条件独立；用拉普拉斯平滑估计条件概率表（CPT），推理采用变量消元（因子限制 → 相乘 → 边缘化求和 → 归一化）。
- **ID3 决策树**：以信息增益选择分裂特征，加入最大深度与最小叶样本数预剪枝；预测沿树走分支，缺失或未见取值时回退到当前节点多数类，并可从叶节点提取 IF–THEN 规则。

## 七、免责声明

本项目仅用于课程教学与方法演示，数据集为合成病例，输出结果不构成任何医疗诊断建议。
