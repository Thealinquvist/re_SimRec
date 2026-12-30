# SimRec: Graph-less Collaborative Filtering — Reproduction on ReChorus

复现课程作业：在推荐算法框架 **ReChorus** 上复现论文 *Graph-less Collaborative Filtering*（SimRec），并与同类基线对比、完成消融实验。

## 0. 同组并行仓库

本课程作业由两人各自维护代码仓库，互为对照、互不修改：

- **本仓库（re_SimRec）**：我方完成——SimRec 模型复现、三组消融（去预测蒸馏 / 去嵌入蒸馏 / 去自对比）、ML-1M 预处理脚本、DirectAU 基线与报告初稿。
- **同组仓库** [TonyHo0303/ml_SimRec](https://github.com/TonyHo0303/ml_SimRec)：混合教师蒸馏（Mix）、六种改进方案、三种子复核与双评测协议。

> 口径提示：本仓库采用 99 负例的 HR@K / NDCG@K；同组仓库另用采样 100 候选 + 全库 Recall@20 / NDCG@20 两套协议。两者数值不可直接横向比较，对照时需先确认评测口径。

## 1. 论文信息

- **标题**：Graph-less Collaborative Filtering
- **模型名**：SimRec
- **作者**：Lianghao Xia, Chao Huang, Jiao Shi, Yong Xu
- **出处**：ACM WWW 2023 (The Web Conference 2023), pp. 17–27
- **DOI**：10.1145/3543507.3583196
- **arXiv**：https://arxiv.org/abs/2303.08537
- **官方代码**：https://github.com/HKUDS/SimRec

## 2. 方法概述

SimRec 用一个**轻量、无图传播的 MLP 学生网络**去逼近一个 **LightGCN 教师网络**，推理时去掉图结构，降低参数与时延。

- **教师模型**：LightGCN，在归一化用户-商品二部图上做多阶传播，先单独用 BPR 预训练，再冻结。
- **学生模型**：ID 嵌入 + LeakyReLU 残差 MLP，不做任何图传播。
- **双层蒸馏**：
  - 预测层蒸馏：对齐教师/学生在三元组 (用户, 正例, 负例) 上的偏好分差（KL 软化）；
  - 嵌入层蒸馏：用 InfoNCE 将教师高阶（第 2 层以上）嵌入对齐到学生嵌入。
- **自对比正则**：约束学生用户/商品嵌入的均匀性。
- **主损失**：pointwise 正样本偏好 `−σ̂(u,i)` 均值。

## 3. 复现环境

- Python 3.12 / PyTorch 2.6（CPU）；依赖见 `requirements.txt`。
- 框架：[ReChorus](https://github.com/THUwangcy/ReChorus)（将本仓库 `src/models/general/SimRec.py` 放入 ReChorus 对应目录即可运行）。
- 实验设定：留一法划分（最近一条测试、次近验证、其余训练），每条 dev/test 采样 99 个未交互负例；Top-K 指标 K=5,10,20,50；Adam，batch=1024，早停 8 轮。

## 4. 数据集

| 数据集 | 来源 | 规模 |
|---|---|---|
| Grocery_and_Gourmet_Food | ReChorus 内置 Amazon 数据 | 见框架原始划分 |
| ML_1MTOPK | MovieLens-1M，评分 ≥4 为正反馈，迭代 5-core，留一法，99 负例 | 6034 用户 / 3125 商品 / 57.4 万交互 |

- ML-1M 预处理脚本：`data/MovieLens_1M/prep_ml1m_topk.py`；生成的 `train/dev/test.csv` 已随仓库提供。
- Grocery 数据由 ReChorus 原始仓库提供，需按框架说明下载后放入 `data/Grocery_and_Gourmet_Food/`。

## 5. 运行方式

在 ReChorus 根目录下：

```bash
# 复现 SimRec（Grocery）
python src/main.py --model_name SimRec --emb_size 32 --gnn_layer 2 --teacher_epoch 20 \
  --epoch 15 --batch_size 1024 --lr 1e-3 --l2 1e-6 \
  --cdreg 1e-2 --softreg 1.0 --screg 1.0 \
  --tempsoft 0.03 --tempcd 0.1 --tempsc 1.0 --reg 1e-7 \
  --path ../data/ --dataset Grocery_and_Gourmet_Food

# 基线
python src/main.py --model_name BPRMF    --emb_size 64 --dataset Grocery_and_Gourmet_Food
python src/main.py --model_name LightGCN --emb_size 64 --gnn_layer 2 --dataset Grocery_and_Gourmet_Food
python src/main.py --model_name DirectAU --emb_size 64 --gamma 0.3 --dataset Grocery_and_Gourmet_Food
```

批量实验脚本：`scripts/run_experiments.sh`（两数据集基线 + SimRec）、`scripts/run_ablation.sh`（消融变体）。

## 6. 主要结果

### 6.1 Grocery（测试集）

| 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|---|---|
| BPRMF | 0.2928 | 0.2012 | 0.4167 | 0.2413 | 0.5272 | 0.2691 |
| LightGCN | 0.3427 | 0.2329 | 0.4719 | 0.2749 | 0.5915 | 0.3051 |
| DirectAU | 0.3533 | 0.2461 | 0.4656 | 0.2824 | 0.5892 | 0.3136 |
| **SimRec（复现）** | 0.2868 | 0.1890 | 0.4032 | 0.2268 | 0.5186 | 0.2558 |

### 6.2 ML_1MTOPK（测试集）

| 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|---|---|
| BPRMF | 0.4163 | 0.2781 | 0.6016 | 0.3379 | 0.7904 | 0.3858 |
| LightGCN | 0.3442 | 0.2269 | 0.5116 | 0.2809 | 0.6908 | 0.3263 |
| DirectAU | 0.3386 | 0.2212 | 0.5094 | 0.2763 | 0.7037 | 0.3255 |
| **SimRec（复现）** | 0.3470 | 0.2271 | 0.5133 | 0.2806 | 0.6903 | 0.3255 |

### 6.3 消融实验（Grocery）

| 变体 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|---|---|
| 完整 SimRec | 0.2862 | 0.1886 | 0.4032 | 0.2265 | 0.5179 | 0.2554 |
| 去预测层蒸馏 | 0.2121 | 0.1296 | 0.3212 | 0.1652 | 0.4293 | 0.1924 |
| 去嵌入层蒸馏 | 0.2145 | 0.1403 | 0.3133 | 0.1722 | 0.4297 | 0.2015 |
| 去自对比正则 | 0.2213 | 0.1348 | 0.3509 | 0.1769 | 0.4797 | 0.2094 |

消融表明三个模块均有正向贡献：预测层蒸馏对短期排序（HR@5）影响最大，自对比正则对长序列覆盖（HR@20/50）更明显。

## 7. 目录结构

```
re_SimRec/
├── README.md
├── requirements.txt
├── src/models/general/SimRec.py      # ReChorus 复现模型
├── scripts/
│   ├── run_experiments.sh            # 基线 + SimRec 批量实验
│   └── run_ablation.sh               # 消融实验
├── data/MovieLens_1M/
│   ├── prep_ml1m_topk.py             # ML-1M 预处理
│   ├── train.csv / dev.csv / test.csv
└── results/实验结果汇总.md
```

## 8. 复现说明与局限

- 本复现运行在 CPU 环境，训练轮次与嵌入维度（学生 32，基线 64）受限，蒸馏/对比权重未做充分网格搜索；学生指标低于部分强 GNN 基线属预期。
- SimRec 的定位是以轻量无图学生逼近 GNN 教师，核心优势在推理阶段去除图传播、参数与时延更低，而非在所有数据集上绝对超越 GNN。
- 指标口径：ReChorus 的 HR@K 对应命中命中率，NDCG@K 为归一化折损累积增益；与论文 Recall/NDCG 在负例采样设定上存在差异，报告中已注明。
