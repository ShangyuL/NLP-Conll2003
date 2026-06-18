# NLP-Conll2003

自然语言处理：**基于 BiLSTM-CNN-CRF 的 CoNLL-2003 命名实体识别**

PyTorch 实现，架构对齐 Ma & Hovy (2016)：

**字符 CNN → GloVe 词向量 → BiLSTM → CRF**

---

## 主要结果

在 CoNLL-2003 测试集上的最佳结果（8 组超参 sweep）：

| 指标 | 数值 |
|------|------|
| **Test F1** | **88.11%** |
| Precision | 88.64% |
| Recall | 87.59% |
| Dev F1（最佳） | 92.08% |

| 实体类型 | F1 |
|----------|-----|
| PER | 92.72% |
| LOC | 90.66% |
| ORG | 84.66% |
| MISC | 79.36% |

**最佳配置**：冻结 GloVe + Adam(lr=0.001) + hidden_dim=300 + dropout=0.5 + early stopping

完整实验设计、对比分析与错误分析见 **[REPORT.md](REPORT.md)**。

训练曲线：

![Training curves](figures/training_curves.png)

---

## 快速开始

### 1. 克隆与环境

```bash
git clone https://github.com/ShangyuL/NLP-Conll2003.git
cd NLP-Conll2003
pip install -r requirements.txt
```

需要 PyTorch 2.x（建议 GPU 环境）。

### 2. 下载数据

```bash
python scripts/download_data.py    # CoNLL-2003
python scripts/download_glove.py   # GloVe 6B 100d（约 350MB）
python scripts/verify_data.py      # 可选：数据检查
```

> 加载时会自动将 IO 标签转为标准 **IOB2**（必要预处理）。

### 3. 训练

默认训练（Adam + GloVe）：

```bash
python train.py
```

**复现最佳结果**（Test F1 ≈ 88.11%）：

```bash
python train.py --freeze-word-embeddings --hidden-dim 300 \
  --epochs 30 --patience 8 --output-dir checkpoints/best
```

论文 preset（Ma & Hovy 2016 风格，SGD + word dropout）：

```bash
python train.py --preset paper --output-dir checkpoints/paper
```

完整 8 组超参对比：

```bash
python scripts/run_sweep.py
```

### 4. 评估

```bash
python evaluate.py --checkpoint checkpoints/best/best_model.pt --split test
```

### 5. 推理演示

```bash
python predict.py --text "Peter Blackburn works for Reuters in Brussels ."
python predict.py --interactive
```

### 6. 分析与可视化

```bash
# 错误分析
python scripts/error_analysis.py --split test --max-examples 20

# 绘制 dev F1 曲线
python scripts/plot_training_curves.py \
  --log-dir logs/sweep_20260612_170740 \
  --output figures/training_curves.png
```

---

## 项目结构

```
NLP-Conll2003/
├── train.py                 # 训练入口
├── evaluate.py              # 评估
├── predict.py               # 单句 / 交互式推理
├── REPORT.md                # 完整实验报告
├── requirements.txt
├── figures/
│   └── training_curves.png  # sweep 训练曲线
├── scripts/
│   ├── download_data.py     # 下载 CoNLL-2003
│   ├── download_glove.py    # 下载 GloVe
│   ├── verify_data.py       # 数据验证
│   ├── run_sweep.py         # 8 组超参 sweep
│   ├── error_analysis.py    # 错误分析
│   └── plot_training_curves.py
├── src/
│   ├── dataset.py           # 数据、词表、GloVe、IO→IOB2
│   ├── model.py             # CharCNN + BiLSTM + CRF
│   ├── inference.py         # 推理工具
│   ├── evaluate.py          # 指标计算
│   └── utils.py
├── data/                    # 数据目录（需下载，不入库）
├── checkpoints/             # 模型权重（训练生成，不入库）
└── logs/                    # 训练日志
```

---

## 模型架构

| 模块 | 配置 | 作用 |
|------|------|------|
| CharCNN | emb=30, filters=50, kernel=3 | 字符级形态特征 |
| Word Embedding | GloVe 6B 100d | 预训练语义（可冻结） |
| BiLSTM | hidden=300（最佳）, 双向 | 上下文编码 |
| CRF | pytorch-crf | 全局最优 BIO 解码 |

损失函数：CRF 负对数似然；评估：`seqeval` 实体级 P/R/F1。

---

## 超参 Sweep 结果

| 排名 | 实验 | Test F1 | Dev F1 |
|------|------|---------|--------|
| 1 | freeze_hidden300 | **88.11%** | 92.08% |
| 2 | freeze_adam_30ep | 87.80% | 91.98% |
| 3 | freeze_adam_wd | 87.60% | 92.34% |
| 4 | freeze_adam_bs16 | 87.39% | 92.08% |
| 5 | paper_sgd_full | 87.30% | 92.14% |
| 6 | freeze_sgd_lr01 | 87.07% | 91.51% |
| 7 | freeze_dropout03 | 86.88% | 92.03% |
| 8 | finetune_adam_slow | 86.29% | 91.51% |

详细 sweep 摘要：`logs/sweep_20260612_170740/summary.txt`

---

## 注意事项

- **数据与 GloVe 不入库**（体积大），请运行下载脚本。
- **模型 checkpoint 不入库**，训练后保存在 `checkpoints/`。
- CoNLL-2003 实体类型：**PER / ORG / LOC / MISC**（BIO 标注）。

---

## 参考文献

1. Ma X., Hovy E. *End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF*. ACL, 2016.
2. Lample G. et al. *Neural Architectures for Named Entity Recognition*. NAACL, 2016.
3. Sang E. F. T. K., De Meulder F. *Introduction to the CoNLL-2003 Shared Task*. CoNLL, 2003.
4. Pennington J. et al. *GloVe: Global Vectors for Word Representation*. EMNLP, 2014.

---

## License

本项目仅供学习与研究使用。CoNLL-2003 数据集与 GloVe 词向量请遵循各自原始许可协议。
