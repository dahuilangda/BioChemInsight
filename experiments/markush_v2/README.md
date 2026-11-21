# markush_v2 — 化学结构端到端解析（小分子 / 多肽 / 环肽 / Markush）

## 架构

双管线并行：

**端到端管线（MolNexTR/MolScribe 式，主力）**
Swin-B 编码器 → 6 层 Transformer d256 解码器 → 自回归原子 token 序列（原子字符 + x/y 坐标 bin）→ EdgeMLP 全对键级预测。USPTO 53k 真实专利页域适配后 Tanimoto 0.811 / canon_smiles 52.9%。

**两段式管线（检测 + 读出，辅助验证）**
CenterNet 式检测头（V2 128ch 共享干）→ 逐原子读出（元素 CE + BondTube 键分类）→ contract.emit 装配。检测真实页峰值 0.85-0.99（从全盲）。

## 核心指标

| 指标 | 值 | 数据集 |
|------|-----|--------|
| 语义 DFM set_strict | **93.30%** | 228 held-out scaffolds / 731 symbols |
| 端到端 strict | **48/120** (40%) | IP5-M 真实专利页 |
| 元素直方图迁移 | **-21% L1** | USPTO 54k → IP5-M |
| 检测峰值 | **0.85-0.99** | 真实专利页 |
| 词典核证 | **141/289** | TABLE 1 |
| MolScribe Tanimoto | **0.811** | USPTO 54k valid |

## 目录结构

```
# 核心
molnextr_model.py         MolNexTR 原生 PyTorch 实现（Swin-B + Transformer + EdgeMLP）
molnextr_finetune.py      端到端微调（USPTO 54k 真实页）
heads_v2.py               V2 检测头（CenterNet 共享干）+ Fourier 几何读出
rflow_semantic.py         DFM masked-core 语义头
ar_semantic.py            AR causal 语义头
markush_head.py           MarkushHead（感知 + CTC + rnode）
contract.py               化学装配与 strict_canon 评测
augment_realistic.py      合成→真实域差缩小增强管线

# 训练
train_perception.py       感知训练（M2/M2.6）
train_semantic.py         语义头训练（DFM + AR）
train_domain_joint5.py    第五轮联合域适配（V2 头 + 几何增强）
train_detection_markush3.py  检测第三轮（γ=1 锐化 + 真实页校准）
train_read_candidates.py  MolNexTR 式候选键头训练
molnextr_finetune.py      MolScribe/MolNexTR 端到端微调

# 评测
eval_perception.py        感知评测（rnode/glyph/CTC）
ip5m_gate_joint.py        Tier B 真实页门（strict 破零复测入口）
ip5m_gate.py              Tier B 基线门
synthetic_gate.py         Tier A 合成回归门
align_gold_graph.py       Graph-to-image 对齐（RANSAC + 质量门）

# 数据
markush_render_semantic.py  替代集自标注渲染（v5/v5b/v5c/v5d）
markush_render_indigo.py    Indigo layout 渲染（v6）
markush_render_corpus.py    基础渲染语料
build_heldout_corpus.py     held-out 构建器
molm54k_data.py             USPTO MOL 解析

# 测试
test_rflow_semantic.py    语义头 13 项测试门
test_markush_head.py      感知头测试
test_contract.py          装配/发射测试
test_alternatives_gen.py  替代集生成测试
```

## 关键 checkpoint

| checkpoint | 描述 | 位置 |
|-----------|------|------|
| joint5_final.pth | 第六轮联合域适配（V2 头 + 真实页适配） | m5_domain_joint5/train/ |
| swin_base_transformer_best.pth | MolScribe 端到端微调 best | molnextr_uspto54k_v2/ |
| uspto_hist_final.pth | USPTO 54k 元素直方图训练 | m5_uspto_hist/train/ |
| readnoise_final.pth | 部署噪声鲁棒基座 | m5_read_noise/train/ |
| ar_final.pth | 语义 AR 头 | m5_semantic_train/train/ |

## 评测基线

- **Tier A**（合成回归门）：91.37% strict_canon
- **Tier B**（IP5-M 真实页）：48/120 strict（端到端微调）
- **语义 held-out**：93.30% set_strict（228 scaffolds / 731 symbols）

## 实验记录

完整实验日志、审计报告、排除法证据链见 `EVAL_RECORD.md`。
归档的废弃/中间实验脚本见 `_archive/`。

## 数据源

| 数据集 | 规模 | 来源 | 许可 |
|--------|------|------|------|
| markush_render_v5-v6 | ~50k 合成页 | 自研渲染管线 | 内部 |
| USPTO mol-m-54k | 54,985 真实页 | MarkushGrapher-2 (CC-BY 4.0) | 开放 |
| MolScribe-USPTO | 680k MOL+TIF | USPTO Grant Red Book | 公有领域 |
| IP5-M | 878 真实页 | MarkushGrapher-2 (CC-BY 4.0) | 开放 |
