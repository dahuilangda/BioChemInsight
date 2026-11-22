# Chemical Structure Recognition（小分子 / 多肽 / 环肽 / Markush）

端到端化学结构识别系统：专利页图像 → 分子图 → canonical SMILES。
覆盖小分子、多肽（含环肽）与 Markush 结构（R-group 编号、位置变异组）。

## 架构

双管线并行：

**端到端管线（主力）** — MolScribe/MolNexTR 式：Swin-B 编码器 → 6 层
Transformer 解码器（d256）→ 自回归原子 token 序列（元素字符 + x/y 坐标
bin）→ 全对键级 MLP 预测 → 分子图装配。在 USPTO 53k 真实专利页上微调。

**两段式管线（对照基线）** — CenterNet 式检测头（共享卷积干）→ 逐原子
读出（元素分类 + 键级分类 + 字形 CTC）→ 图装配。用于与端到端管线对照，
隔离各阶段误差。

## 评测结果

| 指标 | 数值 | 数据集 |
|------|------|--------|
| 端到端 strict（canon SMILES 全等） | **40.8%**（358/878） | IP5-M 真实专利页 |
| 端到端 strict（跨域） | **32.0%** / **44.6%** | Mol2Smiles / USPTO-Markush |
| Tanimoto 中位（三域） | 1.0 / 0.92 / 1.0 | 同上 |
| 语义头 set_strict | **93.30%** | 228 held-out scaffolds / 731 symbols |
| 元素直方图迁移 | **-21% L1** | USPTO 54k → IP5-M |
| 检测峰值置信 | 0.85-0.99 | 真实专利页 |
| 合成回归评测 | **88.24%**（225/255） | 自渲染 held-out |
| 输出化学合法性 | **119/120** sanitize 通过 | IP5-M |
| 词典覆盖 | **141/289** | IP5-M TABLE 1 |

strict 定义见 `contract.py`：骨架图同构（kekulé 相位、编号、同位素差异
不影响判定）+ 字形对齐 + 饱和度门。评测脚本输出逐页明细 JSON。

## 目录结构

```
# 模型
molnextr_model.py         MolNexTR 原生 PyTorch 实现（Swin-B + Transformer + 键级 MLP）
molnextr_finetune.py      端到端微调训练循环
detection_heads.py        检测/读出头（CenterNet 干 + Fourier 几何读出）
markush_head.py           MarkushHead（rnode / glyph_box / CTC 扩展头）
rflow_semantic.py         语义头：masked-core 离散流匹配
ar_semantic.py            语义头：autoregressive 对照实现
ar_pointer.py             语义头：pointer/copy 对照实现
contract.py               分子装配与 strict_canon 比较器

# 数据
export_cxsmiles.py        54k CXSMILES → 渲染输入格式（裸 * + $ 槽）
augment_realistic.py      扫描退化增广（模糊 / JPEG / 墨色 / 干扰注入）
markush_render_semantic.py  替代集自标注渲染语料
markush_render_indigo.py    Indigo 排版渲染（v6）
markush_render_corpus.py    基础渲染语料
markush_render_multi.py     多变体渲染（3 seeds × 键风格）
build_heldout_corpus.py   held-out 语料构建器
alternatives_gen.py       替代集词汇生成器

# 训练
train_perception.py       感知头训练（检测 / rnode / CTC 四路监督）
train_semantic.py         语义头训练（DFM / AR / pointer 三实现同预算）
train_domain_joint.py     联合域适配（检测头 + 几何增强 + 真实页校准）
train_detection.py        检测域适配（center_loss 饱和修复 + 扫描退化增广）

# 评测
evaluate_end_to_end.py    端到端跨域评测（MarkushGrapher-2 三个真实页 split）
evaluate_two_stage.py     两段式真实页评测（IP5-M 575 页固定分母）
evaluate_two_stage_joint.py  两段式评测（联合域适配 checkpoint）
evaluate_synthetic.py     合成回归评测（oracle 骨架几何）
eval_perception.py        感知头单模块评测（rnode / glyph / CTC）
align_gold_graph.py       图-像对齐（RANSAC + 质量门）

# 测试
test_rflow_semantic.py    语义头 13 项回归测试
test_markush_head.py      感知头回归测试
test_contract.py          装配/比较器回归测试
test_alternatives_gen.py  替代集生成回归测试
```

## 使用

依赖两个环境（RDKit/transformers 与 MolScribe 训练栈的版本要求不同）：

```bash
# 模型训练与评测（RDKit 栈）
python train_semantic.py train
python evaluate_two_stage.py

# 端到端评测（MolScribe 栈，torch 2.1.2 + cu121）
python evaluate_end_to_end.py --ckpt <swin_base_transformer_best.pth> \
    --splits ip5-markush,m2s,uspto-markush

# 回归测试
python -m pytest test_rflow_semantic.py test_markush_head.py \
    test_contract.py test_alternatives_gen.py -q
```

## 关键 checkpoint

| checkpoint | 说明 | 位置 |
|-----------|------|------|
| swin_base_transformer_best.pth | 端到端微调 best | molnextr_ip5m_mix/ |
| joint5_final.pth | 联合域适配（工程化检测头） | m5_domain_joint5/train/ |
| uspto_hist_final.pth | 元素直方图弱监督 | m5_uspto_hist/train/ |
| readnoise_final.pth | 部署噪声鲁棒基座 | m5_read_noise/train/ |
| ar_final.pth | 语义 AR 头 | m5_semantic_train/train/ |

## 数据源

| 数据集 | 规模 | 来源 | 许可 |
|--------|------|------|------|
| USPTO mol-m-54k | 54,985 真实页 | MarkushGrapher-2 (CC-BY 4.0) | 开放 |
| IP5-M | 878 真实页 | MarkushGrapher-2 (CC-BY 4.0) | 开放 |
| Mol2Smiles / USPTO-Markush | 103 / 74 页 | MarkushGrapher-2 (CC-BY 4.0) | 开放 |
| MolScribe-USPTO | 680k MOL+TIF | USPTO Grant Red Book | 公有领域 |
| markush_render_v5-v6 | ~50k 合成页 | 自研渲染管线 | 内部 |

## 实验记录

完整实验日志（日期、配方、指标、排除法证据链）见 `EVAL_RECORD.md`。
已废弃的中间实验脚本归档于 `_archive/`（不随发布分发）。
