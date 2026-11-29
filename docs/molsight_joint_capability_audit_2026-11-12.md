# MolSight 小分子与多肽同步提升：独立审计与继续执行条件

日期：2026-11-12。用户目标是完整小分子与多肽同步提升，重点环肽；暂不处理 Markush/fragment。不使用 SELFIES，不从头训练基础模型。本文是实际源码、数据、参数和推理复核，不能以数值有限或单域 oracle 成绩代替产品验收。

## 结论

旧空间图路线有可复现的条件学习收益，但尚无本次材料支持的图像端到端通用识别改进。当前队列含数据错位、错误 loss、错误匹配与不可执行脚本，不能直接启动噪声训练或扩展100k训练。原始代码、日志和权重保留，审计未修改这些文件。

审计目录：`/data/BioChemInsight/output/ocsr_audit_2026-11-12/`。`inventory.json` 绑定107个原始文件，其中93个代码/报告/日志有副本，14个检查点有SHA256。三个独立审查分别覆盖数据、架构/评估、训练/参数；主审另做静态检查、评估契约探针和实际GPU复现。

## 1. 哪些成绩是真的，分别证明什么

### 1.1 原始空间 reader：GPU独立复现

使用冻结源码副本和原始权重，63条唯一 record_key、没有优化器更新。重新得到：

| 检查点 | parsed | topology exact | 完整带手性 exact | 楔键头来源 |
|---|---:|---:|---:|---|
| wedge_joint | 60/63 | 19/63 | 19/63 | 自身 |
| phase1_last | 61/63 | 29/63 | 28/63 | wedge_joint |
| focal_last | 61/63 | 25/63 | 24/63 | 自身 |

证据：`oracle_reproduction/report.json`、`predictions.jsonl`、`run.log`，含源代码、视觉基座和reader权重哈希及预测SMILES。

**性质必须标为 oracle-coordinate conditional reader diagnostic**：`canonical_eval.py:141–172` 从验证标签/原始绘图获得真实原子数、词法顺序和坐标。模型预测元素/键/楔键，但没有自己从图像发现全部原子。因此这些数值不能与无这些辅助输入的 AR SMILES 1/63 当成公平端到端提升。旧脚本`canonical_eval.py:219`还把`phase1_last.pth`命名为`focal_last`输出；本次以实际文件与SHA纠正。

63张原始validation具有63个独立component，与适配train的component和literal SMILES重叠均为0。这一事实与内部heldout泄漏要严格区分。

### 1.2 独立 reboot 支路

`training/ocsr_reboot/model.py` 是 **MolNexTR warm-start**，不是原MolSight参数微调。当前118项CPU测试通过；v3实际10000步日志、参数及优化器审计有效。但最终自由生成只有train **15/16**、validation **0/5** exact。它证明预训练模型可记忆大部分小诊断集，未证明泛化，更不能记作MolSight能力提升。

旧执行日志`docs/ocsr_reboot_execution_2026-11-11.md`中“正在训练”的段落已过时：现场无这些训练进程，新v3状态是`training_finished_requires_acceptance`。旁支`free_gen_eval.py`跳过正式预处理、混合train/val且未约束EOS，不能覆盖正式`train.evaluate`结果。

## 2. 必须先处理的缺陷

| 优先级 | 证据位置（旧空间图目录） | 实际问题与影响 |
|---|---|---|
| P0 | `stage5d_detect.py:63–65` | Hungarian focal分类代价写成positive+negative，而非positive−negative。同坐标下p=.5比p=.9代价更小，匹配方向错误。 |
| P0 | `stage5d_detect.py:308–310` | DN标签用batch维构造长度1，再广播。实际64个DN查询全部被标正，包括32个随机负查询。CPU梯度证明负查询也被推动为正。 |
| P0 | `stage6h_focal.py:76`及i/l/m复制函数 | `grouped[...,0].softmax(-1)`沿候选原子j轴，而不是五种化学类别轴。200原子容易负样本权重实际约0.990025，正确类别概率应约0.000004。γ比较和“难负focal有效”的机制归因无效；已有分数仍是实际条件分数。 |
| P0 | `convert_mass_gen.py:21,31–45` | 只遍历前6000个MOL；标签使用原始MOL坐标缩放/clip，图像却由RDKit独立绘制。64个MOL共18499原子独立对照平均误差559.85px/1024，68.43%原子压在x=0或y=0。尚未发现mass_gen_cache，不能断言旧权重用过这些错误标签，但不能让它进入下一轮。 |
| P0 | `stage6m_continue.py:281–284,382–383`；h/l类似 | 加载楔键头后又新建同名头，覆盖已加载权重。继续训练/γ消融混入头部重新初始化，不能只归因共享trunk互扰。旧检查点不绑定完整源码，历史执行范围另受限制。 |
| P0 | `merge_route*.py`；v3:112–115 | 合并路径仍用真值gold_n选top-k；v3又使用未定义top_indices，且wedge logits计算后未应用。不是有效的完整手性图像端到端路线。 |
| P0 | `stage7_noise_finetune.py`、`noise_finetune_v3.py` | 静态检查分别发现7处、2处未定义名称；另有GPU/CPU坐标混用、首步评估q/r不存在、标为focal实际调用普通loss等路径。现有日志有真实设备错误退出。不能直接启动。 |
| P1 | `stage5d_detect.py:69,80–86`；h/i切分 | 图片级随机heldout：stage5d重建30条中24条component已见于train；h/i为5/30。内部F1不能当独立化学实体泛化。 |
| P1 | `spatial_atom_graph2.py:39–48` | CoordFourierEncoder没有sin/cos，只把x/y乘频率；8维列输入的实测rank为2，与文档声称的Fourier编码不符。修改基础函数会改变检查点语义，必须版本化，不能偷偷改后仍沿用旧锚点解释。 |
| P1 | `spatial_atom_graph2.py:61–67` | DCA四个采样点的零初始化保持对称；CPU连续三步点间spread为0、采样权重梯度为0，名义四点退化为重复采样。真实旧权重也有对应不动参数。 |
| P1 | `patent_augmentation.py:52,70,98–112` | JPEG传不支持的quality_range、RGB直接OTSU报错后均静默跳过；intensity未用，训练目录中没有调用证据。代码存在不等于增强已生效。 |
| P1 | `canonical_eval.py:173–185,212–240` | cache静默跳过；anchor不校验n/keys；失败return导致exit0且旧JSON仍在；chord_fp/missing从未计算却默认输出0。不能称“评估纪律已完备”。 |
| P1 | `stage6i_twophase.py` phase2结尾 | phase2只存JSON，没有最终完整权重；phase1_last不能代表两阶段最终模型。 |

证据分别见`architecture/{findings.md,probe.py,probe.json}`、`parameters/{findings.md,parameter_audit.json,cpu_training_math_probes.json}`、`data/*.json`、`evaluation/probe.json`。静态F821总计17处，完整输出在`undefined_names.json`。

未误报的项目：三份single logits再做概率合并在现有化学loss/评估下自洽，相当于single加log(3)先验，不是单凭重复代码就判错；DN常规查询与DN查询是两次独立执行，并未证实“拼接无mask造成推理真值泄漏”。

## 3. 梯度与最终参数的结论边界

五个重点旧检查点（phase1_last/focal_last/wedge_joint/backup_last/detect2）均为有限FP32，无NaN/Inf，最大绝对值约5.16–6.51；没有发现数值爆炸。但都缺optimizer、scheduler、RNG及真实step，不能据此证明训练全过程梯度正确或精确续训。detect2配置标80000，现有日志最后60000；100k完成无法证实。

phase1的坐标编码器、edge scorer和部分trunk确实变化；feature_proj/element_head不变符合部分主动冻结，context_proj在run_reader中不调用。不能把全部不动参数一律判为梯度故障。DCA采样权重及部分coord_head长期不动则与已复现的结构问题对应。

reboot v3的10000条连续日志中，encoder/decoder/graph_head梯度范数逐步有限、非零，无missing梯度；最终494个优化器参数的step均为10000，形状/名称覆盖、二阶矩、payload与源码哈希通过。**正确更新与独立泛化是两个要求，0/5 validation仍不通过产品验收。**

## 4. 数据分布：分层均衡，不能只扩环肽或机械均匀

18,883个accepted生成分子确实是独立isomeric SMILES，另10个生成失败；但全部属于`head_to_tail_patent_large`、189–403原子、全部training_admitted=False。不存在已准入且对齐的28534张通用训练图证据。

后续数据契约应包括：

1. 主域分别覆盖完整非肽小分子、线性多肽、环肽；环肽再分头尾闭环、侧链闭环/套索、二硫键、多重闭环及非天然修饰。不用原子数代替化学类别；完整盐/多组分结构也不能简单当fragment排除。
2. 域内按原子数/图上键长、环大小、元素/电荷/同位素、立体中心、来源和绘图风格分层。稀有困难层补样，避免同一分子的多渲染图冒充更多化学多样性。
3. 以真实目标场景分布保留自然权重，同时记录每域/每层实际优化器更新曝光；在开发集上校准采样比例，不能先指定一个“最优均匀比例”。
4. 按完整分子身份/component分组，能取得专利/文献family时进一步按family划分；先冻结划分再渲染/增强。当前无法验证历史预训练重叠，不宣称彻底未见。
5. 原子标签需覆盖真实小分子的元素、形式电荷、同位素与完整立体语义；旧elements=36及仅元素头不能作为通用完整小分子表示。

## 5. 专利化增强必须可见、同步、可审计

- 先从真实专利图测量分辨率、键/字线宽、压缩、灰度、倾斜和噪声分布，生成匹配范围的混合增强，保留一定比例清晰图。
- 缩放、旋转、裁剪、padding用同一变换同步图像与坐标；坐标来自实际drawer.GetDrawCoords及之后的真实输入变换，而非原始MOL几何。完整结构不得被裁掉。
- JPEG、模糊、二值化等不能修改分子标签，也不能把字/楔键损坏到不可辨认后继续按完整正确图监督。
- 保存分层增强接触表、参数/种子、图像SHA及变换链。增强异常应显式计数/失败，不得吞异常后仍称增强成功。
- 分别做无增强/真实范围增强的受控消融；模型、数据划分、预算和初始化都保持一致。仅噪声teacher坐标不能模拟检测器漏原子、重复原子和元素错误，σ要按实际定位误差/键长尺度校准。

## 6. 真实专利评估与共同验收门槛

官方[Keylab/OCSR-Benchmarks](https://huggingface.co/datasets/Keylab/OCSR-Benchmarks)区分USPTO真实5719张和Indigo/ChemDraw合成图，不能混算。本地真实原图和MOL已完成固定版本核验：官方revision为`2fdcdc59067acb36d84ddc82c1ace24c91d5ad71`，5719张逐像素一致；86条官方标签无法严格解析，另6条可解析标签与MOL冲突、7条MOL无法核验，重复结构也单列。最终严格可评分集合5607张/5607化学身份，只有664个来源components。对当前适配train+validation的已可比较身份/图像/component，重叠为0；扩展标签完整身份及历史预训练曝光仍未证明。另导出664个component各一图子集。结果以独立目录`/home/dahuilangda/molsight_work/ocsr_real_patent_eval_v1/`的`benchmark_cohorts.json`和`additional_cohorts_v1.json`为准。适配数据去重不等于证明原始预训练没有见过公共benchmark。

真实测试要求：

- 输入仅图像；原子数、坐标、类型与完整结构均来自模型，不得gold_n top-k或teacher坐标。
- 真实小分子、真实线肽、真实环肽分别给分母、解析率、无立体topology exact、带完整立体RDKit graph exact；另列尺寸/风格/来源困难层。USPTO5719不足以单独验收环肽。
- 正式测试保留自然分布，不把所有层机械均匀化；另设均衡诊断集和困难集。所有失败保留在分母，不能因缺标签支持或解码失败静默drop。
- 与原MolSight及公平预算的MolNexTR在同图、同化学等价契约下做配对比较。预先声明是否使用修复/组装规则，并单列原始预测与后处理后的结果。
- 小分子与环肽必须各自有独立端到端收益，多肽总体收益及线肽保留也要成立；禁止用加权总分掩盖单域退化。数据量不足时报告不确定性，不能以少数样本的涨跌宣称通用提升。

## 7. 下一轮执行顺序

1. 先冻结现有资产与本次条件复现；不再覆盖同名last文件。
2. 在独立版本中合并重复训练/评估代码，修正匹配符号、DN形状、focal类别轴、头重复初始化；加入真实函数的梯度方向、形状、概率平移不变性与初始化身份回归检查。
3. 修复并独立准入图像/坐标生成，落实三域component级划分、真实范围增强和实际曝光审计。
4. 继续以MolSight为目标基座做受控小预算真实更新，验证每模块梯度、参数变化、完整checkpoint、精确resume；另一MolNexTR支路只作明确命名的对照，不能混报成MolSight提升。
5. 先验证完全不依赖真值坐标/数量的合并路线，再考虑扩大步数或强化学习；先验收三域真实图指标，再进入真实服务、资源与前端联调。不要为“首个非零”牺牲输入纯净和验收范围。

当前状态：审计发现已具备复现证据，旧队列未启动，整体产品目标仍未达成。

## 8. 本轮已启动的真实图基线（不是训练）

`/home/dahuilangda/molsight_work/ocsr_real_patent_eval_v1/molsight_baseline_comparison_v1/plan.json`冻结MolSight SFT2000与graph500两个既有检查点，在相同5607张真实图、FP32、512输入、2048长度预算下分别推理，优化器更新为0。现已完成：SFT2000为5090/5607（90.779%）带手性exact，graph500为5100/5607（90.958%），增幅0.178个百分点；664个component聚类bootstrap的95%变化区间为[-0.205,+0.563]个百分点，跨零，不能认定可靠改进。拓扑exact为5287→5308，两个未人工复核的环肽候选均为0/2。`comparison.json`同时保留终止且exact与尺寸层诊断，不把5607视图当独立试验。

该真实集严格子集只有86个未经人工核验的肽候选、2个环肽候选（36及107原子）、没有189原子以上的大型环肽，不能替代真实环肽验收。这些真实图成绩不构成已解决目标大环肽的证据；这些基线也不是修正上述P0后的新训练模型。所有计划、源代码、checkpoint、数据与预测哈希会留档，无自动部署。

## 9. 下一步已开始的修正（2026-11-12）

新增`training/molsight_multitask/focal.py`，统一类别轴概率、固定负样本分母、逐图平衡与显式缺失标签；明确区分detach权重的surrogate和完整focal梯度。`test_chemical_focal.py`六项检查通过，包括候选数量不变性、共同类别logit平移不变性、γ=0与既有目标及梯度一致、空监督零梯度、非法输入拒绝。尚未接入任何训练入口，不宣称修正后模型已有收益。

Matching及DN复用已经通过审查的`training/ocsr_reboot/objectives.py`纯张量数学函数，它们与MolNexTR模型无依赖；下一版MolSight检测训练必须显式接入并验证，不能因helper存在就标记训练正确。旧检查点若要精确重启需使用其冻结源码，本次新loss文件不应被悄悄并入旧resume契约。

## 10. 部署升级：peptide_visible + multiscale 上线（2026-11-12，ZCode 会话）

在保持审计结论（产品目标未达成、验收双门制）不变的前提下，把已实测更优的已有资产部署到前端服务：

| 项 | 旧部署 | 新部署 |
|---|---|---|
| artifact | artifact_visible_final_v1 | artifact_root_hard_v1（backbone=graph500 冻结，sha256 9208dbd0…） |
| 分支策略 | preserve_ar（硬编码） | peptide_visible（MOLSIGHT_POLICY 环境变量） |
| visual 分辨率 | 单尺度 768 | multiscale [768,1024,512]（MOLSIGHT_GRAPH_SIZES） |
| 推理校准 | calibration_final_v1（绑定 visible_final） | 移除（multiscale 验收即用 artifact 默认 threshold 0.5） |

预期成绩（全部为 root_acceptance_v1 已实测数字）：USPTO 5607 保持 5102（AR 分支逐字节不变）；dev 线肽 33→58/64；dev 环肽 32→57/66；dev 小分子 33/64 不变；真实 macro 3→4/15。

端到端验证：部署容器内 worker ready 事件（policy=peptide_visible, threshold=0.5, graph_sizes=[768,1024,512]）；环肽样本走 visible_graph 分支 exact；小分子走 molsight_ar 分支。冒烟脚本与记录：`/home/dahuilangda/molsight_work/deploy_upgrade_v1/`（smoke_test.py、DEPLOY_RECORD.md）。回退：revert worker 与 compose.override 两文件 + `docker compose up -d`。

补充评估：artifact_root_diverse_v1 在 dev 194 multiscale 为 145/194（hard 146/194），不改变 hard 部署决策；结果在 `validation_194_multiscale_diverse_v1/`。

已确认的下一训练项根源：visual head 训练集（diverse_small_v2/manifest，9316 条）全部合成渲染、0 真实专利图——这是 visual 分支真实图仅 1611-1926/5607 的直接原因。真实数据混训需引入 USPTO 评测集之外的真实专利图训练源（禁止用 5607 评测集训练，避免烧毁基准），置于 P0 修复完成之后。

## 11. P0 修复完成 + macro15 归因 + AR 候选解码实验（2026-11-12 深夜，ZCode 会话）

### 11.1 P0 修复（CPU-only，33/33 回归通过，零 checkpoint 触碰）

- stage5d_detect.py：Hungarian 代价改 positive−negative（p=0.9 代价 −1.3986 < p=0.5 −0.0866，方向已证反转修复）；DN 标签改逐查询 64 维（负查询梯度 +0.0035 推离正类，旧 bug −0.0012 推向正类）
- stage6h/l/m：focal 概率轴修复为类别轴（委托已过审 focal.py；易负样本权重 0.990025→3.4e-11；γ=0 与 CE 梯度差=0）
- stage6h/l/m：楔键头二次构造覆盖已删（加载后逐参数 torch.equal 校验，fail-closed）
- canonical_eval.py：anchor 失败 exit=2、cache 三重哈希校验、chord_fp/missing 在 valence-greedy 最终图真实统计
- **chord_fp 基数定论**：wedge_joint 最终图净键盈余 +1.367 键/分子（phase1 +0.82、focal +0.92）；1137 是早期 argmax 时代口径、137 是 argmax 图口径、0 是从未计算的占位——三个历史数字互不可比

### 11.2 真实大环肽 15 例归因（与 root_acceptance 同口径）

- AR 3/15、visual hard 2/15、visual diverse 3/15、路由 hard 4/15 / diverse 5/15
- **路由零损失**：hard/diverse 均已打满各自 oracle，AR_correct_overridden 全空
- 失败分类：残基漂移/重复 7、环闭合接位错 4、解析失败 4（内容先漂移）、单手性 1、visual 装配/价态层 11（2 例元素组成全对仅键级错）
- **9 例可在解码/装配层修复，4 例架构性**（95-137 原子超宽拉链布局 + 重复退化）
- 图像侧：分辨率全部充足（512px 反而最稳）、零缩写障碍

### 11.3 AR 候选解码实验（部署同款 backbone，无重训）

- **发现并修复运行时隐藏缺陷**：BeamSearchDecoder 重排 beam 时不重排 KV cache（`rearrange_kv_cache` 被注释），beam 路径从未可用；cache-aware 修复版在 `deploy_upgrade_v1/beam_decoder_v2.py`
- macro15 候选 oracle：greedy 3 → ∪beam4 4 → ∪beam8 5（#13 金标在 beam8 rank5）；#11 金标不在任何候选（架构性）
- 候选选择两策略（oracle-free）：conservative 3/15（greedy 总能解析时不增益）、aggressive 4/15（化学打分选中 #13；结合部署路由 visual-first 规则预期 6/15）
- 待 dev 肽集回归门结果（评估运行中）；非肽图像保持 greedy 逐字节不变，USPTO 无回归风险

### 11.4 候选选择部署决策（最终）

dev 肽集 130 例 + macro15 全量评估：组合路由（visual-first-peptide 外壳 + AR 候选内核）
- conservative：零回归零增益（consensus 增益全部被 visual-first 覆盖）
- aggressive：macro 4→5（+#0 +#13、−#8 回归），dev 115→114（−#25 回归、零新增）
- **结论：不满足"dev 不回退"部署门，不部署。** beam 候选的增益（金标在候选集中）真实存在，但 oracle-free 打分规则尚不能无回归地兑现；CacheAwareBeamSearchDecoder 保留为评测/训练资产（运行时 beam 的 KV-cache 缺陷修复）。

## 12. pixel 语料控制组训练重启（2026-11-13 凌晨）

- full_visible_groups_v3 语料 56,096 条全部通过图像尺寸/坐标边界静态扫描（0 坏记录）——其失败根因是**语义级坐标框架错位**（bounds 合法但位置错，即 convert_mass_gen P0），静态扫描无法检出；pipeline.json 已指定 pixel_aligned_corpus_v1（56,094 条，training_release_approved=True）为替代语料
- 启动过程中的两个守卫按设计拦截并修正：(1) 训练源码溯源绑定要求 CWD=仓库根（launcher 加 os.chdir）；(2) **warmstart inference_sources 检测到 inputs.py 被修改即拒绝**（本次曾尝试加边界舍入钳制，与 warmstart 契约冲突——已从 source_snapshot 恢复原版字节，钳制未引入；若 pixel 语料训练再触发边界崩溃，须版本化新模块而非改旧锚点）
- control 训练配方与失败运行逐字相同（visible、native 预处理、train_sizes 512/768/1024、warmstart diverse_hard_1500、20k 预算/5k 评审边界、seed 46、lr 5e-5），GPU1 顺序执行
- 早期健康指标：loss 单调降（428 原子环肽 1.79→0.15）、梯度各组有限非零、无 OOM（~2.8GB/16GB）

## 13. pixel 语料控制组训练结果与晋级决策（2026-11-13）

**实际预算**：计划 20k，实际 16k（update ~16k 时命中 native 白裁剪浮点舍入把边界原子映射到恰好 w 的 `Source coordinates out of bounds`——该问题需版本化新模块解决，不能为续训偷改被 warmstart/resume 溯源绑定冻结的共享源码；内部评估 6k-16k 已平台期，边际价值低，如实按 16k 结算）。

**验收结果**（同一 multiscale 协议 + cached AR 路由，dev194 分域）：

| 域 | 部署 root_hard | 5k pixel | 16k pixel |
|---|---|---|---|
| 环肽 66 | 57 | 56 | **58** (+1) |
| 线肽 64 | 58 | 55 (−3) | 55 (−3) |
| 小分子 64 | 33 | 33 | 32 (−1) |
| 194 总 | 148 | 144 | 145 |
| macro15 路由 | 4/15 | **5/15** | 4/15 |
| USPTO 150 抽样路由 | 131（冻结 AR） | 未测 | **132**（+1，无回归） |

**晋级决策：不晋级，保持 root_hard 部署。** 两个候选都不满足"单域不回退"门（16k 丢线肽 3+小分子 1；5k 丢环肽+线肽）。USPTO 侧两候选均无回归（AR backbone 冻结一致）。

**结论与教训**：
1. 56k 语料（39k 小分子）未转化为肽域收益——采样配比（40/20/40）下线肽层仅 3,231 条记录被稀释，线肽 −3 的回归与容量转移一致
2. macro15 上 4-5/15 的波动在 n=15 噪声内；5k 检查点曾达 5/15，但不足以单独晋级
3. 下一轮前置条件：线性层过采样/配比重平衡 + seed/预算敏感性（verified 对照臂）+ 边界舍入的版本化修复（新模块，保持旧溯源锚点冻结）
4. 本轮全部产物（检查点、验收报告、日志）保留于 pixel_corpus_run_v1/，部署服务未被触碰

## 14. 前端端到端浏览器走查（2026-11-13，Playwright 真实 UI 流程）

测试：scirep_benzimidazole.pdf（Scientific Reports 苯并咪唑 SAR 论文，14 页，GitHub 仓库无 data PDF，用项目本地数据 PDF）。

### 发现并已临时修复（容器层，重建即失）
1. **web 501**：容器内 static-server 为 8 月旧版（无 do_POST 代理），仓库新版未进容器（docker/ 不在挂载清单）——docker cp 新版 + restart 已修；持久化需镜像重建或把 docker/static-server.py 加入挂载
2. **worker 缺 ultralytics**（清华镜像补装 8.4.199）：MolDetv2 是唯一结构检测器，缺失=结构提取全瘫。此前 WO2024180521 "无结构" 假象即此问题——已列入修复后重测

### 结构提取链路实测（修复检测器后）
- 自动页面检测正常：LLM 选中 [2,3,4,8]；检测器工作；box gate + MolNexTR + 识别链全通
- **strict/balanced 均 0 结果**：11/10 个候选全被丢——MolNexTR 识别全部成功（含活性先导 G 的 SMILES 完全正确），但 visual-role 分类器判 G=reactant、表格结构=table_entry，而 "only target/final-product kept" 过滤把非 final 全丢
- **permissive 仅 2 条**：6a-r 系列母核（SMILES 正确）+ 表格 BR 结构；reactant/intermediate 在 permissive 仍被丢
- page 8 段分类返回空字符串被静默跳过
- 一个单结构框被 box gate 误判 multiple_structures（VLM 描述了整页 Figure 1 而非框内内容）

### role 分类器根因方向（待 agent 深度调研确认）
分类体系缺"无反应上下文的独立分子"角色；prompt 无"无箭头时禁止 reactant/intermediate"约束；role 被用作删除依据而非元数据。

### UX 其余观察
- Jobs 模态正常（状态/消息/进度清晰）；主视图 12 分钟管线期间进度反馈不足
- "Markush & fragment assembly: Unavailable" 无解释
- 任务 completed 但 0 结构时无漏斗诊断（检测→gate→识别→过滤 各步计数）

## 15. visual-role 分类器根修 + 深度 code review + 前端修复（2026-11-13）

四路独立 agent 调研（role 根因 / UX / code review / 文档规范）后的集中实施。

### 根因（第五个 bug 为全场放大器）
- **bbox 坐标转置**：`bbox_yxyx_to_xyxy` 对 XYXY 框做 x/y 交换 → 红框画在错误位置（非近方形框基本随机）→ box gate 与 role 判定的 VLM 输入全被误导，幻觉（"joined by a plus sign"）由此诱发
- **归一化层销毁合法枚举**：classify 契约允许 noise/uncertain，但 `_STRUCTURE_TYPE_SYNONYMS` 不含它们 → 归一化为空串 → 静默丢弃（page 8 段、Figure 1 一半化合物由此蒸发）
- **role 分类体系缺"无反应上下文"类**：无箭头时模型只能硬套 reactant（G 被误判）
- **gate 输入双页拼接 + 红框错位**：2382px 拼图里红框占 0.3%，VLM 只能对整页讲故事
- **role 被用作删除依据且与 strictness 无关**：strict/balanced 全丢 reactant/intermediate/table_entry

### 已实施修复（全部卷挂载即时生效）
- A 坐标统一 XYXY（image_utils + structure_parser 两处定义 + scheme review 解包）
- B 归一化承认 noise/uncertain；静默丢弃段改为 filtered 留痕行；classify 三处调用补 audit_path
- C VISUAL_ROLE 新增 `standalone_compound`（schema+prompt+examples+scheme prompt 的 context gate 与反幻觉条款）
- D gate 输入改单页图（双页拼图另存 crossref）；box gate prompt 加"只看框内"契约
- E(简化) gate `uncertain` 在 balanced/permissive 放行；`partial_or_truncated` 先补框重试（pad 20%）
- F 过滤语义重设计：`role_filter_should_drop(role, id, strictness)`——permissive 不删 role；balanced 只删明确反应位；strict 加 ID 要求；空 SMILES 行落 filtered
- G（观测）段级丢弃全部留痕（原因+计数进 filtered CSV）

### code review 修复（同批）
- P0：fragment 救援分支永假比较（quality_reason 前缀）；`_constants` 未定义致 label-rewrite 静默 no-op（2 处）
- P1：proxy 装饰器 try/finally；CSV 公式注入消毒（`_csv_safe_frame`，6 写点）+ `read_csv(dtype=str)`；子进程异常兜底 task→failed；imread None / 缺页计入 failed_pages；P1-2 页级 review 一致性（agent 建议，后批实施）
- 死代码：batch_process_structure_ids、cost_time、predict_segment_file/_predict_molnextr/health_check、未用 import

### 部署持久化
- compose 挂载 docker/static-server.py + start-web.sh（防镜像陈旧）；Dockerfile 钉 `ultralytics==8.4.199` + 导入冒烟；镜像已重建、容器已重建
- 教训两条：①单文件 bind mount 的 inode 陈旧问题（重启容器重新解析）；②挂载的 start-web.sh 需执行位

### 回归（苯并咪唑论文 balanced）
- 修复前：0 structures（10 候选全丢）；**修复后：8 保留（6 个正确 SMILES 的 standalone_compound + 2 个 markush 占位）+ 9 条留痕过滤**（reactant/intermediate/噪声各带原因）
- 视觉验证：红框精确圈住化合物 G（修复前错位到文字区）
- 前端：full pipeline toast 真实计数、Step 4 空态文案分流、Step 2 被过滤候选面板、UI 构建部署完成

### 已知遗留（后批）
- P1-2 页 scheme review 回填一致性；P1-3 predict_lock 卡死缓解；P1-7 孤儿子进程收养；markush 行（无 SMILES）的 UI 呈现策略；ID 抽取 "6a-r" 系列标签的语义处理；detection recall（page 2 化合物 B/C 漏检）

## 16. 四路工程化 review（2026-11-13 深夜）

独立四路（结构链路/前端部署/仓库卫生/AI 味审计）共产出 P0×7、P1×5、清单百余项。已实施：

**P0 修复**
- ledger 接线三处断裂（process_segment 未收 ledger、补页 submit 漏参、匹配键在补框重试后失配）——此前"18/18 终态"实为行合成假数据；修复后 19/19 真实终态
- proxy 并发竞态：os.environ 翻转在页线程池下永久泄漏/丢代理——改为 require_openai() 工厂内 http_client 显式绑定代理
- ledger.open_unit bbox int 归一（numpy bbox 会炸 json）
- 前端被过滤面板键名大小写（PAGE_NUM/STRUCTURE_FILTER_REASON）
- CSV 消毒与 dtype=str 读回的永久污染（读侧对称剥离 + 前缀收窄为 =/＠/tab）
- mergeStructureRecordLists 去重键含 sequence 致永不命中

**P1 修复**：6 处 pd.read_csv 统一 _read_csv_strict；open-job/URL 恢复补 filtered_records；空态文案两处统一；拒绝行泄漏主表分流；crop_check 矛盾和解

**工程化**：AI 味注释清理（App.tsx 15 处、main.py 20 行、pipeline.py 9 行、structure_parser 8 处、work_queue __import__、%-格式化）；死代码/死分支；仓库卫生（死测试脚本、残留 log、runtime_models 空壳、.gitignore 补 override）

**新发现资产风险（待用户决策）**：skills/name_resolution、frontend/ui/scripts/precompress-assets.js、11 个 utils、training 多个模块被活引用但从未 git add——fresh clone 会断链；另有 upload_to_hf*.sh 含明文 HF token 建议轮换。

**回归**：全仓 py_compile ✓、tsc+前端构建 ✓、端到端 11 条保留 + ledger 19/19 真实终态 ✓。备份：code_backup_20261113.tar.gz。

## 2026-11-28 三域训练验收

公开对照用 OCSRGlyph 的 USPTO-5719 全立体化学口径，小分子另跑 Wild-OCSR。Markush 分别复跑 MarkushGlyph 的图片输入和 MarkushGrapher-2 的文档输入。M2S 与 IP5-M 比较必须用相同的输入范围、金标和评分器。多肽单独报真实线性、非天然残基、头尾环、侧链交联和大环。每张图同时报告同构分子图、立体化学、单体图与闭合位点的准确率。合成渲染只用于训练和分布诊断。[Glyph](https://arxiv.org/abs/2607.28532) · [MolParser](https://arxiv.org/abs/2411.11098) · [MarkushGrapher-2](https://arxiv.org/abs/2603.28550)

现有 882 条开发面板中，真实发现组的 32 条线性候选有 5 条可用完整分子协议评分。28 条环肽候选中有 1 条已用于诊断，其余 27 条只有 2 条可用。完整分子标签能被解析只证明符合评分协议，人工仍需核对图、单体和闭合位点。96 条 Markush 使用单独的结构与取代基评分协议。复核可运行 `python -m training.molsight_data.audit_complete_targets PAIRS... --exposures EXPOSURES`。

用发布工件 `491c648a203c` 在 CUDA 上做了 14 张只读检查。小分子 0/4，真实线性候选 0/4，真实环肽候选 0/2，专利风格的大环合成渲染 2/4，均为完整异构 SMILES 精确匹配。权重未改变。这批结果用于定位问题，规模不足以排名。

第一轮受控训练使用 SHA-256 已与上游发布记录核对的 MolSight 权重作为原始对照，并将本地续训权重列为独立对照。模型共享视觉编码器和序列解码器，使用任务标记区分完整分子、Markush 和多肽输出。完整分子输出异构 SMILES 与原子键图。Markush 输出带连接点的骨架以及有文本证据的变量定义。多肽输出单体和显式连接，使用 PeptideCore 重组后与原子图核对。先跑三域各自的基线和联合对照，再启用原子坐标与键监督。真实图、金标和文档家族在候选训练前冻结，拆分时同时检查图像、结构和专利家族重叠。

上线验收记录三域各自的精确匹配、无效输出率、拒识后准确率与覆盖率、延迟和显存。保留逐样本预测，与对照做配对比较，再以固定种子的短训练验证多卡梯度、断点恢复和推理加载。生产权重只在三域及主要子组通过受控比较后更新。


### 检查点来源

发布工件 `491c648a203c` 的 544 个 backbone 张量与 `molsight_graph_joint_focus_v2/update_000500.pth` 逐一相等。按实际文件 SHA-256 与训练计划中的初始哈希回溯，来源链依次为：

| 检查点 | SHA-256 前缀 |
| --- | --- |
| `molsight_graph_joint_focus_v2/update_000500.pth` | `9208dbd01d26` |
| `molsight_patent_sft_v5/update_002000.pth` | `a5138b8d9147` |
| `molsight_patent_sft_v4/update_001500.pth` | `ca1f6a96e83b` |
| `molsight_patent_sft_v3/update_002000.pth` | `1f822edb5ca1` |
| `molsight_patent_sft_v2/update_002000.pth` | `c83026fb599b` |
| `molsight_aromatic_sft_v4/update_001000.pth` | `b0041c41e03b` |
| `molsight_peptide_replay_v1/update_000250.pth` | `1c2abdaac37b` |
| `markush_v14_realpatent_sft_r3/epoch_0.pth` | `2bbfc2d0ff5e` |

这条链最早核验到的文件是本地 MolSight Markush 续训权重。更早记录指向本地多轮 Markush 微调与扩层。早期权重对照脚本将官方 MolSight-extra 作为起点，但首次训练加载文件缺少可独立核对的哈希。独立的 `ocsr_reboot` 分支使用 `models/molnextr_best.pth`，SHA-256 前缀为 `5990bc19aaaf`。 [MolSight 官方权重列表](https://github.com/hustvl/MolSight#weights)

### 官方权重同图对照

18 张开发样本使用相同图像、解码上限及化学评分。各对照使用其自身词表。官方 MolSight-Markush 的 `[R1]` 型输出通过显式格式适配评分。混合扩展和无法确定的标记仍保留为失败。此对照没有执行文档上下文识别。

| 权重 | 小分子 | 真实线性肽候选 | 真实环肽候选 | Markush | 专利风格合成大环 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方 MolSight-extra | 3/4 | 2/4 | 0/2 | 0/4 | 0/4 |
| 官方 MolSight-Markush | 1/4 | 0/4 | 0/2 | 1/4 | 0/4 |
| 本地 patent-sft-v5 | 3/4 | 2/4 | 0/2 | 0/4 | 0/4 |
| 本地 graph-joint-focus-v2 | 3/4 | 3/4 | 0/2 | 0/4 | 0/4 |

在单卡上用官方 MolSight-Markush `49ac71907fb6` 完成 12 次 BF16 监督更新。其中小分子 4 次、多肽 4 次、Markush 3 次、附件 1 次。每域使用 2 个开发样本验证执行，更新前后没有精确命中。连续训练与第 6 步保存后恢复的最终模型、优化器和调度器哈希完全一致。该实验验证训练和恢复路径，尚无识别提升证据。

官方 MolSight-Markush 的 128 步字符监督检查点 `527269427ce6` 在同一 18 张图上的结果依次为小分子 1/4、真实线性肽候选 1/4、真实环肽候选 0/2、Markush 1/4、专利风格合成大环 0/4。24 张域内开发图的精确命中数与更新前相同。继续增加同样的字符监督需要更大的受控实验来验证，当前结果尚未改善环肽闭合。

`training.peptide_data.export_helm_targets` 将已准入的识别行与原始 HELM 注释按图像哈希和分子标签关联，再逐条重组验证。v5 共导出 11,991 条记录，其中训练 9,684 条、验证 1,193 条、测试 1,114 条。覆盖 6,001 个不同 HELM，10,660 条含显式连接。文本中位长度 112，最大 190，所有字符已有词表 ID。侧表 SHA-256 为 `82942c7f36d4fa9ef13dba45895a19f414ff821ec9b6489488ff3a97ee190aef`，继承原始拆分和合成来源。

### HELM 监督配对实验

从检查点 `527269427ce6` 分别训练 128 步。两组的样本索引、顺序、优化器参数和验证图一致。HELM 组仅替换有重组校验的多肽训练标签，其他任务使用原标签。42 个多肽批次的目标 token 中位数从 434 降到 143。

| 验证指标 | SMILES 对照 | HELM 监督 |
| --- | ---: | ---: |
| 小分子精确匹配 | 2/6 | 1/6 |
| Markush 精确匹配 | 0/6 | 0/6 |
| 环肽精确匹配 | 0/6 | 0/6 |
| 环肽输出可解析 | 3/6 | 2/6 |

6 张环肽验证图均为合成图，含头尾环和二硫键。HELM 监督组仍输出 SMILES，未生成可解析 HELM。小分子保留检查拒绝该组的最终检查点。继续比较共享视觉特征下的独立多肽解码路径，需同时报告仅用图像时的任务判断、HELM 可解析率、环肽分子图精确匹配及小分子保留情况。

### 共享编码器与独立 HELM 解码器

固定 SMILES 对照检查点的视觉编码器，仅训练多肽解码器。12 张合成多肽验证图上，384 步和 768 步分别生成 3 条和 2 条可重组 HELM，完整分子精确匹配均为 0。能够重组的 5 条输出与标注重合的残基各为 0 至 3 个。无效输出包括段落不完整、重复占用连接位点、残基位置越界和未知单体。

用同一冻结编码器的图像特征训练路由器，训练与验证各类别分别抽取 128 张和 32 张，组件不相交。阈值 0.9 下，32 张合成多肽均路由至 HELM，96 张小分子、Markush 和附件图均保留通用解码。完整识别流程只计算一次视觉特征，专用解码未终止或无法重组时回退通用解码。路由训练分布中缺少独立核验的真实多肽。

21 张图的端到端配对评测中，9 张环肽均路由到专用解码器。4 张真实线性肽候选、4 张小分子和 4 张 Markush 均使用通用路径。专用解码器仅在 1 张真实环肽候选上输出可重组 HELM，且结构错误。两条系统路径均为小分子 2/4、Markush 1/4、真实线性肽候选 1/4、环肽 0/9。9 张环肽包含 4 张合成大环、2 张真实候选和 3 张来自同一专利家族的人工复核图。路由和重组路径已验证，当前解码器不符合部署验收。

### 像素原子图与定位诊断

使用发布工件 `491c648a203c` 对 5 种合成环肽各测试 2 个视图。仅用图像时精确匹配 8/10，匹配到全部 1,678 个标注位置，另有 2 个多余峰。供给标注位置时，元素 1,678/1,678、化学键 1,768/1,768、分子 10/10。供给坐标的结果只用于定位误差归因。

对无法组装的图，最多尝试移除 4 个低置信峰中的一个，仅保留重试中唯一可组装的分子。使用图像独立打分时，合成图由 8/10 升为 10/10。13 张真实图在 768 和 1024 输入下均为 0/13，在 1280 下仅命中 1 张线性肽候选，5 张真实环肽在三个输入尺寸下均为 0/5。峰重试未增加真实图命中。当前结果支持合成图上的误检诊断，真实图仍需跨来源的像素标注和独立验收。

实验数据集和解码接口现在独立于发布工件锁定的运行时代码。40 个源码文件的 SHA-256 与发布记录一致，当前工作树已能按原工件加载并运行 CUDA 推理。

### 真实环肽坐标和立体键复核

现有 `real_uspto_gold_v1` 的 637 张真实图全部为小分子，坐标来自模型。已审计的 `visible_data_v7` 中 4,926 张多肽图全部为合成渲染。USPTO-10K 的 15 张真实大环候选缺少独立坐标和专利家族隔离证明。发布工件在 768 输入为 0/15，512 输入为 1/15，1024 输入做单峰重试为 1/15，640 和 1280 输入均为 0/15。分辨率实验使用同一小样本，不能据此选择生产配置。

人工为 `US20220048946A1-20220217-C00006` 标注了 43 个原子中心和 4 条有方向的楔键。768 输入下，仅用图像检测到 43 个点，其中 42 个匹配。提供人工位置后，43 个元素和 48 条化学键均正确，分子连接图完全一致。4 条楔键只识别对 1 条，完整立体结构仍错误。标注覆盖图、CSV、图像哈希和逐键结果位于 `output/real_peptide_spatial_review_20261128`，用于诊断，未纳入训练。该样本表明真实图验收需分别检查原子定位、化学键和有方向的立体键。

### 键像素补判

实验解码器沿普通单键采样横向墨迹宽度，从渐宽方向确定楔键窄端，从纵向断续区分实楔与虚楔。只补判尚未分配楔键的四面体碳。同一中心出现多个候选时跳过。在人工坐标样本上，方向楔键从 1/4 提升至 4/4，重组后与标注分子完全一致。仅用图像时，该样本在 640 输入从失败变为精确匹配。768 输入仍然失败。

194 张合成验证图均只用图像推理。小分子从 21/64 到 24/64，线性肽从 45/64 到 48/64，环肽从 36/66 到 37/66。配对结果新增 7 个命中，没有样本由正确变为错误。15 张真实 USPTO 大环候选在 512 输入从 1/15 到 2/15，在 768 输入从 0/15 到 1/15。真实候选标签尚未全部人工核验，且用于开发的人工标注图包含在其中。实验输出见 `output/real_peptide_spatial_review_20261128/pixel_wedge_filtered_comparison.json` 和 `pixel_wedge_visible_194.json`。补判仍为显式实验选项。

### M2S 同图对照

固定官方 M2S 的 103 张图像，数据版本 `86f8e17d75699d8ed0799eb6d100ceba3faac56e`。本地 v5 数据的训练和验证拆分与 M2S 文件哈希及解码像素哈希均无重叠，测试拆分命中 103/103。此检查未覆盖历史预训练和专利家族。

本地联合检查点 `a5138b8d9147` 使用 512 输入、最多 1,024 token。103 张图中有 34 张同时正常终止且可解析。基础分子图匹配 30/103，保留 R 基、位置和重复单元等标注的精确匹配为 0/103。使用 DS4SD 公共评分代码复评，保守的本地格式适配可转换 32 条，精确匹配仍为 0/103。缓存的 MarkushGrapher-2 公布预测在同一评分环境为 55/103，原预测使用的文档输入条件与本地图像输入不同。

逐样本结果、图像重叠检查和 9 份固定分片见 `output/m2s_markush_comparison_20261128`。MarkushGlyph 的初次全量推理在 10 分钟时终止且未写出预测，后续按分片保存独立结果。

首个固定分片的 12 张图已完成。官方 MarkushGlyph 适配器 `2879b0380c26` 使用发布推理流程，本地模型使用原生预处理。配对程序逐条核对两边读取的图像 SHA-256。在同一严格评分下，MarkushGlyph 为 8/12，本地联合检查点为 0/12。基础分子图分别为 9/12 和 4/12。MarkushGlyph 的同分片 DS4SD 公共评分为 9/12，与严格评分采用不同口径。该分片不能代表全量成绩，完整的 MarkushGlyph 复跑尚余 91 张。

### MolNexTR 第五轮权重来源与配对结果

`molnextr_wildcard5_v1` 的启动参数及控制台加载记录均指向第四轮的 `swin_base_transformer_last.pth`。该文件当前 SHA-256 为 `cc4dfd79c0bcaba778eb83aa235ed67ef8cd76708be4f5bcd2e41e14a6165b49`。按各轮日志的 `load_path` 回溯，初始文件为 `models/molnextr_best.pth`（当前 SHA-256 前缀 `5990bc19aaaf`），依次经过 `molnextr_uspto54k_v2`、`molnextr_ip5m_mix`、`molnextr_synth_mix_v1`、`molnextr_synth_mix_v2`、`molnextr_multidomain_v1` 和五轮 wildcard 训练。哈希来自现存文件，历史加载路径来自日志。

以下比较使用第四、第五轮各自的末轮 checkpoint。逐行核对了样本索引与参考结构，分数采用 `evaluate_csv.py` 的标准化分子匹配规则。产物位于 `~/molsight_work/molsight_dense_v1/m5_e2e_gate/csv_swin_base_transformer_last_held*_molnextr_wildcard{4,5}_v1.json`。

| 留出集 | 第四轮 | 第五轮 | 新增命中 | 丢失命中 |
| --- | ---: | ---: | ---: | ---: |
| 小分子 | 218/400 | 228/400 | 14 | 4 |
| 多肽 | 225/400 | 229/400 | 8 | 4 |
| 环肽 | 104/203 | 107/203 | 5 | 2 |
| Markush | 127/400 | 140/400 | 14 | 1 |

独立的 `evaluate_end_to_end.py` 日志给出 M2S 60/103 → 62/103、IP5 Markush 385/878 → 384/878、USPTO Markush 42/74 → 42/74。该脚本的主匹配使用去掉 CXSMILES 扩展的参考结构，因此这些分数应与前节保留完整 Markush 标注的严格指标分别引用。留出集仍需要独立的训练重叠核查。

在官方 M2S 的同一批 103 张图上重跑第五轮 MolNexTR 末轮权重（SHA-256 前缀 `7349919320fd`）。逐图核对了样本 ID、图像 SHA-256 和完整参考 CXSMILES。与联合 MolSight 使用同一评分函数时，基础分子图命中为 MolNexTR 61/103、MolSight 30/103，完整标注精确匹配均为 0/103。MolNexTR 的 103 条输出均非空，97 条可解析，全部使用普通 SMILES，未输出 CXSMILES 扩展、ESMILES 或括号 R 基标记。逐图预测保存在 `output/m2s_markush_comparison_20261128/wildcard5_predictions.json`。第五轮的训练重叠尚待核查。

按参考 CXSMILES 中的 SRU 和可变位置分层，基础图结果如下。26 张 SRU 图里，18 张含一个重复组，6 张含两个，2 张含三个。

| M2S 标注 | 样本 | MolNexTR 第五轮 | 联合 MolSight |
| --- | ---: | ---: | ---: |
| SRU，无可变位置 | 18 | 13 | 4 |
| 可变位置，无 SRU | 21 | 10 | 5 |
| SRU 和可变位置 | 8 | 3 | 1 |
| 无这两类标注 | 56 | 35 | 20 |

把现有单重复组识别头（SHA-256 前缀 `4270ed509d91`）接到第五轮 MolNexTR，使用 `evaluate_repeat_perception.py` 复评 M2S。18 个可评分的单重复组中，重复范围与标签联合匹配 0/18，包含连接方式的精确匹配也是 0/18；77 张无重复组的图里误报 2 张。该评估沿用脚本自己的主图匹配规则，得到 62/103。逐图报告位于 `output/m2s_markush_comparison_20261128/wildcard5_repeat_head.json`。同一识别头此前与发布的 MolNexTR 联合评估时，合成留出集完整重复组匹配 107/382，真实 M2S 为 0/18。

对相同 18 张单重复组图做标签替换诊断。原识别头的标签字符串精确命中 0/18。将其替换为参考标签，同时保留预测括号范围、原子坐标和分子图，仅 1/18 能生成可解析的单重复组，范围匹配仍为 0/18。真实标签本身无法挽回当前组装结果，因此仅改善标签识别不足以解决这批样本；本实验尚未单独测量括号定位与原子图各自的误差。逐图结果位于 `output/m2s_markush_comparison_20261128/wildcard5_repeat_oracle.json`。

对诊断中的前 8 张图（ID 0、6、15、23、34、36、49、56）叠加预测范围进行目检。ID 34 有明确的方括号，预测框覆盖部分分子但偏离真实右括号。其余图中可见的是键内或基团旁的括号与下标，例如 ID 6 的 `(CH₂)ₑ` 和 ID 56 的 `(CH₂)q`；多张图的预测范围落在说明正文。训练渲染使用包围原子子图的成对方括号，当前定位头与组装方式缺少对这些行内标注的监督。叠加图存于 `output/m2s_markush_comparison_20261128/repeat_prediction_overlay.png`。

另外检查第五轮 MolNexTR 的逐原子输出和分子文件，103 张图中均未观察到可从预测原子符号直接恢复的数字 R 基（`R` 加数字），普通 SMILES 中也没有带数字同位素的通配原子。该检查只覆盖数字 R 基。

### v5 联合训练的 Markush 标签覆盖

逐行扫描 v5 已准入的 Arrow 训练文件。357,866 条 Markush 目标中，201,689 条是 CXSMILES，156,177 条是 ESMILES。64,891 条带 SRU 标记，其中 14,602 条来自真实 USPTO；76,998 条带 CXSMILES 可变位置标记，其中 7,469 条来自真实 USPTO。两类标记可在同一目标中出现。4,914 条目标含起止符的 token 序列超过 512。统计按序列标记计数，训练、验证和测试的逐来源结果位于 `output/m2s_markush_comparison_20261128/v5_markush_target_coverage.json`。现有语料已覆盖真实重复组和可变位置，联合权重在 M2S 上仍没有输出 CXSMILES。

MarkushGlyph 官方推理覆盖到第二个固定分片（ID 12–23，生成耗时约 194 秒）。这 12 张中，完整标注匹配为 MarkushGlyph 3/12、联合 MolSight 0/12，基础图为 4/12 和 1/12。前两个分片合计 24 张，完整匹配为 11/24 和 0/24，基础图为 13/24 和 5/24。其余 79 张尚未运行 MarkushGlyph。两份逐图配对报告为 `paired_shard00.json`、`paired_shard01.json`。

### MolNexTR 续训图像与 M2S 的重叠

沿第五轮训练谱系核对 9 份现存训练 CSV，共 1,397,215 行与 343,468 个不同图像路径。扫描完成，所有路径均可读取。与官方 M2S 的 103 张图按尺寸及解码后的 RGB 像素 SHA-256 比较，完全重复为 0。这个检查覆盖可追溯的续训输入；裁切、缩放或重绘的近重复以及原始 MolNexTR 的预训练数据仍待验证。逐清单行数与哈希位于 `output/m2s_markush_comparison_20261128/molnextr_image_overlap.json`。

### Markush 标注权重对照

从同一个 v5 权重起步，固定随机种子、训练顺序和预算，各执行 12 次更新（Markush 10 次，小分子 2 次）。逐步日志确认两组数据索引一致，训练计划差异仅为标注权重及对应代码哈希。以 512 像素和 512 token 在 24 张真实 USPTO 验证图上自由解码。样本来自不同数据组件，重复组、可变位置、两类同时出现各 8 张。初始、默认权重和三倍标注权重三组均为基础图 3/24、完整标注 0/24、CXSMILES 输出 0/24，其中正常终止分别为 16/24、20/24 和 21/24。短程加权未带来完整标注收益。逐图结果位于 `output/m2s_markush_comparison_20261128/annotation_weight_dev24.json`。

将同一对照延长到每组 128 步，训练上下文设为 2,048，编码器冻结。两组逐步采样一致，包含 27 次小分子和 101 次 Markush 更新。Markush 目标中有 63 条 CXSMILES、38 条 ESMILES，18 条带 SRU 标记。同一批 24 张真实 USPTO 图仍用 512 token 自由解码。默认组基础图 3/24、正常终止 17/24；三倍权重组基础图 4/24、正常终止 14/24。两组均没有生成 CXSMILES，完整标注均为 0/24。逐图产物为 `output/m2s_markush_comparison_20261128/annotation_weight128_dev24.json`。

在相同的 24 张 USPTO 验证图上，以参考基础 SMILES 初始化解码缓存，测试原始 v5 和 128 步三倍权重模型。只提供基础 SMILES 时，两者均未主动生成 CXSMILES 分隔符（0/24）。再提供分隔符后，原始 v5 与加权版本分别有 11/24 和 7/24 条可解析，完整标注仍均为 0/24。缓存预填充的首步 logits 与整段前向计算做了数值核对。这是使用参考前缀的诊断，不能作为图像独立识别成绩。逐图结果见 `output/m2s_markush_comparison_20261128/annotation_gold_prefix_dev24.json`。

在 MarkushGlyph 已完成的同一 24 张图上，加入第五轮 MolNexTR 复评。按相同图像哈希和标准评分，基础图匹配分别为 MarkushGlyph 13/24、MolNexTR 11/24、联合 MolSight 5/24；完整标注分别为 11/24、0/24、0/24。逐图比较见 `output/m2s_markush_comparison_20261128/paired_three_models_24.json`。第三个 12 图分片的生成进程收到 SIGTERM，未产出结果，后续拆成 4 图一组运行。

第三分片的三个 4 图子批次已全部生成。前三个固定分片共 36 张（ID 0–35），在逐图验证输入哈希后，MarkushGlyph、第五轮 MolNexTR、联合 MolSight 的基础图匹配分别为 21/36、16/36、9/36，完整标注分别为 18/36、0/36、0/36。MarkushGlyph 还有 67 张未评估。逐图产物为 `output/m2s_markush_comparison_20261128/paired_three_models_36.json`。

完成第四个固定分片后，同图对照覆盖 M2S 的前 48 张。MarkushGlyph、第五轮 MolNexTR、联合 MolSight 的基础图匹配分别为 27/48、23/48、11/48，完整标注分别为 23/48、0/48、0/48。MarkushGlyph 的 23 个完整命中包括仅含可变位置 5/13、仅含重复组 3/8、两类并存 0/1、其余 15/26。剩余 55 张尚未运行 MarkushGlyph。逐图和分层报告为 `output/m2s_markush_comparison_20261128/paired_three_models_48.json`。

第三组使用 `--markush-cxsmiles-only`，维持 128 步与三倍标注权重。27 次小分子更新与混合格式组使用相同图像和顺序；逐索引核查其余 101 次全部为 CXSMILES，其中 37 次带 SRU 标记。24 张 USPTO 验证图上，CXSMILES 单格式组基础图 4/24、终止 19/24、CXSMILES 输出 0/24、完整标注 0/24。混合格式三倍权重组为 4/24、14/24、0/24、0/24。训练格式限制提高了该批样本的终止数，未恢复完整标注。产物为 `output/m2s_markush_comparison_20261128/annotation_cx_only128_dev24.json`。

CXSMILES 单格式组从同一 v5 权重重训 768 步，维持三倍标注权重与冻结编码器。逐索引核实 607 次 Markush 更新全部使用 CXSMILES，其中 559 次来自合成图，48 次来自真实 USPTO，222 次目标带 SRU。另有 161 次小分子更新。同一 24 张真实 USPTO 验证图上，第 384 步与第 768 步的基础图均为 4/24，正常终止为 18/24 与 19/24，完整标注与 CXSMILES 输出均为 0/24。该实验的真实 Markush 更新只占 48/607，无法衡量提高真实样本比例的效果。逐图产物为 `output/m2s_markush_comparison_20261128/annotation_cx_only768_dev24.json`。

用 `--markush-source markushgrapher_real_uspto-mol-m-54k` 重做 768 步实验。607 次 Markush 更新均为真实图 CXSMILES，其中 512 次带 SRU；161 次小分子更新的索引和顺序与原组相同。原组的真实图比例是 48/607。24 张真实 USPTO 验证图上，仅真实图组在第 384、768 步的基础图为 2/24、1/24，原组均为 4/24；仅真实图组正常终止均为 19/24，两组完整标注和 CXSMILES 输出仍为 0/24。按来源筛选也改变了 SRU 标签比例，因此这组结果不能把退步单独归因于图像来源。逐图产物为 `output/m2s_markush_comparison_20261128/annotation_real_cx768_dev24.json`。

在同一批 24 张真实 USPTO 验证图上，用正确的历史 token 计算下一 token 损失。对照条件是在同一标注类别内循环置换图像，保留每条文本及其正确前缀。原始 v5、768 步混合来源组、768 步真实图组的标注段 token 准确率分别为 84.8%、85.3%、86.9%；置换图像后分别为 83.6%、84.0%、84.9%。同样置换使基础 SMILES token 准确率分别从 95.5%、95.5%、96.2% 降到 74.1%、73.9%、74.5%。三个权重在正确基础结构之后的 CXSMILES 分隔符首选命中均为 0/24。正常图像特征相较零特征显著降低损失，但同类别换图对标注段的影响远小于对基础段的影响。此诊断按 token 汇总，包含标注语法和结束符，不能当作结构级精度。逐图结果为 `output/m2s_markush_comparison_20261128/annotation_visual_ab_dev24.json`。

重复真实 USPTO 单格式实验的前 384 步，唯一计划差异为图像编码器学习率由 0 改为 `2e-6`。两组 384 步的样本索引和先后顺序完全一致。冻结组相对起点的 249 个浮点编码器状态张量均不变，更新组有 179 个变化。24 张验证图上，两组基础图均为 2/24，完整标注和 CXSMILES 输出均为 0/24；正常终止从冻结组的 19/24 降到更新组的 16/24。这只检验了小学习率、384 步的编码器联合训练。逐图产物为 `output/m2s_markush_comparison_20261128/annotation_real_cx_encoder384_dev24.json`。

核查确认空格分隔符在 v5 词表中（ID 103），模型的推理 logit 过滤器为空。在 24 张验证图的参考基础结构末端，未加约束的 logits 给出如下结果。原始 v5、768 步混合来源、768 步真实图、384 步更新编码器四组的分隔符 top-5 命中为 17/24、24/24、24/24、22/24，top-1 均为 0/24。原始 v5 的首选为点号 13 张、EOS 7 张、连字符 4 张。768 步真实图组对应为 12、7、5 张。分隔符的低排名来自模型打分，已经强制分隔符的实验也显示需要独立解决标注内容。逐图排名为 `output/m2s_markush_comparison_20261128/annotation_separator_rank_dev24.json`。

用官方 MolSight-Markush `49ac71907fb6` 作为真实 USPTO 单格式实验的起点，训练 768 步。与本地 v5 起点逐步核对了完全一致的训练样本索引；模型计划的差异为起始权重和解码器深度（官方 6 层、本地 12 层）。官方词表保留原 103 个 token，训练迁移新增 CXSMILES 空格 token。24 张同一开发图使用相同的 v5 数据预处理与 512 token 解码限制，官方起点用其原词表评估。官方起点、第 384 步、第 768 步均正常终止 24/24，标准评分下均可解析 0/24、基础图 0/24、完整标注 0/24；三个结果都有至少一条 ESMILES 分隔符输出。该数据处理和评分条件不替代官方基准。逐图结果为 `output/m2s_markush_comparison_20261128/annotation_official_real_cx768_dev24.json`。

核查这 24 张验证图的 Arrow 标志，全部使用原始图像，512 路径与上游示例同样执行裁白、等比例缩放、填白和灰度归一化。使用本地运行时的位置网格插值分别复评 512、768、1024 输入，固定 512 token 上限。官方初始权重的可解析数为 0、1、4；768 步权重为 0、4、1。两套权重在三个尺寸的基础图及完整标注均为 0/24。1024 输入时，768 步权重有 3 张未终止。高分辨率是本地运行时实验，超出上游示例的固定 512 设置。逐图报告为 `output/m2s_markush_comparison_20261128/annotation_official_preproc_dev24.json`。

用 `score_markush_shards.py` 合并第五个固定分片，覆盖官方 M2S 前 60 张。MarkushGlyph、第五轮 MolNexTR、联合 MolSight 的基础图分别为 36/60、30/60、14/60，完整标注分别为 31/60、0/60、0/60。MarkushGlyph 在仅可变位置为 6/14、仅重复组 4/10、两者并存 0/3。报告校验完整面板哈希与已覆盖图像哈希，列出其余 43 个未评估 ID。产物为 `output/m2s_markush_comparison_20261128/three_models_60_verified.json`。

复核了固定分片的 SHA-256、样本 ID 顺序与原始 Parquet 切片。第六分片完成后，官方 M2S 同图对照覆盖前 72 张。MarkushGlyph、第五轮 MolNexTR、联合 MolSight 的基础图匹配为 45/72、37/72、19/72，完整标注为 36/72、0/72、0/72。以公开 DS4SD 评分与 RDKit 2024.03.5 复评，这 72 张中 MarkushGlyph 为 40/72；两套本地模型各在全 103 张上为 0/103。两种评分的等价条件不同。逐图产物为 `three_models_72_verified.json`、`glyph_72_ds4sd_scores.json`、`wildcard5_ds4sd_scores.json`。MarkushGlyph 尚余 31 张。

第七分片完成后，官方 M2S 同图对照覆盖前 84 张。MarkushGlyph、第五轮 MolNexTR、联合 MolSight 的基础图为 56/84、46/84、21/84，完整标注为 44/84、0/84、0/84。DS4SD 复评同 84 张的 MarkushGlyph 完整匹配为 50/84。前 72 张中两套评分判定一致 66 张，分歧包括 ID 46、66 的双键立体标记缺失，公开评分配置忽略立体化学。本轮逐图产物为 `three_models_84_verified.json` 与 `glyph_84_ds4sd_scores.json`，尚余 19 张。

官方 M2S 103 张现已全部跑完，三个模型的样本 ID、参考结构与图像哈希逐图核对，缺失为 0。MarkushGlyph、第五轮 MolNexTR、联合 MolSight 的基础图命中分别为 73/103、61/103、30/103；严格完整标注为 59/103、0/103、0/103。MarkushGlyph 的严格完整命中按参考标注分层为仅重复组 8/18、仅可变位置 9/21、两类并存 2/8、其余 40/56。公开 DS4SD 复评给出 66/103、0/103、0/103。MarkushGlyph 的两套规则对 94/103 张判断一致。全量产物为 `three_models_103_verified.json`、`glyph_103_ds4sd_scores.json`、`wildcard5_ds4sd_scores.json`、`native_ds4sd_scores.json`。

对同一 103 张图，用模型输出的规范化基础图是否相同作为共识条件，不读取参考答案来决定是否保留。MarkushGlyph 与第五轮 MolNexTR 同意 58 张，其中基础图正确 56 张、完整标注正确 44 张；两者不同意的 45 张中，MarkushGlyph 仍有 15 张完整命中。因此要求两者一致可将该面板的完整标注精度从 59/103 提到 44/58，但会丢掉 15 个正确结果，也仍会接受 14 个不完整或错误结果。MarkushGlyph 与联合 MolSight 一致的 30 张中有 25 张完整正确。若事后从 MarkushGlyph 和 MolNexTR 选择正确的基础图，这两套预测的并集为 78/103，其中 Glyph 单独正确 17 张、MolNexTR 单独正确 5 张；这是使用参考答案计算的上界。逐图结果见 `output/m2s_markush_comparison_20261128/m2s_model_agreement.json`。

### MolNexTR 环肽候选的立体化学复评

复评官方合成数据分片 30、31 的 203 个环肽启发式候选（清单 SHA-256 前缀 `d7cbf9eac94e`）。与 96 步多肽适配训练清单的 3,542 行逐条核查，图像路径、文件字节哈希、规范化立体 SMILES 均无完全重叠。原始权重的历史预训练暴露未核实。

固定 384 输入与 512 token，两组逐图对齐。第五轮 MolNexTR `7349919320fd` 的不计立体化学基础图 107/203、立体结构精确匹配 20/203；多肽适配权重 `150ea6f10898` 为 2/203、1/203。沿用各检查点原生图像尺寸和预算时，适配权重两项均为 0/203。

用当前 peptidecore 单体库做整分子回组验证，203 张中有 7 张可确认包含至少两个已注册肽单体与位于原子环内的单体间连接。其余样本有未识别片段、无法解析的结构或搜索预算不足，不能按这项核查确认环肽。在这 7 张上，384/512 对照的基础图为 4/7 和 0/7，两个检查点的立体结构匹配均为 0/7。该小分层是可核验下限，不能代表通用环肽准确率。逐图分数和回组证据位于 `output/real_peptide_spatial_review_20261128/molnextr_heldcyclic_384_512.json` 与 `molnextr_heldcyclic_audit.json`。

对第五轮 MolNexTR 在 384/512 条件下的 87 条基础图正确、严格结构错误的输出做原子映射诊断。全部找到不计立体化学和同位素的同构映射，最多保留 4,096 个映射且没有发生截断。按标注差异最少的映射核对，83 张缺失手性中心标记（共 364 个），8 张缺失同位素或数字通配标记，1 张多出双键立体标记，类别可以重叠。在已核验的环肽子集中，4 条基础图命中全部缺失手性标记（共 25 个），未观察到已标手性中心翻转。诊断基于输出 SMILES 的可解析标记，不直接归因于原始视觉楔键预测或后处理。逐图结果为 `output/real_peptide_spatial_review_20261128/molnextr_heldcyclic_identity_errors.json`。

对已核验环肽中四张基础图命中的原图（ID 143、153、156、184），按原评估批次重放并核对输出 SMILES 相同。原图目检均有实楔或虚楔。参考 SMILES 分别指定 6、8、6、5 个手性中心，原数据边标签与 MolNexTR 原始边预测均没有方向键类别，预测 Molfile 和 SMILES 也均无已分配手性中心。遗漏已经出现在原始边预测，且这几张源图的边监督没有保留可见楔键。用现有像素楔键检测器在回投的预测坐标上尝试保守重判，四张均无满足门槛的修改，因此仍为严格匹配 0/4。这一结果只覆盖预测坐标下的现有阈值。逐图产物为 `molnextr_heldcyclic_wedge_trace.json` 和 `molnextr_heldcyclic_pixel_wedges.json`。

96 步多肽微调原清单的 3,542 张中，330 张参考 SMILES 有手性标记但没有方向键标签，且清单无 `bond_direction_known` 字段。现有 MolScribe 训练代码支持显式未知方向，对普通单键、实楔、虚楔三类概率求和，仍监督单键存在。以相同第五轮 checkpoint、输入和 96 步设置重跑两组，训练 CSV 唯一差异是这 330 行的方向标记。在 24 张合成验证图的 681 条楔键上，使用正确前缀与坐标的诊断中，两组在 384 和 768 都未预测任何方向键；目标类别平均概率在 384 均约 0.000010，768 均约 0.000034。7 张已核验环肽的 384/512 自由解码，两组均为可解析 0/7、基础图 0/7、严格匹配 0/7。这个预算下，纠正缺失方向的监督不足以恢复手性。结果为 `output/real_peptide_spatial_review_20261128/molnextr_direction_loss_teacher.json` 和 `molnextr_cyclic_direction_loss.json`。

将现有独立像素楔键头 `4bbe8560b6f8` 接到原第五轮 MolNexTR 预测坐标，使用训练时保存的 0.8586 阈值。归档的合成留出集参考坐标检查中，实楔和虚楔正确分类合计 425/681；普通单键误报 34/3,291。转到 7 张已核验的环肽原图，头提出 123 条方向键，基础图全部保持，严格结构仍为 0/7。在原模型基础图正确的四张中，25 个参考手性中心恢复正确 6 个、方向不符 6 个、未分配 13 个。另以未分配手性中心及唯一候选限制，提出键数降为 10 条，恢复正确 4 个、方向不符 4 个、未分配 17 个，严格仍为 0/7。合成参考坐标和真实预测坐标结果同时受域差与坐标影响，该实验不能分离两者。逐图报告为 `molnextr_verified_raster_wedges.jsonl` 与 `molnextr_verified_raster_wedges_gated.jsonl`。

像素楔键头已在评分时平均正反端点顺序的 logits，并对反向结果交换两个方向类别。128 组输入的端点交换检查逐项相等。用相同训练、校准、验证结构与 12 个 epoch 重训，训练集中每隔一张图对参考端点加入固定种子的坐标扰动（标准差为一个量化间距，截断在两倍间距）。在合成留出集，方向正确由 425/681 降为 189/681，普通单键误报由 34/3,291 降为 3/3,291。在相同的 7 张核验环肽上，候选方向键由 123 降为 15，两组都保持基础图，严格仍为 0/7。这一扰动和校准组合未实现严格结果收益。产物为 `wedge_jitter_calibration.json` 和 `molnextr_verified_raster_wedges_jitter.jsonl`。

### Wildcard 续训的肽主链子集

按行号和原始 SMILES 将第四、第五轮的预测与 `official_heldout` CSV 配对。用三个连续 α-氨基酸骨架单元筛选参考结构，SMARTS 为 `[NX3,NX4+]-[CX4]-[CX3](=[OX1])-[NX3,NX4+]-[CX4]-[CX3](=[OX1])-[NX3,NX4+]-[CX4]-[CX3](=[OX1])`。比较前去除原子映射号，保留同位素和电荷。图匹配移除立体标记，完整匹配保留立体标记。该筛选只度量所给骨架，不能覆盖所有非天然主链，也不能单独验证环闭合。

| 原留出集 | 骨架命中 | 第四轮图匹配 | 第五轮图匹配 | 第四轮完整匹配 | 第五轮完整匹配 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 小分子 | 7/400 | 7/7 | 7/7 | 1/7 | 1/7 |
| 多肽 | 60/400 | 45/60 | 44/60 | 1/60 | 0/60 |
| 环肽候选 | 84/203 | 55/84 | 57/84 | 1/84 | 1/84 |

第五轮在整个多肽留出集的标准化得分提升 4 例。上述主链子集的图匹配减少 1 例，完整匹配减少 1 例。后续肽训练按主链及环闭合复核留出集，并以完整异构结构匹配评估立体识别。

复算入口为 `training/molsight_runtime/score_legacy_structure_panel.py --panel <reference.csv> --predictions <evaluate_csv.json>`。JSON 输出记录两个输入文件的 SHA-256、RDKit 版本及各子集的分母、可解析数、图匹配数和立体匹配数。

可加 `--cyclic-audit output/real_peptide_spatial_review_20261128/molnextr_heldcyclic_audit.json`。该模式需要安装 `peptidecore`。评分器按行重建审计中的 HELM，核对完整异构结构，并确认至少两个肽残基及至少一个落在环上的残基间连接。该审计只确认可用现有单体库重建的样本，未确认的候选不作为阴性。

### Wildcard 第五轮的方向键覆盖

启动日志 `molnextr_wildcard5_v1/train_261128-1357.log` 指向 `uspto54k_molscribe/train_wildcard5.csv`。现存训练表 SHA-256 前缀为 `a6c4da62d2c6`。扫描全部 216,426 行的 6,690,209 条边，边类型只有普通单键、双键、三键和芳香键，实楔和虚楔标签均为零。训练表中有 45,979 行的参考 SMILES 指定了四面体手性，其中 5,610 行还命中上述肽主链筛选。验证表的 1,098 行中有 122 行指定四面体手性，方向键标签同样为零。203 张环肽候选的原始边标签也没有方向键。

这一结果将问题定位到第五轮实际读取的全量清单。未知方向的边可以继续监督键存在，但恢复方向类别需要带有可验证方向键的图像监督。该清单核查不推断早期 checkpoint 或更上游语料的方向键覆盖。

### 方向键类别加权试验

在 MolScribe 本地训练仓库提交 `12eec47`，加入 `--wedge_weight`，默认 1。该参数只放大有明确标签的实楔和虚楔的交叉熵权重。未知方向的单键继续按普通单键与两种楔键的合计概率计算，梯度检查覆盖两条路径。

从第五轮 MolNexTR 的同一权重出发，用含 1,771 张带方向键标签的 3,542 行微调表训练 96 步，比较权重 1 和 32。两组均以 384 像素和 512 token 对 7 张已核验环肽自由解码。权重 1 为可解析 0/7、基础图 0/7、完整结构 0/7，权重 32 为 1/7、1/7、0/7。完整结构无改善，基础图仍低于未微调的第五轮基线 4/7。逐图输出和 checkpoint 哈希见 `output/real_peptide_spatial_review_20261128/molnextr_cyclic_wedge_weight.json`。

### 冻结主干的楔键试验

从第五轮 MolNexTR `7349919320fd` 出发，冻结图像编码器、坐标解码器、边特征投影和其他五类边的分类参数。384 像素输入下，用同一张 3,542 行微调表跑 256 步，只更新实楔与虚楔的最终分类权重及偏置，方向权重为 8，AdamW 学习率为 0.0003，权重衰减为零。保存前验证其余分类器行逐项相等。

在 384 像素、512 token 的同图复跑中，新权重 `4cd608a67cb0` 与基线的 7 条预测 SMILES 完全一致，均为可解析 6/7、图结构 4/7、完整立体 0/7。两者的原始输出均未报出任何实楔或虚楔。此次试验保住了基线图结构，所测试的冻结特征与训练预算没有恢复立体预测。逐图记录见 `output/real_peptide_spatial_review_20261128/molnextr_cyclic_frozen_wedges.json`。

### USPTO-OCSR-5719 的续训重叠核查

固定 EdisonScientific 公布的自包含评测 Parquet，SHA-256 前缀为 `b24e61e4e49c`。按此前 M2S 核查登记的哈希验证第五轮 MolNexTR 谱系中的 9 份续训清单。343,468 个独立图像路径均可读取，按图像尺寸和解码后的 RGB 像素逐一比较，与公开评测图完全相同的样本为零。206,853 个不同训练 SMILES 字符串中，有 1 个与评测参考的 RDKit 完整异构结构相同，评测 ID 为 `US07314941-20080101-C00013`。这项核查未覆盖缩放、裁切等图像近重复和原始预训练记录。逐项结果见 `output/uspto5719_comparison_20261128/training_overlap.json`。

### USPTO-OCSR-5719 的 MolNexTR 全量基线

第五轮 MolNexTR `7349919320fd` 用原生图像预处理和 512 token 自由解码。全部 5,719 条预测的样本 ID、参考 SMILES 和图像 SHA-256 与冻结 Parquet 一致。对输出应用 Glyph 官方 light 后处理和评分器，全分母下完整立体结构为 3,956/5,719（69.17%），保留四面体手性为 3,967/5,719（69.37%），仅连接图为 4,917/5,719（85.98%）。8 条不可评分参考保留在分母。结果在 `output/uspto5719_comparison_20261128/molnextr_report.json`，两模型配对计数由 `training/molsight_runtime/score_uspto5719.py` 生成。

在第五轮的 5,719 条预测中，连接图正确但完整结构错误的 961 条均可对齐原子图。对每张图在最多 4,096 个同构映射中取标注差异最小的映射，2 张触及上限。950 张缺失四面体手性，共漏 2,187 个中心，未见新增或相反的中心标签。其余 11 张存在双键立体标签差异，其中 11 张有额外标签，1 张还出现方向变化。另有 477 张可解析但连接图错误、317 张输出不可解析、8 张参考不可评分。逐图结果见 `output/uspto5719_comparison_20261128/molnextr_stereo_errors.json`。这项分析基于最终 SMILES，不能直接区分视觉编码、边预测和后处理的责任。

上述 950 张缺失四面体手性的样本均有可读取的公开参考 Molfile，且每份参考 Molfile 至少有一条方向键。按 V2000 的 1 与 6 类记录合计 2,272 条实楔或虚楔。该统计核验了相应参考结构确实含方向标注，仍需逐图核对这些标注与可见笔画的对应。逐图计数见 `output/uspto5719_comparison_20261128/molnextr_missing_center_reference_wedges.json`。

现有真实 USPTO 补标分片 `real_uspto_complete/data.parquet`（SHA-256 前缀 `5ba6078a6fa3`）包含 301,711 行，其中 84,835 行共有 264,478 条方向键。样本图 ID 和专利文档 ID 与 USPTO-5719 均无直接交集。带方向键的行没有图像坐标或已验证姿态字段，现有抽检用原始 Molfile 坐标重放方向后，300 行中有 258 行完整结构一致。这批数据可用于候选训练集。对依赖图像坐标的训练入口，还需验证 Molfile 坐标到图像像素的对应，保留独立图像与结构去重。逐项统计见 `output/uspto5719_comparison_20261128/real_uspto_training_shard_audit.json`。

用固定种子从带方向键的真实 USPTO 分片抽取 64 张图。配准只使用普通单键中段到图像墨迹的距离，实楔和虚楔留作验证。由墨迹边界初始化后，逐级缩小平移与缩放搜索，普通单键采样点的图级中位残差从全范围 Powell 优化的 6.26 像素降至 0.57 像素。在留出的 240 条方向键上，笔画检测与 Molfile 一致 123 条，未判定 113 条，不一致 4 条。64 张中有 29 张的所有方向键均一致，原方法为 13 张。该抽样只验证配准可行性，未逐原子标注位置，也未将结果纳入训练。脚本和逐图结果为 `output/uspto5719_comparison_20261128/probe_real_uspto_pose_local.py` 与 `real_uspto_pose_probe_local.json`。

### USPTO-OCSR-5719 同图对照

使用 OCSRGlyph 官方检查点 `6f966e0ea5bf`（发布版本 `da0d049fa56e`）在同一冻结 Parquet 上以 FP32、贪心解码、官方 light 后处理完成复跑。三项分数均与官方发布一致。两组逐图 ID 与参考标签一致，MolNexTR 图像字节哈希也与 Parquet 对齐。全量结果如下。

| 模型 | 完整立体结构 | 保留四面体手性 | 仅连接图 |
| --- | ---: | ---: | ---: |
| MolNexTR 第五轮 | 3,956/5,719 | 3,967/5,719 | 4,917/5,719 |
| OCSRGlyph 官方 | 5,362/5,719 | 5,372/5,719 | 5,499/5,719 |

完整立体结构两组均对 3,927 张，仅 MolNexTR 对 29 张，仅 OCSRGlyph 对 1,435 张，均错 328 张。对参考 SMILES 明确指定四面体手性的 1,154 张，完整匹配分别为 0/1,154 和 967/1,154。配对报告见 `output/uspto5719_comparison_20261128/paired_report.json`。

抽取手性缺失组 16 张和完整匹配的无指定四面体手性对照 16 张，按原批次重放第五轮模型，核对每张图的哈希和预测 SMILES 均与全量结果一致。两组原始边预测均无实楔或虚楔，组装后 Molfile 也无已分配手性中心。这 16 张缺失样本的方向键在边预测阶段已经没有报出。逐图记录见 `output/uspto5719_comparison_20261128/molnextr_raw_wedge_replay.json`。

### 真实专利图楔键监督对照

从 4,096 张候选图导出 704 张，合计 1,773 条方向键。两组都从第五轮 MolNexTR `7349919320fd` 出发，使用同样的 704 张真实图和 704 张 replay 图，以 384 像素训练 384 步。已逐行核对两组训练表，仅真实图的实楔和虚楔标签不同。对照组将这些键视为方向未知。两组均使用方向类别权重 8。两份训练表与 7 张核验环肽的去立体分子图没有完全重叠，USPTO-5719 的同图评测子集按参考标签及固定 ID 哈希分层。

| 留出子集 | 对照图结构 | 方向监督图结构 | 对照完整立体 | 方向监督完整立体 |
| --- | ---: | ---: | ---: | ---: |
| USPTO 指定四面体手性 | 128/160 | 114/160 | 0/160 | 76/160 |
| USPTO 其余可评分参考 | 140/160 | 136/160 | 139/160 | 135/160 |
| 已核验环肽 | 5/7 | 4/7 | 0/7 | 3/7 |

带方向监督的检查点 `7abead629150` 在 137 张有四面体手性的 USPTO 图及 7 张核验环肽上报出楔键，对照组均为零。严格匹配改善，多个子集的图结构匹配降低。本次规模不足以评估 Markush 保持情况或整体 SOTA。训练表、逐图预测、检查点和报告在 `output/uspto5719_comparison_20261128/wedge-supervision.c9BSQF`。

另用第五轮 MolNexTR 作为连接图基线。只有新检查点的连接图严格相等，且其结果保留基线中已有的立体标记时，才采用新预测。同一子集上，三组图匹配固定为 130/160、141/160 和 4/7。完整立体匹配在四面体手性图上由 0/160 升到 73/160，其他 USPTO 图维持 140/160，核验环肽由 0/7 升到 2/7。规则不读取参考结构，代价是两次模型推理。逐图结果为该试验目录下的 `graph_agreement_merge.json`。

单次编码和坐标解码的移植试验，将 `7abead629150` 的边预测头直接接到第五轮主干。仅当第五轮判为普通单键时，允许新头提供实楔或虚楔类型。327 张配对图上未得到任何方向键，四面体手性图和环肽的完整匹配仍为 0。直接移植不能复现联合微调的收益。逐组结果见 `wedge-supervision.c9BSQF/head_transplant/report.json`。

随后固定第五轮图像编码器和坐标解码器，以联合微调的边预测头作为初值，在同一混合训练表上仅训练边预测头 384 步。推理仍复用同一组坐标特征，原模型决定连接图，新头只可给已有普通单键加方向。四面体手性图完整匹配 95/160，核验环肽 3/7，其余 USPTO 图仍为 140/160。三组图匹配数保持 130/160、4/7、141/160。逐图比较仍出现 3 条最终图差异，均不影响上述匹配数，加上图一致性回退后完整匹配数也不变。此结果仅覆盖 327 张分层图，推理代码为实验原型。逐组结果见 `wedge-supervision.c9BSQF/frozen_realign/report.json`。

单次解码入口在本地 MolScribe 仓库提交 `607f093`。可选边预测头权重与原模型分别加载，只对候选发生变化的图重组一次分子，检查分子图、已有立体标记、CXSMILES 标注和通配原子。按相同批次重跑无边预测头的基线后，327 张的最终连接图逐一一致。四面体手性图和核验环肽分别仍为 95/160、3/7。

联合微调模型和双推理合并方案已完成 USPTO-5719 全量评测。未经合并的联合微调模型完整结构为 4,454/5,719（77.88%），仅连接图为 4,744/5,719（82.95%）。双推理合并分别达到 4,530/5,719（79.21%）、4,917/5,719（85.98%）。在官方 M2S 的 103 张图上，未加保护的联合微调模型基础图从 61/103 降至 54/103，完整 Markush 仍为 0/103。单次解码全量分数另行评测。

带单次解码边预测头的第五轮 MolNexTR 在 M2S 的 103 张图上与第五轮的预测逐条相同，基础图仍为 61/103，完整 Markush 仍为 0/103。评测核对逐图 ID、参考标签和输入哈希。报告见 `wedge-supervision.c9BSQF/single_pass/m2s_retention.json`。

进一步将额外边预测头的评分从所有原子对收窄到原模型判定的普通单键，依然对正反端点做对称化。327 张分层图的预测 JSONL 与稠密边预测头逐字节相同。单线程 CPU 合成链上，原子数为 32、64、128 时，额外边预测头的中位耗时分别从 1.48、8.40、34.97 毫秒降为 0.23、0.36、0.68 毫秒。此为部件微基准，全流程吞吐未测。

单次解码的稠密边预测头完成 USPTO-5719 全量复跑。完整结构 4,670/5,719（81.66%），保留四面体手性 4,682/5,719（81.87%），连接图 4,917/5,719（85.98%）。原模型与新方案的 ID、参考和图像 SHA-256 全部相同。1,080 条输出 SMILES 发生变化，且所有输出的去立体分子图逐条一致。官方 OCSRGlyph 完整结构仍为 5,362/5,719。结果见 `wedge-supervision.c9BSQF/single_pass/uspto5719_paired_report.json` 与 `uspto5719_graph_preservation.json`。

用于部署验证的新权重包 SHA-256 前缀为 `20c52354cdb0`，大小约 523 KiB，并绑定第五轮 MolNexTR 权重文件。打包逐项验证冻结的编码器和坐标解码器张量，加载器已实测拒绝不匹配的主干。在 RTX 4070 Ti SUPER 上以批大小 16 对 32 张图进行预热和交错计时，原模型与稀疏边预测头版本各测四次，中位耗时分别为 79.87 和 76.65 毫秒/图。两组测量区间重叠，本次只能确认没有观测到明显延迟增加，不能据此推断加速。计时见 `wedge-supervision.c9BSQF/single_pass/latency.json`。

仓库内 MolNexTR 运行时支持可选的绑定权重包。默认识别器可用 `STRUCTURE_RECOGNITION_STEREO_HEAD` 指定，或通过 `StructureRecognizer(stereo_head_path=...)` 显式传入。加载时校验主干权重哈希，基础图解码路径可用，Markush 和 MoE 路径维持原配置。以本地原生运行时和 CUDA 对 16 张有四面体手性的图做对照，完整结构由 0/16 提至 9/16，16 条连接图逐一一致。报告见 `wedge-supervision.c9BSQF/single_pass/native_runtime_smoke.json`。该结果为本地验证，未切换生产服务。

使用修订后的 `Dockerfile.harness` 构建独立镜像 `biocheminsight-harness:peptide-fixed-index`。无网络容器通过含 D-丙氨酸环肽的组装、SVG 绘制和分解往返。使用一张 GPU 的无网络容器对另一张环肽完成绘制，布局报告记录 15 层搜索在 CUDA 上执行。

带绑定权重包的稀疏边预测头完成 USPTO-5719 全量复跑，5,719 条预测与稠密版本逐字节一致，配对评分报告也逐字节一致。结果见 `wedge-supervision.c9BSQF/single_pass_sparse/uspto5719_paired_report.json`。

在同一批 USPTO-5719 图像上，立体键增强版 MolNexTR 与 OCSRGlyph 的完整结构有 4,621 张同时正确，49 张仅 MolNexTR 正确，741 张仅 OCSRGlyph 正确，308 张均未命中。若事先知道每张图的正确输出，合并两者最多可达到 5,411/5,719（94.61%），比单用 OCSRGlyph 多 49 张。其中有 167 张共同错误的参考分子标注了四面体立体化学。配对汇总见 `output/uspto5719_comparison_20261128/stereo_head_vs_ocsrglyph_report.json`，分层及逐图结果见同目录的 `stereo_head_vs_ocsrglyph_paired.json`。

在 308 张共同失误图中，74 张的去立体图在两侧都正确，48 张只有一侧正确，186 张两侧均未命中。最后一组有 8 张参考无法解析。其余 178 张中，59 张两侧均可解析且原子数正确，其中 57 张两侧的元素计数也与参考一致。另有 28 张两侧的原子数均偏少，18 张均偏多。元素计数一致仍可能存在元素位置、电荷、显式氢或键的错误，需靠图对齐定位。逐图计数见 `output/uspto5719_comparison_20261128/shared_graph_error_atom_counts.json`。

另取 3 张人工复核的真实专利环肽，以及 8 张在原数据和当前目录均标为测试集的真实候选。先检查新边预测头的混合训练表，7 张候选与其去立体分子图完全重叠，逐一剔除，11 张均无图像字节重叠。剩余 4 张的预测在开启边预测头前后完全相同，连接图和完整结构均为 0/4。3 张人工复核图来自同一专利，历史训练家族独立性尚未建立。这次诊断把剩余难点指向真实专利环肽的连接图识别；单键方向补全无法修复漏识别的连接图。逐图结果见 `wedge-supervision.c9BSQF/single_pass/real_ring_evaluation.json`。

对剩余 4 张图将解码预算由 512 增至 1,024 token，并对比 384、512、768 像素输入。三种输入分别得到 1、0、2 张可解析输出，连接图和完整结构均为 0/4。该组没有观察到增大解码预算或输入尺寸带来的结构恢复。逐图记录为 `wedge-supervision.c9BSQF/single_pass/real_ring_resolution.json`。

官方 OCSRGlyph 同样在剩余 4 张真实环肽诊断图上运行。三张 148–150 个原子的人工复核图均未得到可解析产物，一张 74 原子的候选输出 65 个原子的分子。总体可解析 1/4，连接图及完整结构均为 0/4。此次比较与第五轮 MolNexTR 使用同一批图，样本范围和家族独立性限制相同。逐图输出见 `wedge-supervision.c9BSQF/single_pass/real_ring_ocsrglyph_comparison.json`。

对真实 USPTO 分片按单分子、40–180 个原子、至少 5 个连通肽样主链氮和至少 3 条环内酰胺键筛得 620 张候选。按原始文件名、专利号和去立体分子图核对已知 9 份 MolNexTR 续训表及本轮混合训练表，剔除 324 张连接图重叠的候选，余 296 张、56 个专利号。固定排序后，从不同专利选出 16 张图和分子图均不重复的待复核图；余 271 张可供训练数据复核，排除对应专利、在这些专利出现的分子图及保留图片哈希。该分割只做已知清单和同一专利的去重，尚未核验同族专利、相似分子或历史预训练，也未将候选图作为人工金标。清单见 `wedge-supervision.c9BSQF/single_pass/real_ring_review_split.json`。

271 张训练复核候选按严格楔键和配准规则仅导出 12 张。对 195 张配准未通过的候选增加直角旋转搜索，没有增加通过数量。为提取连接图监督，拟合时留出每五条普通单键中的一条，拟合与留出键的平均像素误差均需不超过 0.5 像素。无法判定的楔键保留为未知方向，有反向证据的样本仍拒绝。这一规则导出 53 个不同连接图，含严格版本的 12 张图，保留 276 条方向已核验的键。原 512 张抽样的严格导出 CSV 逐字节一致。训练产物见 `wedge-supervision.c9BSQF/single_pass/real_ring_topology_train.csv`。

16 张保留图的源 Molfile 均与原参考 SMILES 一致。严格图像核查通过 0 张，留出普通单键的配准规则通过 1 张。其余图仍需按图像复核才能作为验收金标。53 张训练图尚未用于续训。

### 真实环肽连接图续训对照

三组均从带真实楔键监督的联合微调权重 `7abead629150` 出发，训练 512 步，使用同一份 1,408 行 replay。每组另加 53 张图各重复 8 次，分别为既有大环肽图、按规模匹配的真实非环肽图、通过图像配准的真实环肽图。既有大环肽对照的原子数中位数为 153，真实环肽为 57；第二组 53 对原子数差的中位数为 0，最大为 6。评测用同一张 343 图清单。

| 子集 | 既有环肽对照图结构 / 完整 | 规模匹配对照图结构 / 完整 | 真实环肽组图结构 / 完整 |
| --- | ---: | ---: | ---: |
| USPTO 指定四面体手性，160 张 | 112 / 77 | 114 / 79 | 119 / 83 |
| USPTO 其余参考，160 张 | 138 / 137 | 136 / 135 | 137 / 136 |
| 已核验的合成环肽，7 张 | 4 / 2 | 3 / 2 | 3 / 1 |
| 待复核真实环肽，16 张 | 0 / 0 | 0 / 0 | 0 / 0 |

真实环肽组权重 `96660bedd43a` 没有在环肽子集上观察到连接图收益。待复核真实图以 768 像素、1,024 token 解码；三组分别得到 10、9、8 条可解析预测。本实验只覆盖当前 53 张新增真实图和单个训练种子，不能推断更大数据量的效果。产物见 `output/uspto5719_comparison_20261128/ring-topology.9C63rj`。

### 重叠图块原子定位

在 7 个专利的 12 张已配准真实环肽诊断图上，从 768 像素全图预测出发，将四个有重叠的图块放大并合并新原子峰。752 个参考位置中，按原有一对一距离匹配，命中由 706 增至 735；未匹配预测增加由 6 到 9，连接图命中由 4/12 到 5/12，没有丢失原命中。图块模块复现了原实验的逐图结果。这批图来自数据准入池，该结果只作诊断。逐图报告为 `wedge-supervision.c9BSQF/single_pass/real_ring_tile_module_replay.json`。

唯一通过配准的保留图上，全图和图块两种方法均定位 43/43 个原子，均未组装出有效分子。供给配准参考位置后，43 个元素、46 条键、4 条楔键均正确；原子 8 的氢数多预测了一个，组装触发碳五价错误。这一病例的图像定位已足够，原子状态仍需验证。逐项结果见 `real_ring_tile_holdout_oracle.json` 和 `real_ring_tile_holdout_atom_states.json`。

当图组装因化学价态失败、且预测图只有一个非芳香中性无自由基的碳带五价和正的预测氢数时，尝试将该碳的氢数减一，保留预测的原子、键和立体方向，再运行严格组装。通过配准的真实保留图用纯图像推理原本无法组装，回退后得到与参考一致的完整立体结构，未使用参考坐标或结构。53 张训练复核图上的复跑均未触发此回退，连接图匹配保持 12/53，完整匹配 1/53。当前只证明了一张保留图获益，尚未部署。结果见 `wedge-supervision.c9BSQF/single_pass/carbon_hydrogen_holdout.json` 和 `carbon_hydrogen_train_53.json`。

Harness 的可选回退已通过 JSONL worker 验证。未启用时，可解析的自回归结果连接图正确、完整立体错误。开启后，三种原始图像分辨率均未严格组装，唯一的修复候选与自回归连接图一致，worker 选用图像分支并返回完整正确的立体结构，`chemical_repair_applied=true`。另外 4 张小分子和 2 张 M2S 对照的分支和 SMILES 逐条一致。按标准 Dockerfile 构建的 `biocheminsight-harness:peptide-carbon-recovery` 在无网络、只挂载模型与输入图片的容器中复现了回退结果，未改动生产服务。逐图记录见 `wedge-supervision.c9BSQF/single_pass/worker_carbon_container.jsonl`。

### M2S 标注失分分解

在 103 张同图样本中，只检查基础图正确而完整标注错误的输出，并逐份核验输入预测文件哈希。四类诊断可以重叠，原子标签和 SGroup 比较标注多重集，位置变化只比较每个记录的候选位点数，不验证其落点。

| 模型 | 基础图对且完整错 | 标注无法解析 | 原子标签差异 | 重复标签或连接模式差异 | 位置候选数差异 | 去标注立体图差异 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MolSight 联合 | 30 | 13 | 14 | 5 | 4 | 1 |
| MolNexTR 第五轮 | 61 | 0 | 58 | 16 | 13 | 3 |
| MarkushGlyph | 14 | 0 | 1 | 2 | 1 | 4 |

MarkushGlyph 还有 6 张图在这些检查项上均一致，完整评分仍失败，需逐图检查标注落点或成员范围。逐图结果见 `output/m2s_markush_comparison_20261128/annotation_failure_audit.json`。

对 MarkushGlyph 的 6 张同清单但不完全匹配的结果枚举连接图同构映射，最多检查 192 个映射，无截断。四张的重复组成员或跨组键位置错误，一张的位置变化锚点或候选位点错误。第六张在这些落点上匹配；保留 R 基区分时，预测额外指定了一个由不同 R 基形成的四面体中心，删除立体标记后严格结构相等。逐图结果见 `output/m2s_markush_comparison_20261128/matching_inventory_location_audit.json`。

### 本地 Markush 训练清单的重复组覆盖

本地 Glyph v4 清单 `5053ccb502f6` 的 46,648 条目标中，38,765 条含重复组标记，19,615 条含位置变化，11,732 条同时含两种标记。清单中没有只含原子标签而无这两类标记的目标。M2S 中 103 张有 26 张含 SRU。固定抽取 v4 的 512 条带重复标记目标后，492 条成功解析出 SRU，20 条解析失败。744 个可解析 SRU 中有 478 个的声明跨组键与分子图边界集合完全一致。该检查描述训练标签的边界覆盖，不把所有不一致都判为无效，也不验证图像上的重复括号。

已另存 1,024 条训练候选，包括 256 条重复组目标和 768 条仅包含位置变化的无重复组目标。重复组样本要求声明跨组键等于图边界。选取时剔除与 M2S 基础图、图像字节或同尺寸 RGB 像素完全相同的记录，并去除子集内部的基础图及字节重复。产物 SHA-256 前缀 `2c7667c7ac0f`。该子集未覆盖仅原子标签的结构，尚未用于训练。报告见 `output/m2s_markush_comparison_20261128/glyph_v4_boundary_balanced_train_report.json`。

官方 Glyph 训练索引 `86f8e17d75699` 有 263,158 条记录。按训练目标的 `<r>`、位置变化和 `Sg:n` 标记分组，仅有原子标签的记录中，MG1 合成数据占 57,517 条，MolParser 占 34,156 条，USPTO-MOL-M 为零。这些数字按索引行计数，包含重复来源 ID。MG1 原始图像可从本地 Arrow 分片按来源 ID 找回。MolParser 在本地仅核验了索引，尚未核验对应图像。

从 MG1 取回 384 组仅含原子标签的训练图像和目标。原子标签来自冻结索引，图像来自原始 Arrow 分片。排除索引或分片中重复的来源 ID 后，有 38,618 个可唯一关联的候选。固定排序抽取，排除与 M2S 或子集内其他记录基础图、图像字节或 RGB 像素完全相同的条目。该子集包含合成页面，尚未用于训练。清单 SHA-256 前缀 `d5b60744ae99`，报告见 `output/m2s_markush_comparison_20261128/atomic_verified/glyph_atomic_label_train_report.json`。

两个子集联合核对后保留全部 1,408 条。核对范围包括来源 ID、标准化基础图、图像字节和 RGB 像素，并再次与 103 张 M2S 图比较。联合清单 SHA-256 前缀 `cb50125a64c4`。128 步试训配置已通过 Glyph 的配置和清单加载检查，初始权重使用官方 MarkushGlyph 适配器 `2879b0380c26` 与 Qwen3.5-2B-Base `b1485b2fa6df`。该配置用于观察继续训练的整体表现。由于新增样本来自 MG1，单次试训无法单独量化原子标签覆盖带来的收益。配置见 `output/m2s_markush_comparison_20261128/glyph_markush_balanced_pilot.yaml`。

为比较原子标签样本的训练价值，另从同一 MG1 索引与图像分片取回含 R 标签及位置变化或重复组的对照样本。排除来源 ID 歧义，以及与 M2S、试训样本或对照组内其他记录完全相同的基础图、图像字节和 RGB 像素。对照清单 `b9898bb29670` 仅替换 374 条 MG1 训练记录，保留 1,002 条其他训练记录及同一批 32 条验证记录，沿用同一初始权重、种子和 128 步配置。两组仍可能存在结构复杂度差异。对照已排在试训评估之后。

M2S 中有 56 张目标符合训练清单的仅原子标签规则，与原评分的 `other` 分层逐张一致。归档 MarkushGlyph 在这 56 张上基础图命中 43，完整结构命中 40。逐图评分现在显式报告这一子集，同时保留原分层和全量指标。

对照替换的 374 对样本图像尺寸均为 1024×1024，两组用户提示的 token 中位数均为 56。仅原子标签组和对照组的原子数中位数分别为 17 和 23，回答 token 中位数分别为 86.5 和 163.5。相同步数控制了图像暴露次数，但对照组每步通常有更多监督 token。分布报告见 `output/m2s_markush_comparison_20261128/matched_control/complexity.json`。

MolNexTR 第六轮阶段工件 `c296442e7f7d` 在 44 张 M2S 诊断图上测试了重复组成员。18 张单 SRU 图中有 14 张基础图正确。此前只枚举同一连通图内的双键切割边界，14 张中有 10 张能枚举出正确成员，4 张进入前五，2 张排第一。其余 4 张参考结构都只有一条跨组键，其中 3 张是多片段结构。另有 4 张基础图错误。成员阈值 0.50 时全部 18 张的最高原子分数均低于阈值。将阈值降为 0.25 在本面板上恢复 1 张，26 张无重复组对照均未触发，但该阈值是在同一面板上观察得到的。

同一阶段权重扩展到每个连通片段内的一键和两键边界后，M2S 的正确重复组候选覆盖从 10/18 升到 14/18，补齐了基础图正确的 4 个单跨组键案例。均值差排序的首位命中从 2/18 升到 3/18，前五从 4/18 降到 3/18。成员阈值 0.50 仍为 0/18，26 张无重复组对照保持零触发。两次 CPU 前向输出的成员分数最大差为 `1.35e-7`。逐图报告见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/paired.json`。

按同一参考解析规则，单 SRU 的单跨组键目标在 M2S 为 5/18，在 USPTO-Markush 为 7/17，在 IP5-Markush 为 31/156。IP5-Markush 另有 3/156 个单 SRU 目标包含四条跨组键，超出当前一键和两键枚举范围。已排队用同一次 CPU 前向结果分别运行新旧枚举器，避免两次推理的舍入差影响排序对照。参考分布见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/reference_boundary_inventory.json`。

USPTO-Markush 的 17 张单 SRU 图中有 8 张基础图正确。扩展候选将正确成员覆盖从 4/17 提至 8/17，新增 3 张单跨组键及 1 张多片段双跨组键。新增正确候选排第 13 到 78 位，首位仍为 1/17，前五仍为 2/17。成员阈值 0.50 下两种枚举均为 0/17，43 张无重复组对照均未触发。逐图对照见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/uspto_paired.json`。

对第六轮清单 `db19d7c1c17e` 的 222,507 条训练结构扫描标准化基础图。M2S 和 USPTO-Markush 未检出完全匹配。IP5-Markush 有 2 个评测 ID 的基础图匹配训练清单，两张均无重复组。三个基准的单 SRU 样本均未检出此类重合。检查限于本轮清单及标准化基础图，未覆盖历轮预训练数据、近似结构或图像相似度。逐图报告见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/repeat_benchmark_training_overlap.json`。

IP5-Markush 同次前向对照覆盖全部 156 张单 SRU 图及 44 张无 SRU 对照。扩展枚举将正确候选覆盖从 45/156 提至 63/156，新增 18 张均为单跨组键，且没有丢失可枚举的正确候选。统一使用成员分数均值差排序时，首位由 1/156 降至 0/156，前五由 21/156 降至 14/156。前五新增 1 张单键目标，丢失 8 张双键目标。固定阈值下成员命中为零，无 SRU 对照也未触发。该结果支持将边界枚举与排序分别评估。逐图汇总见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/ip5_stratified_comparison.json`。

24 张固定抽样的 M2S 同权重对照中，MarkushGlyph 贪心解码和四次采样投票均命中 16/24 张完整结构和 20/24 张基础图。两项指标没有逐图新增或丢失命中，5 张的输出字符串变化。该样本未显示四次采样的准确率收益。样本 ID 和逐图结果见 `output/m2s_markush_comparison_20261128/voting.PK6RkG/`。

可选训练入口 `training/molsight_runtime/train_glyph_sparse.py` 通过 Qwen3.5 的 `logits_to_keep` 只投影至少一个样本有监督的因果位置。训练损失按微批均值与梯度累积步数归一化。验证保留完整 logits。小型 Qwen3.5 图文 PEFT 实验中，微批损失和梯度与密集投影一致。Trainer CPU 检查确认了梯度累积后的参数更新及原验证路径。该入口未用于已启动的对照实验，尚需实测完整模型的 GPU 吞吐和峰值显存。

用 Glyph 实际 collator 对全部 1,408 条试训记录离线计数。当前单样本微批下，1,376 条训练记录共有 736,174 个词表投影位置，其中 149,624 个参与损失，可省去 79.7% 的投影位置。三类标注分别可省去 78.7% 至 80.1%。这是位置数，GPU 端到端时间及显存仍需基准实测。报告见 `output/m2s_markush_comparison_20261128/balanced_pilot/full_manifest_projection_profile.json`。

密集投影试训完成 25 步后，在下一步反向传播耗尽 GPU 0 显存。没有保存可续训的适配器。以 Qwen3.5-2B 的词表和代表性序列尺寸在 RTX 4070 Ti SUPER 单独测量输出层前后向，密集和稀疏实现的中位耗时分别为 37.47 和 9.58 ms，峰值增量分别为 1.60 和 0.42 GiB，损失和输入梯度通过数值对照。该结果限于输出层。两组实验均改用同一稀疏入口和分配器配置，从原官方适配器重新训练。

第六轮 125,000 条官方来源训练记录中，30,000 条按原清单规则归入多肽。进一步检查分子图中至少七元且包含两个酰胺键的环，或成环二硫键，得到 2,163 条环肽候选，其中 1,787 条 SMILES 明确标注四面体立体化学。同一检查在现有 203 张环肽留出图上确认 167 条候选，其中 141 条有显式四面体标注。此检查只衡量图结构覆盖，不能确认每条记录都有可靠的肽骨架、可见楔键或真实专利来源。报告见 `output/m2s_markush_comparison_20261128/wildcard6_cyclic_coverage.json`。

逐项读取 2,163 条环肽候选的训练边标注，MolNexTR 楔键类别 5 和 6 共出现 0 次。1,787 条含显式立体标注的 SMILES 因此均无对应楔键类别监督。留出集的 167 条同规则候选也没有楔键边标签，其中 141 条仍可用完整异构 SMILES 进行端到端评分。这里核验的是 CSV 标注，未判定图像上是否画有楔键。审计见 `output/m2s_markush_comparison_20261128/wildcard6_cyclic_wedge_audit.json`。

从含显式四面体标注且满足环酰胺规则的 1,782 条官方训练记录中，按图像路径哈希固定抽取 16 张。缩略图人工检查至少 13 张有清晰可见的实楔或虚楔，全部 16 张的训练边标签均无楔键类别。其余 3 张缩略图未判定，部分图像高度相似，因此不将这一比例外推到全量。样本清单记录了图像哈希，见 `output/m2s_markush_comparison_20261128/wildcard6_cyclic_visual_sample.json`。

对配准残差低于 2 像素的样本逐键检查。7 张图的 13 条候选均能在局部放大图中看到实楔，单键重放后，尖端原子的 CIP 标记均与参考 SMILES 一致。这只验证了 13 个实楔正例。样本中肉眼可见但未检出的实楔与虚楔仍未知，未把它们当作普通单键负例，也未写回训练清单。逐键记录见 `output/m2s_markush_comparison_20261128/wildcard6_cyclic_wedge_replay.json`。

补充人工复核 8 条虚楔，均通过参考手性重放。部分标注清单 `5fe7b886f630` 含 8 张图的 13 条实楔和 8 条虚楔。已用真实训练器对一张同时含两种楔键的图执行一次 CPU 更新。6 条已复核键产生 12 个定向监督位置，其他位置屏蔽。边预测头参数更新，编码器及其余解码器参数均无梯度。此为训练链检查，未生成可部署权重。日志见 `output/m2s_markush_comparison_20261128/partial_stereo_smoke.log`。

固定第五轮编码器与坐标解码器，从已有立体头出发，对 8 张部分标注图各更新一次。7 张已核验环肽留出图与这 8 张在图像字节和去立体分子图上无完全匹配。使用同一主干和解码配置切换前后立体头，7 条预测逐条相同，完整结构仍为 3/7，基础图仍为 4/7。实验样本少且只更新 8 步，未显示识别收益。结果见 `output/m2s_markush_comparison_20261128/partial_stereo_heldout.json`。

增加 24 张含立体标注的环状酰胺候选后，8 步适配前后依然逐图相同，完整结构 9/24，基础图 15/24。合并两组 31 张图，12 张完整命中，8 张基础图错误，4 张无法解析，7 张基础图正确但立体不完全匹配。最后 7 张按去立体分子图同构对齐后，共缺少 16 处 CIP 标记，额外指定 1 处，未发现 CIP 反转，另有 1 处键立体差异。这批图的主要损失来自基础图错误和漏标立体中心。逐图分解见 `output/m2s_markush_comparison_20261128/partial_stereo_error_breakdown.json`。

对 31 张环肽留出图中的 12 张基础图失败或无法解析的输入，使用原权重增加 90、180、270 度三个视图。12 张均未在任一视图得到正确基础图。3 张有两个以上视图输出相同的可解析基础图，但仍不匹配参考。此次检查集中于已知失败案例，不能估计全量旋转增强带来的收益或回退。逐图结果见 `output/m2s_markush_comparison_20261128/cyclic_rotation_probe.json`。

对同 12 张失败图记录原解码 token 序列。全部正常输出 EOS，长度 155 至 366，低于 512 上限。6 张的输出原子数与参考相同，2 张少于参考，4 张多于参考。此次失败没有截断证据，单纯提高解码上限无法解释这些错误。逐图诊断见 `output/m2s_markush_comparison_20261128/cyclic_decode_length_probe.json`。

对 12 张失败图按归一化坐标进行一对一匹配。距离门槛分别取参考键长中位数的 0.35 和 0.50 倍。两种门槛均有 6 张匹配到全部参考原子，其中 5 张在匹配位置出现合计 10 个元素或绘图符号差异，但这些位置之间的边与键型一致。第 6 张的元素和键类别也一致，最终 SMILES 仍无法解析，需另查电荷、显式氢和组装。坐标匹配是诊断，无法单独验证化学身份。逐图结果见 `output/m2s_markush_comparison_20261128/cyclic_atom_bond_alignment.json`。

重放三条明确返回 `<invalid>` 的环肽预测，一条出现碳原子价态 6，两条卡在芳香环 Kekulé 化。元素及边已全部对齐的第 95 张图中，参考的 `[nH]` 被读成了 `n`。枚举两个可能的芳香氮位点可得到两个均可解析的不同连接表示，只有其中一个的基础图与参考一致。因此仅凭可解析性无法选出正确位置，需要图像中的氢标注证据。重放日志见 `output/m2s_markush_comparison_20261128/probe_aromatic_hydrogen.log`。

第 95 张候选图的原图可见原子 48 的 N–H 及原子 8→7 的虚楔。保留预测的其余元素和键，仅补这两处后，原图分子组装从 `<invalid>` 恢复为与参考完全相同的异构 SMILES。只补芳香氢可恢复连接图，补成实楔则得到反向构型。这是人工读图后重放的单图诊断，尚未接入自动识别。结果见 `output/m2s_markush_comparison_20261128/cyclic_95_image_guided_replay.json`。

第 199 张图的芳香氮 27 在原图仅显示 N，其两条环内键均画作单键。孤立 H 字形检测在该位置未触发。重放时，预测图中只有这一处中性芳香氮满足两个芳香邻键条件，改为 `[nH]` 后可解析且基础图与参考一致。第 95 张的两个候选位置均可解析，说明这类修复必须区分唯一解与有歧义的解。第 199 张仍未恢复完整立体结构。重放见 `output/m2s_markush_comparison_20261128/probe_aromatic_hydrogen_199.log`。

在冻结的 31 张原始解码图上，以仓库 MolNexTR 组装器比较唯一解芳香补氢前后。基础图从 22/31 增至 23/31，完整结构保持 12/31。唯一变化是第 199 张的基础图恢复。该比较固定节点和边预测，衡量组装修订对这一面板的影响。报告见 `output/m2s_markush_comparison_20261128/cyclic_aromatic_full_panel_replay.json`。

稀疏试训完成 128 步，最终适配器 SHA-256 前缀为 `01404e285228`。同一清单与种子的训练日志中，第 20 步前已分配显存峰值由密集版 9.01 GB 降至稀疏版 7.69 GB。稀疏版全程记录到的最高值为 8.33 GB，顺利越过密集版溢出的第 26 步。两次运行还使用了不同的 CUDA 分配器设置，因此整步时间与预留显存不能单独归因于稀疏投影。报告见 `output/m2s_markush_comparison_20261128/balanced_pilot/training_memory_comparison.json`。

在预留的 32 条内部样本上，以相同输入和答案掩码比较初始适配器和最终适配器。按 4,228 个答案 token 加权，损失从 0.03139 升至 0.03196。13 条单样本损失降低，19 条升高。该结果衡量给定正确前缀时的 token 损失，完整结构仍以 M2S 自回归评估为准。逐条结果见 `output/m2s_markush_comparison_20261128/balanced_pilot/validation_loss.json`。

上述 57 张中，两侧逐图给出了相同的错误规范图，键总数和组分数均与参考一致。按元素统计的形式电荷分布在 44 张上有差异，键型计数在 12 张上有差异，按元素统计的氢数分布在 3 张上有差异，类别可重叠。部分参考中的芳基腈被两侧输出为芳基异腈。只去掉预测三键两端的形式电荷未恢复任何参考图，局部连接方向仍需核对。逐图诊断见 `output/uspto5719_comparison_20261128/shared_graph_error_features.json`。

在上述 57 张里，对末端芳基异腈逐一重放，将芳环的连接端从氮改为碳，并恢复两端的中性形式电荷。21 张全部恢复参考连接图，涉及 10 份专利。21 张的 MolNexTR 原始 SMILES 已含异腈，早于 Glyph 评分后处理。抽查同一专利的前 4 张原图，左置 `NC` 字组均由右端 C 邻接芳环，支持参考中的芳基腈。这是按参考验证的局部重放。真实异腈需要保留，预测阶段需用图像上的连接端区分两者。结果见 `output/uspto5719_comparison_20261128/shared_nitrile_replay.json`。

用第五轮原始检查点在 CPU 上重跑这 21 张图，逐图校验图像 SHA-256，输出 SMILES 全部与归档一致。组装前的解码图在 21 张上都已含显式 `[C-]#[N+]` 节点，碳端为末端，氮端另有外连边。应在原子符号和连接边上补充图像监督，缩写展开阶段接收到的已经是原子节点。原始图见 `output/uspto5719_comparison_20261128/shared_nitrile_raw_decodes.jsonl`。

扫描第六轮实际启动使用的 222,507 行 CSV。按端点电荷、度数和连接方向匹配，2,175 行标为芳基腈，682 行标为芳基异腈，后者全部来自 USPTO 官方分片。固定种子抽 12 张异腈标签图，至少 4 张（`usp018170`、`usp005317`、`usp011791`、`usp002863`）的对应位置清楚显示芳环连接左置 `NC` 的 C 端，支持腈而与训练标签冲突。其余抽样包括复杂多结构页面和连接端不清楚的图。这次抽检未估算全量错标率，682 行应先核验图像与标签才能用作真实异腈对照。清单和样图见 `output/uspto5719_comparison_20261128/wildcard6_aryl_isocyanide_sample.json` 和同名 PNG。

四条已核验标签已写入带图像 SHA-256 的修订清单。将 `[C-]#[N+]` 改成 `N#C` 后，四条的原子数、图索引及键类型均保持一致。图上四个末端 N 都位于连接端 C 左侧，但其中两条的现有伪坐标将末端放在右侧。修订清单保留图结构标签，并将坐标监督标为未核验。当前运行的训练 CSV 未修改。清单见 `output/uspto5719_comparison_20261128/wildcard6_reviewed_nitrile_labels.json`。

Markush 稀疏试训在官方 M2S 103 张图上完成自回归评测。与初始 MarkushGlyph 逐图配对，完整标注精确匹配从 59/103 降到 48/103，新增命中 5 张，丢失 16 张（精确 McNemar p=0.0266）。基础图从 73/103 降到 69/103，新增 4 张，丢失 8 张。原子标注子集的完整匹配从 40/56 降到 31/56。保留初始适配器作为当前基线。使用同一初始适配器和训练预算的同源对照已启动，用于检验训练样本替换的影响。核验后的逐图结果见 `output/m2s_markush_comparison_20261128/balanced_pilot/paired_report.json`。

试训丢失的 16 张完整匹配中，6 张的基础图也失配，含 3 张空输出。7 张在参考没有重复组时生成了重复组。仅删除新增重复组可恢复 5 张，另有 1 张只需删除新增位置变体。该重放使用参考选择删改项，暴露了额外标注这一具体错误类型。后续同源对照应同时报告误添和漏报，避免只用完整匹配总分衡量。逐图及全量计数见 `output/m2s_markush_comparison_20261128/balanced_pilot/regression_diagnosis.json`。

用初始 MarkushGlyph 的原始输出重算 103 张的标注有无。逐文件校验归档哈希，逐图复现两项精确匹配。重复组误添从 1 张增至 9 张，其中 8 张是试训新增误添，漏报从 2 张减至 1 张。位置变体从零误添和漏报变为各 1 张。这里衡量组是否出现，组成员和连接信息仍由完整标注评分。逐图变化见 `output/m2s_markush_comparison_20261128/balanced_pilot/baseline_annotation_comparison.json`。

MolNexTR compact 检查点 `98cdabfaea73` 在能力面板固定顺序的前 408 张上完成配对。排除训练暴露后剩 370 张，完整小分子子集从 75/179 降至 1/179，全前缀无新增命中。12 张合成图的边头交叉实验固定参考节点，在阈值 0.5 下，初始特征配初始头和 compact 头分别为 273 真阳性、24 假阳性和 273 真阳性、23 假阳性。换成 compact 特征后，两头分别为 252 真阳性、148 假阳性和 264 真阳性、194 假阳性。这个消融将回退定位到边头输入侧的特征漂移，仍需区分编码器与解码器。当前权重暂不进入发布候选。结果见 `molnextr-compact-pilot.SNRyRC/capability-prefix-408.json` 与 `edge-head-factorial.json`。

在同一 12 张图上固定初始边头，交叉替换图像编码器和坐标解码器，并提供参考 token。阈值 0.5 下，初始编码器配初始或 compact 解码器分别为 273 真阳性、24 假阳性和 271 真阳性、35 假阳性。compact 编码器配两种解码器分别为 178 真阳性、1,375 假阳性和 252 真阳性、148 假阳性。这组结果支持下一轮保留初始编码器，并用自由解码检查小分子能力。独立的 64 图边蒸馏在同一诊断面板把 compact 假阳性从 194 降到 66，真阳性从 264 降到 260，仍需验证自由解码。结果见 `molnextr-compact-pilot.SNRyRC/encoder-decoder-factorial.json` 与 `edge-distillation.json`。

在同一 12 张小分子图上用 384 像素和 512 token 做自由解码。初始检查点的可解析输出为 12/12、基础图为 9/12。原 compact 和使用初始编码器及边头的混合版本均为 1/12 可解析、0/12 基础图；三个版本的完整立体匹配均为 0/12。两种 compact 组合各有一张达到解码上限。直接替换编码器未恢复自由解码，后续冻结编码器的训练仍需单独验证 token 与原子解码是否保留。逐图结果见 `molnextr-compact-pilot.SNRyRC/hybrid-free-decode.json`。

训练子仓库 `3e1be42` 增加 `--freeze-encoder`，`15e39b2` 以解码器步数恢复训练进度。用初始姿态检查点和 compact balanced 清单在 CPU 上完成 32 个优化步，梯度累积为 2，解码器学习率为 1.25e-5，351 个编码器张量与初始权重逐项相等。留出图按图像名哈希固定选取，并排除暴露登记里的样本。诊断队列含 8 张小分子、8 张多肽和 1 张符合条件的 Markush 图。训练记录见 `molnextr-frozen-pilot.pvCqOl/train.log` 与 `verification.json`。

第一版 compact 检查点的 882 张能力面板已完成与初始检查点的配对。按暴露登记过滤后，小分子完整匹配从 142/365 降至 2/365（增加 1、丢失 141），Markush 为 0/75，多肽从 1/330 降至 0/330，环肽子集两者均为 0/231。已核对两套逐图 ID 顺序和 compact 检查点哈希。该版本未通过联合能力门槛。报告见 `molnextr-compact-pilot.SNRyRC/first-arm-vs-warm-start.json`。

联合蒸馏从 compact 权重出发，在 CPU 完成 64 次更新，涵盖小分子、Markush、线性肽和长环肽。保存的编码器与 compact 逐项相等，解码器有实际更新。16 次长环肽监督的紧凑目标合计 8,388 token，旧表示合计 15,640 token，减少 46.4%。同一批 3 张源图核验环肽在蒸馏后仍无可解析输出，有 2 张触及 1,024 token 上限。目标表示缩短尚未转化为自由解码收益。检查点 `b4329768c1b4`，产物见 `molnextr-compact-pilot.SNRyRC/joint-distillation-pilot/`。

共享编码器原型让旧版和紧凑解码器复用同一份图像特征。5 张冒烟图只做了一次编码前向，旧版分支输出与独立运行逐条一致，紧凑分支均返回姿态结果。这组检查只验证接口和特征复用。另在按初始正确性平衡选出的 24 张小分子编码器替换诊断中，两侧完整命中均为 12/24；进一步规范化确认有 3 张输出的连接图实际不同。报告见 `molnextr-compact-pilot.SNRyRC/shared-decoder-smoke.json` 与 `encoder-retention-canonical.json`。

冻结编码器试训的 8 张小分子自由解码已经配齐。初始权重的连接图匹配为 5/8，试训后为 0/8，完整立体匹配均为 0/8。余下的 Markush 图触发了另一个超时：冻结版本在 1,024 token 到顶时仍未输出 EOS，原始图包含 1,018 个通配节点和 62,268 条边，最高度数为 399。独立复跑的堆栈停在 RDKit `SanitizeMol`，位于已有无构象防护之前。原始图与配对结果见 `molnextr-frozen-pilot.pvCqOl/blocked-row-raw.json` 和 `small-free-decode-paired.json`。

训练子仓库 `4689354` 增加可选的 EOS 组装要求。开启后，未终止的解码保留原子数、边数和 token 诊断，跳过分子组装。以该口径补齐冻结试训的 17 张图后，初始权重全部正常终止，试训权重 16 张未终止，17 张均无可解析输出。初始权重仍为小分子连接图 5/8，Markush 和多肽连接图均为 0。冻结编码器本身未能保住自由解码。结果见 `molnextr-frozen-pilot.pvCqOl/frozen-free-decode-strict.json`。

后续查明，冻结试训把初始检查点使用的离散坐标 token 改成了连续坐标。固定同一批 8 张小分子及 512 token，对初始和试训两份权重分别切换推理模式。在离散模式下，两者均为 8/8 正常终止、6/8 可解析、5/8 连接图正确；在连续模式下，两者均为 1/8 正常终止、0/8 可解析。这将该面板的回退定位到坐标模式切换，前一次异配置对照不能归因于冻结策略。已启动同模式续训。结果见 `molnextr-frozen-pilot.pvCqOl/coordinate-mode-factorial.json`。

同模式冻结续训完成 32 步。训练允许最长 2,048 个离散坐标 token，留出评测仍统一用 1,024。检查点 `c8f1e0ed0aa5` 明确保存离散坐标模式，351 个编码器张量逐项相等。17 张图上，试训与初始权重的小分子连接图同为 5/8，Markush 和多肽仍无连接图命中。试训正常终止 13/17，初始为 17/17。该版本保住了小分子诊断面的连接图命中数，多肽解码仍有回退。结果见 `molnextr-frozen-native-coords.gPFUHA/frozen-free-decode-strict.json`。

对同模式续训中四张触及 1,024 token 上限的多肽图复跑 2,048 token。四张均输出 EOS，实际生成 1,027–1,209 token；参考结构在相同词表下只需 751–843 token。试训多报 66–72 个原子（其中 11–48 个与已有原子使用相同网格坐标），最大原子度数为 9–12。四张仍无可解析图。提高上限能让序列结束，当前失配主要需要在原子重复、额外节点和边上继续定位。结果见 `molnextr-frozen-native-coords.gPFUHA/peptide-budget-replay.jsonl` 和 `peptide-budget-raw-summary.json`。

对四张失败多肽渲染图合并同坐标、同元素的预测节点，并保留其外连边。合并后仍各多出 38–68 个节点，最大度数 8–10，四张均无法解析。另以参考键长中位数的一半为距离门槛进行一对一坐标匹配，离散坐标找回 273/728 个位置、136/760 条参考边。单独用姿态头坐标重做匹配，只找回 174 个位置和 2 条参考边。这里统计图对齐，未要求节点元素相同。局部去重未能补回缺失的空间位置或连接。结果见 `molnextr-frozen-native-coords.gPFUHA/peptide-dedup-replay.json` 与 `peptide-node-edge-alignment.json`。

在相同四张多肽图上给两份权重提供正确的原子序列和位置。在边存在概率阈值 0.5 下，初始权重找回 759/760 条边，误添 36 条，离散坐标续训权重找回 760/760 条边，误添 16 条。阈值 0.9 时，续训权重找回 757 条，误添 8 条。这组诊断固定参考节点，只衡量边是否存在。自由解码同组只对齐到 136 条参考边，主要差距与节点生成和定位有关。结果见 `molnextr-frozen-native-coords.gPFUHA/peptide-reference-node-edge-replay.json`。

用像素原子图工件 `491c648a203c` 在相同四张多肽渲染图上从图像端到端识别。729 个候选点覆盖全部 728 个参考原子，直接精确匹配 3/4；沿用已有的低置信峰重试后为 4/4。提供参考坐标的诊断对 760 条边和 91 条楔键全部正确。可核对的 `visible_data_v1` 至 `v7` 训练多肽清单内，这四张没有图像哈希或去立体连接图重叠。该对照仍是渲染图，历史预训练与真实专利表现需独立验证。结果见 `molnextr-frozen-native-coords.gPFUHA/visual-node-recovery.json` 和 `visual-node-overlap.json`。

像素原子图工件在三张同一专利的人工复核原图上完成图像输入诊断，核验了原图与来源 PDF 哈希。参考原子数为 149、150、148，模型候选峰数为 150、148、148。连接图和完整结构均为 0/3；低置信峰重试和像素楔键补判都未增加完整命中。候选点总数接近参考仅说明数量偏差小，不能验证点位对应。该专利家族的历史训练独立性未建立，结果用于诊断。逐图报告见 `molnextr-frozen-native-coords.gPFUHA/visual-node-patents.json`。

三张原图的原始预测均未通过化学验证。SEQ53 和 SEQ83 出现碳价态 5，SEQ68 的规范化会改动预测原子状态。SEQ83 使用已有的唯一显式氢修正规则后，连接图与参考完全一致，完整立体结构仍不匹配。再叠加像素楔键补判，模型仍只分配了 15 个参考中的 16 个手性中心。该修正规则只在诊断中使用。原始预测和重放见 `molnextr-frozen-native-coords.gPFUHA/visual-node-patent-graphs.json`、`visual-node-patent-hydrogen.json` 和 `visual-node-patent-hydrogen-wedge.json`。

SEQ83 的补氢候选与参考连接图共有 16 个原子同构映射。所有映射均得到同样的手性差异，15 个已标注中心一致，1 个 S 中心遗漏，没有反转。只在对应原子补入正确手性后的诊断重放完整匹配，反向标注不匹配。该重放使用参考定位和判定，验证的是剩余误差范围。见 `molnextr-frozen-native-coords.gPFUHA/visual-node-patent-stereo-alignment.json`。

SEQ83 漏标的手性中心在像素原子图中唯一对应节点 117。原图可见通往带 NH 字标的 107 节点的实楔，尖端位于 117。现有宽度检测在整段采样时漏判，按 0.65–0.80 倍键向量截短后均识别出该楔，其余两键未触发。将方向楔键和已有的显式氢修正一起重放时恢复完整结构，反向楔不匹配。采样范围来自单图诊断。图和重放见 `visual-node-patent-stereo-overlay.png` 和 `visual-node-patent-stereo-pixels.json`。

短段楔键与显式氢补判固定在同一像素模型上，对另一个真实大环候选清单完成配对。15 条候选与开发用的三张专利图无图像哈希重复。9 条参考在当前 RDKit 无法解析，剩余 6 条的完整结构两组均为 0/6，可解析预测均为 1/6。该清单的标签与历史训练暴露仍需核验。逐图结果见 `molnextr-frozen-native-coords.gPFUHA/wedge-label-real-candidates.jsonl`。

复查确认，前一轮被普通 SMILES 解析器拒绝的 9 条参考都带 ESMILES 原子扩展。改用带标注的结构解析后，15 条全部可评，逐图比较保留别名与 R 基。固定氢修正时，旧采样和短段采样均为 2/15 可解析预测、0/15 连接图、0/15 完整标注。诊断命令的 JSON 输入现沿用同一格式感知评分。结果见 `molnextr-frozen-native-coords.gPFUHA/wedge-label-real-annotated.jsonl` 与 `visual-node-real-annotated-cli.json`。

短段楔键选项的 194 张合成开发图回归已跑完。两组固定使用显式氢修正，完整结构均为 112/194，逐图没有新增命中或丢失命中。三张开发用专利原图仍只有 SEQ83 新增命中，另一批 15 张真实候选没有新增命中。短段采样保留为显式诊断选项。逐域结果见 `molnextr-frozen-native-coords.gPFUHA/wedge-label-paired-summary.json`。

第六轮已保存最终检查点 `9cb706aec5a1`，记录 6,956 次优化更新。将最终检查点的 15 张短评逐图与第五轮初始权重配对，两者使用 480 token，样本均不在当前暴露登记内。完整命中在两侧逐图一致，小分子 2/3、线性肽 1/3，普通环肽、长环肽和 Markush 均为 0/3。第六轮新增一个可组装环肽输出和一个正常结束的线性肽输出，但未新增完整命中；三张长环肽两侧都触及上限。报告见 `wildcard6-manifest.MzlGnL/final-first-15-paired.json`，完整评测另行运行。

第六轮最终权重在官方 M2S 103 张图上完成独立复跑。逐图核对评测图片像素、参考连接图和检查点 SHA-256，统一采用带标注的评分。第五轮连接图 61/103，第六轮 57/103，丢失 4 张、没有新增；完整 Markush 两者均 0/103。第六轮全部输出 EOS，未序列化重复组或位置变体。第五轮分数与此前的核验口径一致。结果见 `wildcard6-manifest.MzlGnL/final-m2s-verified-summary.json` 和 `final-m2s-verified.jsonl`。

对 7 张经 HELM 回组装核验的环肽原图，用第六轮和第五轮检查点分别在 512 token、要求 EOS 的配置下复跑。全部预测字符串逐图一致，均为 6/7 可解析、4/7 连接图命中、0/7 完整立体匹配。复跑核对了图像和检查点哈希。这个小样本只覆盖已核验子集。结果见 `wildcard6-manifest.MzlGnL/final-verified-cycles.json`。

同源 Markush 对照完成官方 M2S 103 张图的逐图评测。初始适配器、同源对照、原子标注试训的完整匹配分别为 59、49、48 张，基础图分别为 73、70、69 张。两次微调均误添 9 张重复组、漏报 1 张；对照与试训各有一张独自误添，另有 8 张共同误添。原子标注试训相比同源对照只丢失一张完整命中，无新增命中。两组回退幅度相近，现有证据无法将主要退步归因于 374 条训练记录的替换。保留初始适配器。见 `output/m2s_markush_comparison_20261128/matched_control/pilot_vs_control.json`。

用现有 322 单体库重跑 203 条环肽留出清单的 SMILES 分解。84 条符合连续三段 α 骨架模式，其中 7 条可回组装为经核验的环肽，68 条仅部分识别，部分识别样本的原子覆盖率中位数为 28.1%。其余 119 条缺少该 α 骨架模式，99 条为部分识别，覆盖率中位数为 11.3%。最常见的 41 原子未识别片段均来自后一组；α 骨架组最常见的相同小片段出现在 6 条记录中。片段频次保留连接点数，用于选择后续核验项。报告见 `wildcard6-manifest.MzlGnL/legacy-decomposition-gaps.json`。

α 骨架组重复出现的四原子残片在六张图中均属于相同的戊酰端基环境。以现有库扩展方式定义一个带 R2 的戊酰端基，用 HELM→SMILES→分解回组装验证。六条参考均多覆盖 4 个原子，但仍有其它未识别片段，没有恢复全结构。附带的 323 条定义快照可用 `--library` 加载，核心库仍保持原始来源。结果见 `wildcard6-manifest.MzlGnL/legacy-pentanoyl-overlay.json` 与 `pentanoyl-library.json`。

对戊酰扩展后仍不完整的两条记录，补充了一个带 R1、R2、R3 的本地环己基氨基酸定义。第 146 条覆盖率从 87.8% 到 100%，获得唯一的 HELM 分解，回组装的异构 SMILES 与参考完全一致，并核验了 R3–R3 成环键。第 35 条仍是部分分解。该定义为局部结构验证用例，随 324 条扩展库可选加载。结果见 `wildcard6-manifest.MzlGnL/legacy-cyclohexyl-overlay.json` 和 `cyclohexyl-library.json`。

在完整 203 条留出清单上比较核心库和 324 条扩展库。7 条原子覆盖增加，没有覆盖下降。第 54、146 条由部分识别变成唯一分解；两条 HELM 均能逐一恢复参考异构 SMILES，各有一个经验证的显式成环键。两条布局均通过质检并导出 SVG/MOL。其余样本的分解状态相同。结果见 `wildcard6-manifest.MzlGnL/legacy-extended-library-panel.json` 与 `legacy-extended-library-exact.json`。

对第六轮已完成的评测按原始参考重算。400 张普通结构的小分子留出图，去立体连接图从 228 到 235（新增 11、丢失 4），完整结构从 151 到 159（新增 10、丢失 2）。IP5 的 878 张图中，有 820 张带可解析的结构标注；USPTO Markush 的 74 张中有 71 张。对这两个带标注子集保留别名、重复组及位置变化后，两轮均无完整命中。IP5 的旧评测分数 384→400 衡量骨架。逐图数据见 `wildcard6-manifest.MzlGnL/evaluation/verified-format-paired.json`。

400 条多肽候选留出图按同一结构标准配对。第六轮连接图从 215 到 218（新增 8、丢失 5），完整立体结构从 76 到 75（新增 3、丢失 4）。60 条满足连续三段 α 肽骨架模式的候选中，连接图从 44 到 45，完整立体结构从 0 到 1。旧 CSV 评分仅报告去立体指标。新评分入口可接收配对基线，运行单模型时复现既有 203 条环肽报告。逐组结果见 `wildcard6-manifest.MzlGnL/evaluation/peptide-format-paired.json`。

203 条环肽标记候选也已配对。连接图从 99 到 101（新增 3、丢失 1），完整立体结构从 20 到 19（丢失 1）。三张连接图新增均在没有连续三段 α 肽骨架的组内。用原核心库核验的 7 条环肽在两版均为 4/7 连接图及 0/7 完整结构。见 `wildcard6-manifest.MzlGnL/evaluation/cyclic-format-paired.json`。

环肽评分新增显式的扩展库快照参数，并要求至少一条 HELM 显式连接成环；旧核心库报告逐项复现。纳入第 54、146 条后，已核验子集扩大至 9 条。第五、六轮均为 7/9 可解析、5/9 连接图命中、0/9 完整立体匹配，逐图命中一致。203 条总面板分数不受子集变化影响。见 `wildcard6-manifest.MzlGnL/evaluation/cyclic-extended-format-paired.json`。

对两轮均命中连接图的 5 条已核验环肽，枚举去立体图的原子映射并逐中心比较 CIP 标签。参考结构共有 32 个带标签的原子中心，两轮在这 32 处均未输出构型，所有对称映射下计数一致。这 10 条原始预测 SMILES 均无手性原子标记。统计仅覆盖 CIP 原子中心。见 `wildcard6-manifest.MzlGnL/evaluation/cyclic-verified-stereo-errors.json`。

冻结的 882 条联合面板完成配对评分。评测按暴露登记剔除相关连通分量，使用各检查点的原生解码配置。第五轮与第六轮完整命中分别为小分子 142/365 → 142/365（各增减 4 条）、Markush 0/75 → 0/75、多肽 1/330 → 1/330，其中环肽两轮均为 0/231。对照生产权重 `16f6ab8ad114b`，第六轮小分子从 141 增至 142，其余分组完整命中数相同。第六轮未达到各域同时提升的发布判据。评测面板及暴露登记的哈希见 `wildcard6-manifest.MzlGnL/capability-gate.json`。

冻结面板的 330 条多肽按参考编码长度分组。参考序列在 480 token 内的 194 条中，两轮各有 187 条正常结束。第六轮重建出分子图的记录从 158 增至 164，完整结构仍为 1/194。其余 136 条需要紧凑编码才能进 1024 token，两轮各有 134 条用完 480 token 而未输出 EOS，完整命中均为零。延长解码可覆盖后一组的预算问题，前一组的结果单独衡量预算内的识别质量。分组统计见 `capability-gate.json` 的 `peptide_length_diagnostics`。

对 46 条带编号 R 基参考的留出图，逐图核对 MOL 原子别名。第五轮和第六轮分别在 22、21 条输出编号 R 基，编号及连接位置严格匹配均为 10 条（新增和丢失各 1 条）。仅恢复 MOL 中已有的 R 基别名后，两轮各有 2 条字面结构完全匹配，命中样本相同。该诊断说明序列化恢复可挽回少数命中，编号识别和连接位置仍有缺口。数据见 `capability-baseline.jsonl` 和 `capability-candidate.jsonl` 的 `numeric_r_labels`。

姿态评测在相同的 143 张图上完成三份权重的配对。排除登记暴露后，按 384 归一尺度、5 像素半径且元素一致的点位 F1，第五轮到第六轮在 24 张合成多肽上为 0.140 → 0.149，在 23 张合成小分子上均为 0.104，在 32 张外部真实 Markush 图上为 0.050 → 0.047。三份权重均使用 chartok 裁剪坐标反投影，其坐标对齐未经独立验证，绝对分数仅用于诊断。逐图像素哈希和生产对照见 `wildcard6-manifest.MzlGnL/pose-gate.json`。

同源 Markush 对照独立重跑，沿用原实验的初始化、训练表、随机种子和 128 步调度，在第 16 步保存权重，于预先固定的 24 张 M2S 图上评测。两次运行在第 1、10、20、30 步记录的学习率一致；第 10 步损失已出现差异，因此第 16 步权重与原实验的第 128 步权重来自两条独立轨迹。初始化、第 16 步和第 128 步完整匹配分别为 13、12、12 张，连接图为 16、15、16 张。两份微调权重完整匹配的逐图变化相同，均新增 1 张并丢失 2 张。重复组的出现状态逐图一致，各有 1 条漏报和 1 条误报。第 128 步比第 16 步少漏报 1 条位置变体，但该条仍未达到完整匹配。数据见 `output/m2s_markush_comparison_20261128/matched-early.koOwxY/` 中的逐图报告。

同次短训的第 32 步权重已完成 24 张图评测。相对第 16 步，连接图恢复 1 张（第 46 条），达到 16/24。完整匹配仍为 12/24，逐图命中、重复组和位置变体的出现状态均一致。两步均低于初始化的 13/24 完整匹配。见 `matched-early.koOwxY/step-32-report.json`。

扩展 chartok 解码试验完成了冻结面板评测。以带空间姿态头的 MolNexTR 检查点为起点，训练上限为 1600 token，编码器和解码器分别完成 643 和 647 次优化更新。157 条头尾环肽的正常结束从 55 增至 126，去立体连接图从 51 增至 54，完整命中仍为零。365 张小分子完整命中从 142 增至 144，连接图从 190 降至 184。Markush 完整命中仍为 0/75。该试验同时改变了权重与解码预算，差值属于组合效果。见 `molnextr-compact-pilot.SNRyRC/legacy-long/matched-graph-diagnostic.json` 和 `optimizer-step-audit.json`。

逐图配对这 157 条头尾环肽。长解码新增的 71 条正常结束中，仅 3 条恢复了正确连接图；余下 68 条仍错。两侧都正常结束的记录另有 2 条新增连接图命中和 2 条丢失。31 条在两侧都未正常结束。见 `legacy-long/head-to-tail-termination-paired.json`。

原子度数损失对照已完成 882 条冻结样本的配对评测。两组使用相同起点、训练表、重复组标签及 1600 token 上限，各完成 643 次编码器更新及 647 次解码器更新；试验组附加权重 0.1 的度数损失，并设置显存上限。排除已登记训练暴露后，各域完整命中逐图一致，小分子 144/365、Markush 0/75、多肽 1/330，其中环肽 0/231。见 `legacy-degree/paired-degree-recognition.json`。

同一度数对照的连接图诊断覆盖全部 882 条预测。排除登记暴露后，365 条小分子的去立体连接图从 184 增至 191（新增 7、无丢失）。157 条头尾环肽中，正常结束从 126 增至 129（新增 10、丢失 7），正确连接图仍为 54（新增和丢失各 1 条）。逐图变动见 `legacy-degree/paired-degree-graph.json`。两组各 32 条专利风格环肽都未重建出有效分子图，度数损失将其解码中位多报键数分别从 200 降到 157.5、从 297.5 降到 163。见 `legacy-degree/matched-graph-diagnostic.json`。

度数损失试验与长解码对照的 143 张姿态评测图、像素哈希、原子数和暴露登记一致。两组均使用连续姿态头输出的原图坐标。排除登记暴露后，5 原图像素内且元素一致的点位 F1 在 24 张多肽图上为 0.1019 → 0.0976，23 张小分子图上两组均为 0.1265，32 张外部 Markush 图上为 0.0768 → 0.0754。见两组的 `pose-gate.json`。

短训第 32 步丢失的两条完整命中保留了正确连接图。对 M2S 第 39 条，只移除预测中参考未标出的重复组，原始评分器随即判定字面和解析结构均完全匹配。该处使用了参考标注定位错误，属于诊断。第 91 条仍需独立定位。

第 91 条的带标签分子图在仅移除 CXSMILES 位置变体字段后完全匹配。对齐带标签原子并枚举等价映射，4 个位置变体中有 3 个锚点正确，只有 2 个同时匹配锚点和完整候选原子集合。该差异涉及锚点和候选位置。

第 46 条在第 32 步恢复了连接图，位置变体和原子标签也可匹配。预测保留了一处亚胺双键构型，参考标了两处。仅在诊断比较中去除双方的双键立体标记后，评分判定完全匹配。全量运行已在同一图上复现相同预测。

第 32 步权重已评分完整 103 张 M2S 图。初始化、第 32 步、独立训练的第 128 步完整命中依次为 59、51、49，连接图为 73、71、70。第 32 步相对初始化新增 5 条完整命中、丢失 13 条；相对第 128 步多命中 3 条、少命中 1 条。第 32 步有 6 条重复组误报，第 128 步保留了这 6 条并新增 3 条。两步各漏报 1 条重复组。见 `step-32-full-report.json` 和 `step-32-vs-128-full.json`。

全量 M2S 中，第 32 步丢失的 13 条完整命中里，8 条仍命中连接图，5 条存在重复组误报。用参考判定哪些图不应有重复组，只移除这些预测里的重复组字段，可恢复第 32 步 3 条、第 128 步 6 条完整命中。该诊断依赖参考，衡量重复组误报可解释的错误范围。

复用同一 103 图面板的 Wildcard 5 重复组头输出，按样本 ID 核对参考重复组状态。若仅在该头也输出重复组时保留第 32 步的重复组，6 条误报可去除 5 条，同时会删掉 25 条正确检出中的 24 条。该头只在 26 条有重复组的图中检出 1 条，作为过滤器的召回不足。见 `wildcard5_repeat_head.json`。

从哈希核验后的初始 MarkushGlyph 逐图预测复算标注出现情况。第 32、128 步共识对重复组的检出及误报与第 32 步完全一致。初始预测与第 32 步取交集时，重复组真阳性从 25 降到 24，误报从 6 降到 1，与单用初始预测一致。位置变体交集保留 27 个真阳性，去除第 32 步的 1 个误报；初始预测本身为 29 个真阳性、零误报。该对照只评估标注是否出现，不验证其原子对应。

在 103 张 M2S 图上离线回放一条只依赖两份预测的选择规则。先按基线评分流程把初始预测转为标准 CXSMILES；若两份预测的带原子别名结构一致，且重复组或位置变体的出现状态不同，则采用初始预测。规则切换 5 条，完整命中从 51 增至 55，连接图仍为 71。初始预测单独为 59 条完整命中。此规则在同一面板上提出并回放，待独立留出验证。见 `matched-early.koOwxY/initial-annotation-disagreement-replay.json`。

外部 IP5 面板完成同图、同解码流程的配对。24 张图中 12 张带重复组，均无位置变体；与两份已登记微调表未发现相同的 RGB 像素或参考连接图。初始权重到第 32 步，连接图 15/24 → 16/24，完整结构 7/24 → 8/24，新增命中来自无重复组样本。M2S 上固定的选择规则没有触发。两路各有 6 条位置变体误报。初始权重的历史训练暴露未核实。见 `external-ip5.KfdyUc/report.json`。

IP5 的 7 条原有完整命中及 15 条原有连接图命中全部保留，新增的两项命中来自同一条图。初始预测把该图的 `CF2O` 别名拆成 `CF2` 别名和显式氧；第 32 步保留完整别名。重复组和位置变体的出现状态逐图一致。

IP5 的 6 条位置变体误报中，5 条的原始预测文本在两版逐字一致。其余 1 条的两个锚点均保留，但候选原子集合改变。这批误报在初始化时已存在。

USPTO 外部面板的 24 张图均带位置变体，其中 12 张同时含重复组。两路使用相同底座与推理流程。初始权重到第 32 步，完整结构从 13/24 降至 12/24，连接图均为 19/24。两路都在 24 张图上输出位置变体，各漏报 1 条重复组。沿用 M2S 上确定的选择规则，IP5 和 USPTO 两个外部面板均未触发切换。见 `external-uspto.1WEIfr/report.json`。

USPTO 唯一丢失的完整命中（ID 前缀 `4a44dc153642`）保留相同的带别名分子图，但第 32 步把位置变体锚点从 R9 片段的碳原子移到相邻别名原子，6 个候选原子也替换了 1 个。去除双方的位置变体字段后，字面和解析结构均匹配。

按实际训练文本解析位置变体。两份 1,408 条清单均可完整解析；原子标签试验组有 896 条带位置变体，含 1,558 个锚点记录及 9,320 个候选原子引用；匹配对照分别为 1,221 条、2,129 个和 12,539 个。因此两组位置变体监督量也不同。当前注释加权损失对序列后缀统一加权，锚点和候选原子的监督来自序列 token。

匹配对照训练的 2,129 个位置变体锚点中，2,128 个是碳、1 个是占位原子；USPTO 留出参考的 42 个锚点中有 4 个是占位原子。强制使用碳锚点会排除合法参考，因此单凭元素类型无法修复观察到的错位。

环肽方向监督复核覆盖 864 张专利风格重绘。给定参考原子、连接与方向标签，用独立归一化的坐标重建时，连接图 864/864，立体结构 538/864。按原图宽高恢复坐标比例后，立体结构达到 864/864，恢复 326 条且无新增失败。该实验使用参考标签，验证监督数据与重建几何的一致性。见 `legacy-degree/patent-wedge-roundtrip.json` 和 `patent-wedge-production-geometry.json`。

对五条连接图可命中的核验环肽，复跑第五轮权重的双束候选。每个候选复用同一解码的原子、边和坐标，分别用归一坐标和原图宽高比重建。10 个候选的输出逐一相同，两侧完整匹配均为 0/5。该实验只覆盖这五条和双束预算。见 `output/cyclic-rerank-aspect.TvQQPs/rows.jsonl`。

同一双束候选复跑重现了 10 条 SMILES。记录传入重建器的边分类矩阵，10 个候选均未输出实楔或虚楔类别。对这五张图，方向信息在边分类输出时已缺失。见 `output/cyclic-rerank-aspect.TvQQPs/edge-audit.json`。

在同五张核验环肽上，用主推理入口分别运行 Wildcard 5、长解码权重和原子度数损失权重。三份权重均为 5/5 去立体连接图、0/5 完整结构，逐图键类别计数一致，均无实楔或虚楔输出。见 `output/cyclic-rerank-aspect.TvQQPs/checkpoint-wedges.json`。

独立 MolSight 像素权重 `491c648a203c` 在同五张核验环肽上作图像端到端对照。原始像素图解码未命中连接图或完整结构，启用像素楔键校验、短段采样及显式氢恢复后仍为 0/5 完整命中。该运行未以 MolNexTR 的正确连接图为输入，因此尚未单独测得像素楔键识别能力。见 `output/cyclic-rerank-aspect.TvQQPs/molsight-visible.json`。

五条核验环肽的原始留出 CSV 只有普通键类，未提供实楔或虚楔方向。原始坐标为分子绘图坐标，也未配准到图像像素。CSV 的键类别直方图逐条与三份模型的输出相同。完整分子仍可以用参考 SMILES 评分；逐楔键评测需另行建立图像配准和可见方向标注，不能把 CSV 缺标当作图像无楔键。

目视复核五张原图，每张均可见实楔和虚楔。方向信息在输入图中存在，CSV 未保留对应标签。审查图见 `output/cyclic-rerank-aspect.TvQQPs/source-contact-sheet.png`。该检查只确认可见性，逐键对应仍需配准。

将像素楔键规则应用到第五轮 MolNexTR 已命中的五份连接图，坐标来自模型并按裁剪框反投影，参考只用于评分。仅第 54 条产生 2 条候选楔键，其余四条没有候选。五条均可重建，完整结构仍为 0/5。反投影坐标未逐点核验，实验不能单独归因于规则或坐标误差。见 `output/cyclic-rerank-aspect.TvQQPs/wedge-transfer.json`。

对五张原图各取 25 个模型输入坐标，与实际裁剪和缩放变换的逆映射比较。现有反投影最大坐标差小于 (10^{-12}) 原图像素。叠加图中的偏差在这五张图上无法由裁剪逆映射公式解释。见 `output/cyclic-rerank-aspect.TvQQPs/projection-check.json`。

在同五张核验环肽上，固定长解码权重的预测图，比较 chartok 反投影和连续姿态头。沿预测单键的中段取样，按到最近墨迹的中位像素距离，连续姿态在四张图上更远，仅第 184 条从 22.27 px 降到 20.36 px。该指标衡量贴合墨迹的程度，未使用逐原子参考位置。见 `output/cyclic-rerank-aspect.TvQQPs/pose-ink-compare.json`。

在同五张图上使用已有墨迹配准函数，只按预测单键拟合平移和缩放。每张图轮流留出三分之一的键线中段评分。15 个留出折中 14 个的中位墨迹距离减少。该验证未使用参考原子或结构，墨迹距离的改善尚需与原子对应和楔键完整命中对照。见 `output/cyclic-rerank-aspect.TvQQPs/ink-holdout.json`。

保留第五轮 MolNexTR 的预测连接图，把拟合后的坐标用于像素楔键采样。五张图的候选楔键从 2、0、0、0、0 增至 2、4、1、5、4。两种坐标均保留 5/5 正确连接图，完整异构结构均为 0/5。候选计数尚未逐键核实。见 `output/cyclic-rerank-aspect.TvQQPs/fitted-wedges.json`。

逐原子比较同五条结构的 32 个参考 CIP 中心。墨迹拟合前，像素规则恢复 1 个正确中心，31 个未标。拟合后，13 个正确、18 个未标、1 个反转，无新增参考外中心。全部对称映射得到相同计数。见 `output/cyclic-rerank-aspect.TvQQPs/fitted-wedge-cip.json`。

第 153 条的唯一候选落在结构上方的序列说明文字上。原像素裁剪中，两端落在 `Trp-Lys` 字符，上述构型反转来自文字误报。该处不能作为化学键方向的识别样本。见 `output/cyclic-rerank-aspect.TvQQPs/center153-candidate.png`。

按空白横带切分原图，只保留墨迹最多的图带用于坐标拟合和楔键采样。第 153 条的文字误报消失，候选总数从 16 降至 15，其余四张候选数未变，完整结构仍为 0/5。该规则在这五张诊断图上验证，尚无独立留出结果。见 `output/cyclic-rerank-aspect.TvQQPs/structure-band.json`。

在未用于调试的 12 张冻结环肽候选图上，固定第五轮 MolNexTR 的预测图，配对复测文字遮罩。入选条件为参考含手性且原模型命中去立体连接图。原模型完整命中 0/12，拟合后全图和遮罩各为 1/12，命中同一张。两路均保留 12/12 连接图，楔键候选数为 32 和 31，两张输出异构 SMILES 发生变化。该条件子集未逐条核验显式闭环。见 `output/cyclic-rerank-aspect.TvQQPs/independent-band-report.json`。

12 张未参与调试的图共有 53 个参考 CIP 中心。全图拟合正确恢复 31 个、漏标 22 个；文字遮罩正确恢复 30 个、漏标 23 个，两组均无反转或额外中心。唯一的完整命中是第 120 条，扩展库仅返回部分分解，尚未核验显式肽闭环。见 `output/cyclic-rerank-aspect.TvQQPs/independent-band-stereo.json`。

用同一规则扩评到另外 66 张独立候选，排除前两组的图像哈希和去立体连接图重复。原模型复跑为 66/66 连接图、0/66 完整结构。墨迹配准与像素楔键使全图和文字遮罩两路均达到 9/66 完整命中，且保留全部 66 条连接图。遮罩相对全图各新增和丢失 1 条完整命中。该组没有原模型已完整命中的样本，不能衡量这类预测的保留率。见 `output/cyclic-wedge-expansion.LMdHJd/independent-band-report.json`。

复测原模型在 203 图候选面板上已完整命中的全部 20 条。两种后处理均保留 20/20 完整命中，均未提出楔键。这 20 条参考都没有显式原子手性标记，验证了这组样本没有被新增错误构型，尚未覆盖已有正确手性标记的保留。见 `output/cyclic-wedge-retention.jo9Tlx/independent-band-report.json`。

为构建原子手性保留对照，筛查 Wildcard 5 已保存的 USPTO-5719 原始预测。参考中 1,162 条带 `@` 手性标记，但原始预测在这些图上没有输出 `@`，因此未能从该权重构建「原本正确且带原子手性」的对照。整套基准的汇总分数不能替代原始四面体手性子集的核验。

对 USPTO-5719 的 1,162 条含原子手性参考，沿用全量评分的 Glyph light 后处理和三个规范化口径。Wildcard 5 连接图命中 950/1,162，完整立体和保留四面体手性的口径均为 0/1,162。后处理也没有赋予任何 `@` 标记。见 `output/uspto5719_comparison_20261128/tetrahedral-subset-score.json`。

在 USPTO-5719 上另取 24 张含原子手性、第五轮原始输出已命中连接图的小分子，按图像哈希选取并去除重复连接图。原模型完整命中 0/24，全图墨迹拟合加像素楔键后为 10/24，使用文字遮罩为 9/24。两路连接图均为 24/24。该条件样本只用于检查后处理的跨域迁移。见 `output/uspto-wedge-transfer.JkE29R/independent-band-report.json`。

另按原图哈希锁定 USPTO-5719 的 48 张图，两组各 24 张，按参考是否含原子手性标记分层。抽样不看基线结果，后处理也不依赖参考连接图。手性组的完整命中从 0 增至 8（全图）或 7（遮罩）；不含原子手性标记组，两路均保留原有的 22 条完整命中。两组的连接图命中分别保持 21 和 22 条。此面板为等量分层样本，不能据此估算全量准确率。见 `output/uspto-wedge-unfiltered.wTxDmJ/independent-band-report.json`。

第五轮启动脚本实际使用的 `train_wildcard5.csv` 含 216,426 条训练记录和 6,690,209 条键标签。46,066 条 SMILES 带原子手性标记，但整个清单未出现实楔、虚楔的边类别。七个数据来源均无方向边标签。见 `output/uspto-wedge-full.3gtCBO/wildcard5-training-edge-coverage.json`。

将第五轮训练表中的 `usp015954.png` 对应标签送入实际 `chartok_coords` 编码器，词表 ID 16 对应 `@`，目标序列中出现三次。解码文本完整保留 `[C@@H]` 和 `[C@H]`。用同一序列的原子符号、坐标和训练表标签边重建分子时，输出连接图一致，两个手性中心均消失。图重建会清除原子符号中的手性，再使用方向边分配手性。因此这条样本的字符目标监督了手性，边目标和最终结构输出走的是另一条路径。

冻结第五轮权重与 512 token 设置，在前述按原图哈希选出的 48 张 USPTO 图上，将自由解码的字符文本与同次推理的分子图输出逐图配对。含原子手性的 24 张图，字符侧全部输出 `@`，图输出全部缺失；两侧均命中 21 条连接图，完整立体分别命中 13 和 0 条。其余 24 张图两侧都未输出 `@`，均完整命中 22 条。直接保留字符手性能恢复部分真实结构，也会保留模型误判的手性，需要在完整面板上与像素楔键配对核验。见 `output/uspto-chartok-stereo.pnxywU/summary.json`。

同一第五轮权重与字符保留条件在五张已核验环肽上恢复两条完整立体结构（153、184），原始图输出及像素楔键重放均为 0/5。另十二张修改结构的条件样本中，字符保留命中 9/12，原始图输出 0/12，像素楔键两路均为 1/12。两组所有字符文本均含 `@`，原始图输出均无 `@`，连接图逐图一致且命中。第二组按正确连接图筛选，不能用于估算环肽端到端准确率。见 `output/cyclic-chartok-stereo.VtRQ0w/report.json`。

在联合面板中排除已登记暴露后，Wildcard 5 的 330 条多肽完整命中从 1 增至 26（新增 25、无丢失），其中 231 条环肽从 0 增至 8，85 条线性肽从 1 增至 13。选择规则不访问参考，147 条采用字符结果。改用现有运行时的立体扩展校验后接受 132 条，仍完整命中 26 条。相对原评测有 4 条基线预测文本变化，完整命中数不变；增益以同次推理的图输出为基线。见 `output/peptide-chartok-frozen.1BFCuj/baseline-summary.json` 和 `baseline-runtime-gate.json`。

USPTO 顺序前 2,768 张用于确定字符与像素的选择规则。以运行时立体扩展校验过滤两路预测，仅当字符候选通过才启用手性恢复，若像素候选也通过则优先像素。416 张手性参考中，两个候选共同通过但互相冲突的 92 张，像素 54 张正确、字符 13 张正确。整组融合命中 271 张，字符校验后命中 230 张，两者之间新增 54 张、丢失 13 张。其余 2,346 张可评分图中两路完全保留基线的 1,908 张命中。规则冻结后，在顺序剩余样本上复验，并排除与开发段同专利的项目。见 `output/uspto-chartok-full.peKj0o/agreement.py`。

Wildcard 5 字符对照已完整覆盖 USPTO-5719，逐条重验样本 ID、图像 SHA-256 与参考文本。1,162 张含原子手性的图中，字符解码为 1,150 张给出 `@`，原图输出为 0 张。完整命中由原图输出的 0 增至原始字符的 656，按连接图选择为 642，加运行时立体扩展校验后为 641。其余 4,557 条参考中 8 条无法解析，按未命中计；严格选择使原有 3,940 条完整命中降至 3,938。两组总命中从 3,940 增至 4,579。这里用的是同次批推理的原始 RDKit 分数，严格选择只检查 SMILES，Molfile 回写校验和像素融合另行评测。见 `output/uspto-chartok-full.peKj0o/chartok-summary.json`。

统一用原始 RDKit 评分，把字符候选、既有立体键头和 OCSRGlyph 的 USPTO-5719 预测逐图配对。1,162 条带原子手性的图上，严格字符选择命中 641，立体键头命中 726，OCSRGlyph 命中 974。当立体键头输出没有 `@` 且字符通过对该输出的立体扩展校验时采用字符，在 26 张图触发，新增 10 条完整命中、无丢失，达到 736/1,162。其余 4,557 条未触发。此为保存预测的回放，仍需用同一运行时复核。见 `output/uspto-chartok-full.peKj0o/learned-comparison.json`。

正式 MolNexTR 入口以 Wildcard 6 单图推理完成同一冻结多肽面板。330 张中完整命中从 2 增至 25，231 张环肽从 1 增至 8，85 张线性肽从 1 增至 14，均无丢失。132 次更新全部通过 Molfile 回读与逐原子坐标核验。对比离线实现的 28 个命中，运行时新增 5 个、少 8 个，其中 3 个的运行时基础图与参考不同，另 5 个的运行时恢复结果立体不同。此次运行锁定 `0516366` 的恢复实现，先于非手性标记过滤修订。见 `output/peptide-runtime-stereo.d3ZK5d/summary.json` 及 `runtime-vs-offline.json`。

联合图训练使用的已验收 Arrow 与化学图 sidecar 仍只有连接监督。把现有楔键训练表按原图 SHA-256 与 Arrow 连接，在 train、validation、test 分别匹配 679、24、150 个哈希，train 与其余两组无共享图像哈希。仅处理 train 中的匹配记录，经完整异构结构相等、标注边与来源分子图对齐、单键类型及同构映射核验，630 张可转移 3,995 条方向键，49 张因同构匹配失败或达到枚举上限而排除。只生成训练 sidecar 候选，未写入已验收的图 sidecar 或启动训练。见 `output/molsight-direction-join.kNcbFg/alignment-summary.json`。

方向键留出测试包含 124 张图、15 个结构连通分量、821 条楔键。训练回放、方向验证和方向测试之间没有共享原图哈希或结构连通分量。给定参考字符序列和原子位置索引，旧联合图检查点 `9208dbd01d26` 在 1,642 个定向位置均把普通单键排在两种楔键之前，验证集 844 个位置也无正确方向。评测同时保留逐位置和按结构连通分量平均的口径，避免重复构件主导结果。见 `output/molsight-reviewed-joint.hK4LJR/historical-test-directions.json`。

像素楔键完成 USPTO-5719 全量评测，5,719 张图均核验身份，无推理错误。全图和文字遮罩分别增加 368、366 个完整命中，同时丢失 7、4 个，连接图命中均保持 4,900。与字符对照按相同 ID 配对后，冻结的像素优先规则在排除 42 张同专利图的留出段未复现开发收益。746 张带原子手性的图中，严格字符命中 411，融合命中 255（增加 21、丢失 177）。其余 2,161 张可评分图中，融合比字符再少 1 个完整命中。本次证据支持保留字符路径，像素优先规则不进入运行时。见 `output/uspto-wedge-full.3gtCBO/summary.json` 和 `output/uspto-chartok-full.peKj0o/policy-full.json`。

正式 MolNexTR 入口在 USPTO-5719 上用同一次推理比较已训练楔键头与字符回退。1,162 张带原子手性的图中，完整命中从 739 增至 749，新增 10 个、无丢失；其余 4,557 张从 3,879 降至 3,878。总命中增加 9，连接图命中保持 4,830。32 次恢复均验证 Molfile 回读和原子坐标。原进程退出后从第 5,629 条起补算，续跑前核对模型、标注头、面板和源码哈希，汇总时逐条再验图像和参考。见 `output/uspto-native-stereo.hkuKdb/summary.json`。

四域联合短训的两组均通过 2 步 BF16 CUDA 零学习率预检。初始化、抽样和回放哈希一致，字符指标两步逐项相同。对照每步有 0 个方向目标，方向组每步有 2 个，边损失按预期增加。两组模型参数均通过逐张量不变检查。见 `output/molsight-reviewed-joint.hK4LJR/paired-preflight.json`。

将长序列验证移至保存后执行的两组 32 步短训已经保存权重。两组初始检查点、模型配置和抽样哈希一致，方向组实际使用 306 个定向目标，对照组为 0。124 张留出图的 1,642 个定向位置上，两组完整七类别预测均为 0，限制到三个单键类别后均为 821，未见方向分类收益。实验组启动前增加了同目录的评估脚本，因此两份源码清单仅在该未参与训练的文件上不同。见 `output/molsight-reviewed-trainonly.KulRLq/`。

对 32 步权重重算留出集方向 logits。实验组的三类单键条件负对数似然从 1.05867 降至 1.04640，七类从 2.34804 降至 2.33585。两组在三个单键类别中仍把实楔排在首位，覆盖全部 1,642 个定向位置，说明 50% 的条件命中来自固定类别。见 `output/molsight-reviewed-trainonly.KulRLq/control-direction-diagnostics.json` 和 `reviewed-direction-diagnostics.json`。

按实际解码规则将边概率与反向边的倒置类别平均后，32 步对照和方向组在三个单键类别内分别命中 886/1,642 和 884/1,642；两组六类化学键与无键共同竞争时，楔键完整命中仍为 0。未合并时的固定实楔偏差被部分抵消，方向监督仍未显示收益。见 `output/molsight-reviewed-trainonly.KulRLq/reviewed-symmetric-directions.json`。

方向标注对齐现覆盖人工复核或完整渲染标注中的普通单键。630 张训练图中，87 张有完整方向标签，得到 13,303 条有监督的普通单键；其余 543 张只保留已标注楔键。留出的 124 张测试图有 2,056 条已知普通单键和 821 条楔键。三组逐条确认原楔键集合不变，未标注单键不作为负例。见 `output/molsight-direction-join.kNcbFg/direction-class-train-summary.json`。

32 步两组在 32 张开发图上的端到端完整命中逐张一致，共 13 张。各域为小分子 5/6、连接点 3/6、Markush 0/6、已标多肽 2/6、发现多肽 3/8。另在 124 张方向测试图上给定参考序列，按实际正反方向合并概率，并加入 2,056 条已知普通单键。楔键检测 AUROC 为对照 0.270、方向组 0.295。两组在三个单键类别内均未选择普通单键，方向组对 821 条楔键有 442 条类别正确。见 `output/molsight-reviewed-trainonly.KulRLq/pilot-paired.json` 和 `reviewed-direction-classes.json`。

冻结 32 步对照模型的图像编码器和字符解码器，在参考字符与已知单键端点上独立训练三类方向头。留出集楔键检测 AUROC 为 0.962，三类平衡准确率为 85.6%。821 条楔键中 675 条类别正确，2,056 条已知普通单键中 144 条误判成楔键。指定相同分辨率、不同结构分量的其他图像后，平衡准确率降至 57.7%，楔键类别正确降至 334 条。原图条件的小分子和多肽楔键分别命中 372/381 和 303/440。小分子子集没有可核实的普通单键，不能单独计算其误报率。这是参考序列诊断，尚未测量自由解码。见 `output/molsight-direction-probe.Hlk11D/summary.json` 与 `image-ablation.json`。

独立方向头完成 124 张留出图的自由解码。111 张小分子中 109 张连接图可对齐，方向命中 367/376；把两张连接图错误计入分母后为 367/381。这些图只覆盖 3 个结构分量。13 张多肽均无可评分连接图，其中 8 张连接图不符，5 张解析或原子对齐失败。按全量标签算方向命中 367/821，按 15 个独立结构分量宏平均为 19.8%。全部 2,056 条已标普通单键都属于未通过连接图检查的多肽，无法由这次自由解码估算楔键误报率。见 `output/molsight-direction-probe.Hlk11D/free-decode-coverage.json`。

对独立方向头留出集中的 13 张专利头尾环肽重跑两份 MolNexTR 检查点。Wildcard 6 正常结束 0/13，1600-token 权重正常结束 3/13，两侧均无正确连接图或完整结构。用扩展单体库反解参考结构后，13 条均得到能重组为完整异构结构的 HELM，且都有多种合法分解。沿用 MolSight 实际词表，SMILES 目标需 428–830 token（中位 659），各样本最短的已验证 HELM 需 110–159 token（中位 139），已验证候选无未知 token。这里只测参考目标的可表达性，未用于训练或影响留出预测。见 `output/molsight-direction-probe.Hlk11D/long-peptide-report.json` 和 `peptide-helm-token-cost.json`。

对训练拆分中被自动标为环肽候选的真实 USPTO 图扩大筛选，2,020 张来自 177 个连通分量，按分量和异构 SMILES 去重后为 1,978 条。使用扩展单体库及每条 2 秒预算，6 条（4 个分量）有精确头尾闭环 HELM，49 条有精确的其他拓扑表达，1,912 条只获得部分分解，11 条达到搜索上限。每分量只测一张的前一轮只找到 2 条。候选标签未并入已验收训练表，评测拆分未作发掘。见 `output/molsight-compact-helm.5CRkyq/real-helm-train-outcomes.json`。

128 步全版 HELM 模型在 12 张验证图上从未自由生成 `PEPTIDE` 前缀。复测为所有图固定提供相同 `PEPTIDE1{` 起始字符，后续自由生成上限为 256 token。6 条输出正常结束，仍无可重组 HELM 或精确结构，输出包含原子 SMILES 片段、重复残基和未登录的单体名。固定格式起始字符未解决该模型的正文问题。见 `output/molsight-compact-helm.5CRkyq/forced-prefix-summary.json`。

对紧凑 HELM 第 64 步权重做已知头尾拓扑诊断。在 12 张验证图中，8 张参考可用紧凑闭环编码。只允许已登记且具 R1/R2 的单体、闭环标记与终止符时，8 张均可正常结束并重组，但完整结构仍为 0/8。预测多为同一残基长串重复。语法约束解决了输出合法性，这批结果没有显示图像到残基身份的恢复。见 `output/molsight-compact-helm.5CRkyq/grammar-summary.json`。

全版与紧凑 HELM 专家均完成 128 步，初始权重、抽样、目标侧表及验证图逐项一致。12 张验证图上两组均正常结束 11 张、完整命中 3 张且逐图一致，可重组 HELM 均为 0；紧凑组多 1 条可解析的通用结构输出。用第 64 步两份权重对头尾环肽正文做参考序列诊断，原图条件下字符准确率为 40.2% 和 40.7%，置换同尺寸输入后为 39.7% 和 40.4%。缩短表示节约了目标 token，但此预算下未提高结构命中，正文字符也对图像置换不敏感。见 `output/molsight-compact-helm.5CRkyq/paired-128.json` 和 `teacher-body.json`。

在已验收训练拆分抽取 128 个独立多肽结构分量，将 HELM 的原子归属经立体保真同构映射到渲染文件和变换后的像素坐标。127 张图可确定无歧义的残基原子集合，导出 2,400 个残基的归一化中心与包围框。1 张达到同构匹配上限而排除。该试验未使用验证或测试图，也未训练残基定位模型。见 `output/molsight-residue-grounding.7ilCl9/summary.json`。

冻结 MolSight 图像编码器，用 127 张训练图拟合残基中心热图。独立验证 46 张、测试 47 张，三组结构分量互不相交。评分提供每张图的残基数，对预测中心和参考中心做一对一匹配。测试 860 个残基中，98.6% 的中心误差不超过图宽的 5%，中位误差为 1.38%。换成其他图的热图和固定训练位置先验时，5% 内覆盖分别为 19.2%、20.2%。实验只测合成图定位，不预测残基身份或数量。见 `output/molsight-residue-grounding.7ilCl9/center-fit-summary.json`。

同一残基热图头以验证集选择单一峰值阈值（0.10），测试时不提供残基数。47 张合成图共预测 851 个中心，860 个参考中有 848 个在图宽 5% 容差内一对一匹配。精确率 99.6%、召回率 98.6%，40 张图计数完全一致，平均绝对计数误差 0.28。交换图像热图后定位 F1 降至 24.0%。见 `output/molsight-residue-grounding.7ilCl9/center-count-summary.json`。

用已对齐的残基邻域训练 57 类单体识别头，保持视觉编码器冻结。47 张独立合成测试图共 860 个残基，给定参考中心时单体 top-1 为 738/860、top-3 为 825/860，最常见类别先验为 28/860。只以图像预测中心再识别时，识别且定位正确 686/860，分母包含漏检。尚未预测残基连接，也未覆盖库中未见单体和真实专利图。见 `output/molsight-residue-grounding.7ilCl9/identity-summary.json`。

在同样的合成拆分拟合有向 R2→R1 主链连接头。阈值由验证图固定，排除其他类型的侧链连接。47 张测试图使用预测残基中心时，852 个参考主链连接中正确恢复 597 个，输出 1,553 个，F1 为 49.6%，没有一张全图的主链连接完全正确。给定参考中心时 F1 为 54.9%，仅 1 张全对。与定位和单体分类相比，残基连接是该分解式路径的当前瓶颈。见 `output/molsight-residue-grounding.7ilCl9/link-summary.json`。

对相同连接头施加 R1/R2 端口占用约束，每个残基最多一个入边和一个出边，允许留空。在同一 47 张测试图上，图像预测中心的主链 F1 从 49.6% 升到 62.6%，整图主链完全命中从 0 增至 18。预测连接从 1,553 降到 836，正确连接从 597 降到 528，改善来自误报减少。参考中心条件下整图完全命中为 20/47。阈值按验证图选择，未恢复侧链拓扑或完整单体序列。见 `output/molsight-residue-grounding.7ilCl9/constrained-link-summary.json`。

把已训练的中心、单体身份和主链连接头串联，仅用图像预测残基数、身份及有向端口连接，再用单体库重组分子。47 张独立合成测试图均生成可组装结构，5 张完整异构匹配、5 张去立体连接图匹配。当前组装允许断开的片段，且只预测 R2→R1，不恢复其他端口连接。该结果验证端到端路径可执行，未验证真实专利图或同面板模型对照。见 `output/molsight-residue-grounding.7ilCl9/image-assembly-summary.json`。

将这三个合成图训练头原样用于 13 张独立专利头尾环肽图，逐图核对图像哈希。13 张均可组装，去立体连接图和完整立体结构均为 0/13。8 张预测残基数落在参考 SMILES 的库内等价分解结果中，另外 5 张比任何返回的参考分解少 1–3 个残基。参考分解仅用于诊断，未用于推理。见 `output/molsight-residue-grounding.7ilCl9/patent-image-assembly-summary.json` 和 `patent-assembly-count-diagnostic.json`。

在同一 47 张合成图上固定参考残基中心，逐项替换单体身份和连接。参考身份与参考连接重组为 47/47 完整匹配，仅预测身份为 11/47，仅预测 R2→R1 连接为 20/47，两者均预测为 6/47。与纯图像的 5/47 对照，单独修正中心只增加 1 个命中。连接试验包含模型未预测的侧链连接造成的损失。见 `output/molsight-residue-grounding.7ilCl9/assembly-oracles-summary.json`。

用通过匹配的训练热图峰和 1% 图宽的随机坐标扰动训练单体识别头，保持训练轮数、编码器和推理阈值一致。合成验证集图像定位且身份正确从 669/823 升至 693/823，测试从 686/860 升至 723/860。固定原连接头后，47 张合成测试图的完整分子从 5/47 升至 7/47，13 张真实专利图仍为 0/13。见 `output/molsight-residue-grounding.7ilCl9/identity-jitter-summary.json` 和 `patent-jitter-image-assembly-summary.json`。

用同一 47 张合成测试图、相同图像哈希和统一的结构等价评分，初始 MolSight `a5138b8d9147` 的字符解码为 12/47，原组装为 5/47，扰动训练版本为 7/47。两组装版本命中的分子均已被字符解码命中。见 `output/molsight-residue-grounding.7ilCl9/assembly-pairs-common-score.json`。

原残基定位拆分只有 13 条非主链训练连接。按 R1/R3、R2/R3、R3/R3 分层，从已验收语料另外导出 257 张训练、63 张验证、56 张测试图，分别对齐 2,749、678、599 个残基。三种连接在测试拆分分别覆盖 10、14、32 张图。核对了渲染哈希、立体分子图及连接端点归属，并确认并入原残基拆分后训练、验证、测试仍无结构分量交叉。见 `output/molsight-residue-grounding.7ilCl9/sidechain-grounding-summary.json`。

冻结 MolSight 编码器，合并两份残基拆分并按结构分量去重，使用 371 张训练图拟合三类侧链连接。按 100 张验证图确定各类阈值，在 98 张合成测试图上仅从预测中心出发，R1/R3 正确 1/10（2 条预测）、R2/R3 正确 6/14（16 条预测）、R3/R3 正确 29/41（34 条预测）。R3/R3 的 F1 为 77.3%，换成参考中心为 85.7%。本试验只评分连接，没有联合解码端口占用或组装完整分子。见 `output/molsight-residue-grounding.7ilCl9/sidechain-head-summary.json`。

固定原主链解码和扰动训练的单体头，将侧链候选按预测单体支持的空闲端口筛选，再用最大权重匹配约束每个端口最多使用一次。阈值直接插边在 56 张侧链富集合成图上可组装 41 张，端口匹配恢复至 56 张，但完整结构两组均为 0/56。原 47 张合成图仍为 7/47，13 张真实专利图仍为 0/13。匹配在富集面板输出 27 条侧链连接，在真实图上未保留侧链候选。该试验固定主链，未评估主链与侧链争用端口时的联合重排。见 `output/molsight-residue-grounding.7ilCl9/sidechain-assembly-summary.json`。

让主链与侧链候选在一次最大权重匹配中竞争端口，按各自验证阈值以上的归一化余量计分。相比先固定主链，富集面板的侧链输出从 27 增加到 29 条，真实专利图从 0 增加到 2 条。三个面板均无逐图完整结构命中变化，原合成集 7/47、侧链富集集 0/56、真实专利集 0/13。见 `output/molsight-residue-grounding.7ilCl9/joint-port-assembly-summary.json`。

在 56 张侧链富集测试图上固定参考残基中心，以完整立体结构评分。参考身份与参考连接重组为 56/56，仅预测身份为 23/56，仅预测主链与侧链连接为 0/56，两者均预测为 0/56。连接解码已获得真实单体的可用端口，仍未恢复任何完整结构。见 `output/molsight-residue-grounding.7ilCl9/sidechain-oracles-summary.json`。

在 56 张侧链富集图上提供参考中心和单体身份，按带端口的边逐一评分。联合解码恢复 228/537 条主链边（578 条预测）和 38/65 条侧链边（39 条预测）。仅把预测主链换为参考主链，完整结构从 0/56 升至 29/56。仅换成参考侧链则为 1/56。该诊断将主链识别确定为这个面板的首要瓶颈。见 `output/molsight-residue-grounding.7ilCl9/sidechain-link-errors-summary.json`。

用合并去重后的 371 张训练图重训主链头，以 100 张验证图选阈值，固定单体头、侧链头和联合端口匹配。56 张侧链富集测试图在参考中心与身份下，正确主链从 228/537 升至 499/537，完整结构从 0/56 升至 22/56。纯图像推理在同面板从 0/56 升至 2/56，原合成面板从 7/47 降至 6/47，真实专利环肽仍为 0/13。见 `output/molsight-residue-grounding.7ilCl9/enriched-backbone-assembly-summary.json` 和 `enriched-backbone-oracle-summary.json`。

以扩充后的 371 张训练图重训单体身份头，沿用坐标扰动、主链头、侧链头及解码阈值。在 111 张独立图像上逐图配对，原合成面板从 6/47 升至 9/47，侧链富集面板从 2/56 升至 8/56，真实专利面板仍为 0/13。合并去重的 98 张合成测试图中，1,409 个参考残基有 1,280 个同时定位及分类正确。见 `output/molsight-residue-grounding.7ilCl9/enriched-identity-assembly-summary.json` 和 `enriched-identity-paired.json`。

完整验证面板的 32 步对照组已完成。与初始化权重逐图配对，完整结构命中从 175/472 降至 170/472（新增 2，丢失 7）；下降来自主要多肽分组的 57/192 至 52/192。小分子保持 90/128，Markush 保持 0/64。含人工核验方向标签的实验组仍在运行。见 `output/molsight-reviewed-joint.hK4LJR/control-retention-paired.json`。

在同一 56 张侧链富集合成图上核对图像哈希和结构参考，初始 MolSight 字符解码命中 22/56，富集训练后的联合端口组装命中 8/56。共同命中 3 张，字符独有 19 张，组装独有 5 张。根据参考答案选取任一路径命中的上限是 27/56，尚未验证可部署的候选选择。见 `output/molsight-residue-grounding.7ilCl9/enriched-decoder-overlap.json`。

只在字符输出无法通过 RDKit 解析时使用组装候选。侧链富集面板上 15/56 张触发，恢复两张组装独有命中，完整结构从 22/56 增至 24/56，无丢失。其余三张组装独有命中的字符输出均可解析。两条路径的测试面板有样本重叠，该规则在真实专利图的收益尚未验证。见 `output/molsight-residue-grounding.7ilCl9/enriched-selector-validity.json` 和 `original-selector-validity.json`。

在同一 13 张真实专利头尾环肽图上重放 RDKit 解析失败回退。初始 MolSight 字符解码全部正常终止，6 张触发回退。字符、组装和回退后的完整结构均为 0/13。见 `output/molsight-residue-grounding.7ilCl9/patent-selector-validity.json`。

复查同批专利图的字符输出，5 条未通过 SMILES 语法解析，1 条只在 RDKit 化学净化时失败。其余 7 条虽可解析，但原子数、分子式和去立体连接图均与参考不符。该面板没有可仅靠立体修复恢复的字符候选。见 `output/molsight-residue-grounding.7ilCl9/patent-character-errors.json`。

在外部 IP5 的 24 张无位置变体图上，核对预测与图像哈希后，仅移除预测中的位置变体字段，保留 R 基和重复组。初始 MarkushGlyph 与第 32 步权重各有 6 张产生位置变体误报，但各只恢复 1 张完整结构，分别从 7/24 升至 8/24、8/24 升至 9/24。其余误报图还有其他结构差异。该消融利用了面板的参考标注条件。见 `output/m2s_markush_comparison_20261128/external-ip5.KfdyUc/position-ablation.json`。

外部 IP5 的 24 张图逐层评分。初始权重的基础图、保留立体但忽略别名的图、保留立体和原子别名的图、完整 Markush 分别命中 15、14、13、7 张；第 32 步分别命中 16、15、14、8 张。两版各有 6 张在带别名的立体图正确后仍因重复组或位置标注而失分。见 `output/m2s_markush_comparison_20261128/external-ip5.KfdyUc/layered-structure-errors.json`。

空 CXSMILES 扩展的等价修复使 IP5 的原子遍历重写对照从 69/72 升至 72/72。对照修复前后的评分器，核对清单、预测及图像 SHA-256，重放 IP5 和 USPTO 各两套 24 图预测，以及 M2S 三套 103 图预测。405 条预测的完整结构评分逐条一致，既有模型比较不受这处修复影响。见 `output/m2s_markush_comparison_20261128/empty-cx-score-replay.json`。

复算三个单重复组面板的候选排名。扩展枚举在 IP5 将候选覆盖从 45/156 提至 63/156，但 45 张共同覆盖中有 43 张排名下降；新增候选的正确排名从第 2 到第 122。候选预算为 10 时，旧枚举前十命中 32 张，扩展前十命中 30 张，取两份排序各前五只覆盖 22 张。扩大候选集合后仍需重新排序，同一评分下加宽或合并列表未改善小预算覆盖。见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/repeat-beam-coverage.json` 与 `repeat-split-beam.json`。

以阶段 MolNexTR `c296442e7f7d` 同一次 CPU 前向的原子分数和一键及两键候选，比较全组内外均值差、按组大小加权的均值差、跨边界相邻原子分数差。局部边界分数在 IP5 将首位从 0/156 提至 4/156、前十从 30/156 提至 36/156；M2S 前十从 8/18 降至 4/18，USPTO 从 3/17 降至 0/17。大小加权也未跨面板改善。该试验只评分单重复组成员，不涉及重复标签、多组或端到端图输出。见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/repeat-rerank-summary.json`。

将图桥枚举接到重复组重排试验，三套面板共 191 张图，其中 176 张有可评分的预测图和原子分数。在同一次前向生成的图上，逐图枚举集合与穷举完全一致，三种重排的正确边界名次也与原运行一致。176 张的累计枚举时间从 0.332 s 降至 0.061 s。这里只计 CPU 枚举时间。见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/fast-rerank-parity.json`。

将阶段 MolNexTR `c296442e7f7d` 的 M2S 图像推理结果直接流入重复组回放 CLI。18 张单重复组图的记录顺序及前十内正确边界名次逐张复现，首位命中 3 张，前十命中 8 张，另有 1 张保留错误状态。此命令输出候选供重排和诊断。见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/m2s-repeat-cli-verification.json`。

用 IP5 中可枚举出正确边界的 62 张图拟合候选排序，训练前按 RGB 像素和标准化基础图比对两套评估集并排除 1 条重叠项。排序仅使用原子成员分数、切边分数差和候选大小。M2S 前五从 3/18 升至 9/18，首位保持 3/18；USPTO 前五从 1/17 升至 5/17，首位从 1/17 升至 2/17。两套评估集此前用于启发式诊断，仍需新的盲测面板。这次只评估候选成员，未生成完整 Markush 输出。见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/fitted-repeat-ranker-transfer.json`。

将两种排序的前十重复组候选写回预测分子图，保留能从 Molfile 恢复的别名与立体化学，以固定 `n/HT` 序列化为 CXSMILES。18 张 M2S 单重复组中，17 张至少有一个可解析候选。完整结构首位两种排序均为 0/18，前十从均值差的 3/18 降至拟合排序的 2/18，虽然正确成员覆盖从 8/18 升至 10/18。诊断中仅供给参考重复标签和连接方式未增加命中。见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/complete-repeat-replay.json`。

只查看前十中有正确重复成员的 M2S 图。均值差的 8 张中，4 张带原子别名的图正确，保留立体后仍为 4 张，完整 Markush 为 3 张。拟合排序的 10 张依次为 3、3、2 张。两组在带别名的图这一层损失最大，立体化学未增加损失，完整重复或其他 Markush 字段各再损失 1 张。见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/repeat-complete-layered-errors.json`。

用基础图同构将 MolNexTR 的重复边界投影到归档 MarkushGlyph 的带别名图，只保留所有同构映射对成员集合一致的候选。18 张 M2S 单重复组图中，9 张可生成投影候选。原 MarkushGlyph 完整命中 10/18，两种排序投影后首个候选均为 1/18、前十内均为 5/18，且命中均已被原 MarkushGlyph 覆盖。这一组合没有增加完整结构覆盖。见 `output/m2s_markush_comparison_20261128/oriented_repeat_cuts/glyph-repeat-projection.json`。

按两路预测的规范化结果分层回放 USPTO-5719，核对清单与预测哈希并逐图对齐。OCSRGlyph 有 22 张不可解析，回退到 MolNexTR 只增加 1 张完整立体命中（5,362 → 5,363），无损失。两路完整立体结构一致的 3,984 张中，3,927 张正确；连接图一致但立体结构不同的 977 张中，Glyph 正确 865 张，MolNexTR 正确 3 张。连接图不同的 429 张中，Glyph 正确 305 张，MolNexTR 正确 25 张。见 `output/uspto5719_comparison_20261128/glyph-molnextr-consensus.json`。

分层复算 OCSRGlyph 在 USPTO-5719 的 357 个未命中：8 张参考不可评分，16 张是参考可评分但预测不可解析，196 张连接图错误，127 张连接图正确但四面体手性不符，10 张只在其他立体信息上不同。196 张连接图错误中 121 张元素组成不符，115 张重原子数不符，71 张片段数不符，三个属性可重叠。完整命中保持 5,362/5,719。见 `output/uspto5719_comparison_20261128/glyph-residual-errors.json`。

在 OCSRGlyph 的 196 张连接图错误中，75 张元素组成相同，53 张只缺原子，55 张只多原子，13 张两者都有。按图计，最常缺失的是 C（41 张）、O（29 张）、N（14 张），最常多识别的是 C（59 张）和 O（20 张）。这 196 张里 MolNexTR 有 25 张完整命中，主要来自 Glyph 只多原子（15 张）或只缺原子（8 张）；按参考分组是诊断，无法直接用于推理路由。见 `output/uspto5719_comparison_20261128/glyph-graph-element-errors.json`。

在 USPTO-5719 按专利号哈希拆分 106 个训练、40 个验证和 44 个测试专利。用训练中两路只有一路正确的 425 个分歧样本拟合逻辑回归，输入为两路预测的原子、键、片段、芳香性和手性等结构统计。728 张验证图上，启用结构路由的最佳阈值也没有新增命中，按并列时较少切换的规则选择仅保留解析失败回退。2,372 张测试图中切换 4 张，命中仍为 2,198/2,372。见 `output/uspto5719_comparison_20261128/small-molecule-selector-holdout.json`。

在相同专利拆分上，给结构路由加入原图尺寸、前景占比、包围框填充、连通块及其与预测大小差的交互项。校验了整份基准与预测哈希及逐图图像哈希。启用图像路由的最佳验证阈值新增 1 张、丢失 2 张，639/728 降至 638/728。冻结的验证选择仍只在解析失败时回退，测试为 2,198/2,372。此结果只约束这些低维图像统计。见 `output/uspto5719_comparison_20261128/small-molecule-image-selector-holdout.json`。

在完整 472 图验证面板上，含人工核验方向标签组与对照组的初始化预测逐条一致，包含预测字符串、终止状态和评分。两组使用同一初始权重和验证顺序。人工核验组已完成 32 次更新，最终验证尚在运行。见 `output/molsight-reviewed-joint.hK4LJR/paired-baseline-parity.json`。

完整验证实验的训练日志确认两组各完成 32 次更新，逐步的领域、图像数、图监督图像数、replay 数、分辨率和学习率一致。两组各累计 84 张图监督训练图和 18,281 个 teacher-forced token。实验组记录 306 条人工核验方向监督，按多肽、小分子、Markush、附件分别为 62、108、104、32，对照为零。按 token 加权的训练 NLL 为 0.23361 与 0.23366，最终自由解码分数尚在计算。见 `output/molsight-reviewed-joint.hK4LJR/reviewed-update-exposure-paired.json`。

完整面板两组的启动记录有 6 个运行时源码哈希不同。逐文件匹配提交后，差异涉及贪心解码、边评分优化、方向推理接口和紧凑 HELM 路径。两组 472 条初始化输出逐条一致，但最终结果仍应披露运行时差异，不能只凭这次训练宣称单变量因果。见 `output/molsight-reviewed-joint.hK4LJR/paired-runtime-source-differences.json`。

单候选解码的图像特征复用和省略非必要 token 对数概率合并做热身后 CUDA 配对。2 张 512 像素图、96 token 上限，各运行 3 次。新旧预测逐值一致，计时中位数为 2.524 s 与 2.555 s，范围重叠；增量峰值显存均为 436,323,328 字节。见 `output/molsight-reviewed-joint.hK4LJR/lean-decode-cuda-warm.json`。

实测同一验证权重在 512、768、1024 输入上的图像特征网格为 64×64、96×96、128×128。按 12 层、512 通道和 FP32 的交叉注意力 K/V 张量大小推算，四图批次仅交叉注意力缓存就分别约为 0.75、1.69、3.00 GiB。该估算不含模型、自注意力缓存或临时缓冲区。见 `output/molsight-reviewed-joint.hK4LJR/validation-cross-cache-shape.json`。

在同一验证权重上以 24-token 上限比较 FP32 与 BF16。512 输入的两张图均出现 token 或终止状态差异，768 输入的两张图均一致。BF16 的增量峰值显存在 512 输入从约 201 MiB 降到 109 MiB，在 768 输入从 451 MiB 降到 244 MiB。共享 GPU 上的 1024 输入比较因显存不足结束。BF16 未用于这次完整精度验证。见 `output/molsight-reviewed-joint.hK4LJR/validation-bf16-diagnostic.log`。

以控制组第 32 步权重配对验证 16 张图。512、768、1024 三档的逐张与四张批量耗时为 62.1/10.5、206.2/82.7、376.4/129.3 秒，运行在共享 GPU 上。13 张文本与终止状态完全一致；差异为 1 张 Markush、2 张多肽，其中 1 张改变终止状态。两种批量大小的完整结构命中均为 1/16。另按两个训练计划的源码哈希重建推理模块，用同一权重在 CPU 上回放 8 张 512 图（上限 48 token），输出和终止状态一致。见 `output/molsight-reviewed-joint.hK4LJR/batch-decode-score-parity.json` 和 `runtime-parity-checked.df8kHa/parity.json`。

将同一 16 张验证图按原单张及批量组合重放视觉编码器，16 张的 FP32 特征均有逐元素差异。三张端到端输出变化样本的特征最大绝对差分别为 0.0102、0.0134、0.0143。差异在解码前已经出现，尚需单图编码加批量解码来区分两个阶段对输出的贡献。见 `output/molsight-reviewed-joint.hK4LJR/encoder-batch-divergence.json`。

将完整验证两组的现有权重与同源码 train-only 配对运行逐张量比对。对照组第 16、32 步及人工核验组第 16 步各有 544 个模型张量，均与同组对应 checkpoint 完全一致。人工核验组最终 32 步权重仍待完整验证写出后核对。这将训练权重一致性与运行时解码一致性分别验证。见 `output/molsight-reviewed-joint.hK4LJR/training-run-weight-parity.json`。

在同源码的 32 步训练配对中，人工核验组与对照组的 284 个冻结图像编码器张量逐值相等。其余差异覆盖 255 个解码器张量和 4 个边分类头张量，最大绝对差分别为 0.0000769 和 0.000681。共享图像位置张量也一致。该比较说明监督已改变解码相关权重，指标收益仍以自由解码评估为准。见 `output/molsight-reviewed-trainonly.KulRLq/direction-supervision-weight-deltas.json`。

用逐图编码、批量解码重放两个有偏差的批次。6 张中全部复现逐图预测和终止状态，包括先前出现差异的 1 张 512 像素 Markush 图和 2 张 1024 像素多肽图。推理接口提供可选的 `encode_individually`。该样本尚不能证明完整验证集等价。见 `output/molsight-reviewed-joint.hK4LJR/single-encoder-batched-decoder.json`。

完整逐图编码重放中，抽取最先出现的四个历史预测差异，用当前运行时和同一第 32 步对照权重逐张重放。四张的文本与终止状态均和当前逐图编码加批量解码一致，均与历史记录不同。该抽查把这四个差异与批量解码区分开，尚未定位引起历史差异的具体运行条件。见 `output/molsight-reviewed-joint.hK4LJR/hybrid-disagreement-attribution.json`。

独立回放最初沿用默认 CUDA 设置，历史训练验证则启用确定性算法并禁用矩阵乘法和 cuDNN TF32。用同一当前代码与权重恢复训练验证的整组设置后，四张差异样本逐张重解全部与历史输出一致。保留旧回放的部分结果，并在训练设置下重启完整逐图编码、批量解码对照。该试验未单独归因到其中某个开关。见 `output/molsight-reviewed-joint.hK4LJR/hybrid-deterministic-attribution.json`。

四张历史输出差异样本逐张复跑时，只将 `torch.backends.cudnn.allow_tf32` 设为 false，保留其他默认 CUDA 设置，也全部复现历史文本和终止状态。关闭 cuDNN TF32 对这四张已足够。见 `output/molsight-reviewed-joint.hK4LJR/hybrid-cudnn-tf32-attribution.json`。

对人工方向权重的楔键活动分数，在 21 张独立验证图上选定分数取反和单一阈值。在 124 张测试图的参考键上，AUROC 为 0.705，恢复楔键 682/821，正确排除普通单键 1,068/2,056，平衡准确率 67.5%。这说明当前边分数含有可校准的反向信号，但近一半普通单键会被误判。该诊断使用参考序列与键端点，未预测楔键实虚或完整结构。见 `output/molsight-reviewed-trainonly.KulRLq/validation-calibrated-wedge-detection.json`。

用同一 21 图验证集为对照权重独立校准楔键分数，也选择取反。124 图测试上，对照 AUROC 0.730、平衡准确率 71.0%，人工核验组为 0.705、67.5%。方向监督组额外检出 28 条楔键，同时多误报 212 条普通单键。这个参考键端点诊断未显示人工核验组优于校准后的对照。见 `output/molsight-reviewed-trainonly.KulRLq/control-validation-calibrated-wedge-detection.json`。

普通单键对照沿用原 630 图 replay 采样，采样哈希一致。预检两步完成，但普通单键首次进入第 7 步，预检只覆盖楔键。按 32 步实际采样表重放，预计两组均接收 306 个有向楔键目标，新增监督组另接收 980 个有向普通单键目标。见 `output/molsight-reviewed-plain.kPyyKb/drawing-training-exposure.json`。

普通单键组的 630 条标注全部重新与已验收图侧车对齐，端点和双向目标数一致。仅楔键对照组的 32 步权重与上一轮同样监督的 544 个张量逐值相等。两条新训练臂的初始化、采样和运行时哈希相同，只有方向标注文件及输出位置不同。见 `output/molsight-reviewed-plain.kPyyKb/drawing-target-sidecar-verification.json` 和 `wedges-control-parity.json`。

仅楔键和增加普通单键的两组均完成同序 32 步，后者实际使用 980 个有向普通单键目标。124 张参考序列留出图上，楔键检出 AUROC 从 0.29538 到 0.29550，三个单键类别条件下楔键实虚正确从 442/821 到 446/821，两组普通单键均为 0/2,056，完整七类选择均为 0/2,877。这个训练预算未解决普通单键分类。自由解码对照另行运行。见 `output/molsight-reviewed-plain.kPyyKb/direction-comparison.log`。

复查普通单键试训的训练样本覆盖。32 张带人工绘图标注的采样图中，仅 3 张含核验普通单键，980 个有向普通单键目标全部来自这 3 张图。带人工标注图的楔键数占正边数的中位数约为 4.7%，绘图损失仍按全部正边归一化。计数集中在少数图，需在匹配对照中提高覆盖，才能评估普通单键监督的潜力。见 `output/molsight-reviewed-plain.kPyyKb/drawing-loss-exposure.json`。

新对照将两组 replay 池都限制到 87 张含核验普通单键的训练图（86 个结构分量），其他采样及配置相同。按 32 步重放预计普通单键覆盖从旧试验的 3 张增至 26 张独立结构图，每步至少一张，合计 10,032 个有向普通单键目标。两组均预计接收 2,052 个有向楔键目标。两组和留出评估已排队。见 `output/molsight-drawing-coverage.xPQkKA/expected-exposure.json`。

普通单键试验的仅楔键对照与早前人工楔键组使用逐值相等的权重。在对齐样本 ID、参考结构与输入尺寸的 32 张开发图上，本次确定性 CUDA、禁用 TF32、逐图编码的运行与早前回放相比有 5 条预测文本和 2 条终止状态不同。解析成功、字面精确和结构精确的判定逐图一致。普通单键的结构收益以本次同设置的两组结果为准。见 `output/molsight-reviewed-plain.kPyyKb/wedges-pilot.json` 与 `output/molsight-reviewed-trainonly.KulRLq/reviewed-pilot.json`。

在相同解码设置下比较有无 980 个普通单键目标的两组。32 张开发图里完整命中均为 13 张，逐图无新增或丢失。普通小分子为 5/6，两类多肽共 5/14，Markush 为 0/6，带连接位点的分子为 3/6。只有一张 Markush 的预测文本变化，解析及终止状态逐图一致。该结果适用于普通单键监督集中在 3 张训练图的这轮试验。见 `output/molsight-reviewed-plain.kPyyKb/pilot-paired.json`。

扩大覆盖的两组完成 32 步，采样哈希及逐步监督计数与计划一致。两组各使用 2,052 个有向楔键目标，普通单键组另外使用 10,032 个有向目标。留出参考键评测和 32 张开发图自由解码复用前一轮的评测口径。见 `output/molsight-drawing-coverage.xPQkKA/verified-exposure.json`。

扩大覆盖后在同一 124 张留出图上评估参考键。87 张 replay 图与留出图的记录 ID、结构分量、图像 SHA-256 和参考 SMILES 均无重叠。三个单键类别内，仅楔键组正确区分实虚楔 417/821、普通单键 0/2,056；增加普通单键监督后，2,877 条参考键全部预测为普通单键，普通单键 2,056/2,056、实虚楔 0/821。楔键分数 AUROC 从 0.321 降到 0.282，两组完整七类判定均为 0/2,877。该评测提供参考序列和键端点。见 `output/molsight-drawing-coverage.xPQkKA/direction-comparison.log` 与 `direction-split-overlap.json`。

扩大覆盖后的自由解码在同一 32 张开发图上仍为两组 13/32，逐图无新增或丢失。发现集环肽 0/4、专利大环肽 0/3、发现集线性肽 3/4、Markush 0/6。只有一张 Markush 和一张专利大环肽的输出文本变化，终止状态一致。见 `output/molsight-drawing-coverage.xPQkKA/pilot-paired.json` 与 `paired-pilot-strata.json`。

同一采样、初始权重及标注下，将普通单键的条件分类权重设为 0.2。32 步仍使用 10,032 个有向普通单键和 2,052 个有向楔键目标。124 张留出图的参考键诊断中，权重 0.2 的普通单键为 0/2,056、实虚楔为 426/821、楔键检出 AUROC 为 0.303。仅楔键组分别为 0/2,056、417/821、0.321，普通单键权重 1.0 时分别为 2,056/2,056、0/821、0.282。降权将预测从全普通单键切回全楔键，三组均未同时识别两类，完整七类均为 0/2,877。见 `output/molsight-plain-weighted.NDjULB/direction-comparison.log`。

控制组第 32 步权重的确定性回放完成。沿用逐图编码，512 和 768 输入每批最多 4 张，1024 输入每批最多 2 张。前 456 张在进程中断前保存，按原批次续跑其余 16 张。472 张的样本 ID、预测文本、终止状态和结构判定均与历史逐张验证一致，完整命中仍为 170/472。共享 GPU 运行有中断，未做完整集的同负载计时对照。见 `output/molsight-reviewed-joint.hK4LJR/deterministic-hybrid-validation.json`。

人工核验楔键组与对照完成 32 步及同一 472 张验证图的自由解码。两组初始预测完全一致，均命中 175 张。第 32 步对照组为 170/472，人工核验组为 169/472，逐图无新增命中，仅丢失一张小分子。两组均命中 52/192 张多肽、5/24 张发现集多肽，Markush 为 0/64。九张图的预测文本有差异，终止状态均一致。人工核验组最终权重与同设置 train-only 复现实验的 544 个模型张量逐值相等。见 `output/molsight-reviewed-joint.hK4LJR/paired-validation.json` 与 `reviewed-final-weight-parity.json`。

在 472 图验证中，单独复核 63 张专利大环肽的失败阶段。两组均有 58 张正常结束、31 张可解析，但去除立体标注后仍没有连接图匹配。37 张其余专利头尾环肽中，两组均有 6 张完整命中，另有 3 张去立体连接图匹配。7 张发现集环肽中，两组均有 2 张去立体连接图匹配，完整命中为零。大环子集的主要损失发生在解析及连接图恢复阶段。见 `output/molsight-reviewed-joint.hK4LJR/long-peptide-failure-stage.json`。

专利大环肽的 31 条可解析预测均含至少一个 12 元环，且两组逐图的重原子数、键数、组分数及 RDKit 对称最小环集中的最大环大小一致。相对参考，最大环大小只匹配 2/31，重原子数匹配 0/31，其中 21 条偏少、10 条偏多。重原子数中位比值为 0.942。已能闭环的条目仍存在环周长度与分子规模误差。见 `output/molsight-reviewed-joint.hK4LJR/long-cycle-topology.json`。

在原生 512 像素的全部 9 张专利大环肽验证图上，将同一图像升到 768 像素，用人工核验组第 32 步权重和确定性设置逐张重放。正常结束由 9/9 到 8/9，可解析由 5/9 到 4/9（新增 1、丢失 2）。完整结构和最大环大小命中均为 0/9。在两种尺寸都可解析的 3 张图上，预测最大环从全部偏大变为全部偏小。该组没有观测到单纯上采样的完整结构收益。见 `output/molsight-reviewed-joint.hK4LJR/long-cycle-upscale-comparison.json`。

按冻结数据的 token ID 复核大环肽目标长度，计入起止符。3,418 张训练图的目标为 464–890 token，中位数 670；63 张验证图为 523–849，中位数 698。五条未生成 EOS 的验证预测对应目标为 533–777 token，均低于 2,048 上限。其余 58 条正常结束的输出中，27 条不可解析、31 条可解析但连接图错误。见 `output/molsight-reviewed-joint.hK4LJR/validation-target-token-length.json`。

在同一 63 张专利大环肽图上向联合模型边头提供参考 token 和原子索引，单独检验无向连接关系。已核对两组参考端点，合计 19,457 条参考键。每图按边存在分数取与参考键等量的候选，对照组命中 250 条、人工核验组命中 249 条，无一张恢复全部边。阈值 0.5 时两组均选择 2,763,942 对原子，真阳性均为 19,457 条。该诊断使用参考原子，当前边头仍不能可靠恢复大环肽连接图。见 `output/molsight-reviewed-joint.hK4LJR/long-cycle-reference-edge-summary.json`。

按训练计划的采样哈希重建人工核验组 32 步，并逐步核对实际图监督计数。128 次主批次样本中，84 次带连接图监督，其中 62 次是完整小分子，8 次是专利大环肽且来自 8 张不同图，27 次 Markush 均只有字符监督。当前大环边头结果对应这 8 张图的训练暴露。见 `output/molsight-reviewed-joint.hK4LJR/graph-supervision-exposure.json`。

冻结联合模型的编码器和字符解码器，从第 32 步对照权重出发，仅训练边头。128 张专利大环肽训练图来自 128 个不同结构分量，与验证分量不重叠。固定 63 张验证图并提供参考 token 和原子索引，每图取与参考键等量的候选。命中由初始 250/19,457 到第 32 步 197/19,457，再到第 128 步 810/19,457，三者均无完整连接图。第 128 步在 0.5 阈值下仍选择 1,387,735 对原子，其中 17,070 条为真阳性。扩覆盖改善了边排序，现有边头仍无法用于端到端图恢复。见 `output/molsight-long-ring-edges.yurP6w/summary.json`。

用第 128 步边头在同一 63 张验证图上替换图像。每种分辨率内循环置换图像，参考 token 和原子索引保持逐图一致。每图取与参考键等量的候选后，命中从正确图像下的 810/19,457 降到错配图像下的 774/19,457，33 张下降、22 张上升、8 张持平。错配后仍保留大部分排序命中，当前边头在这个参考序列诊断中只显示有限的图像依赖。见 `output/molsight-long-ring-edges.yurP6w/shuffled-image-comparison.json`。

在相同 63 张大环肽图的参考序列诊断中，按两个原子在参考 SMILES 中相隔的 token 数由近到远排序，每图取与参考键等量的候选，对截断处的并列分数取期望。该序列基线命中期望为 11,688/19,457，训练 128 步的边头为 810/19,457。参考 SMILES 的书写顺序提供了强连接先验。后续边头对照应同时报告近邻和远距边，以区分序列先验和图像带来的收益。见 `output/molsight-long-ring-edges.yurP6w/token-distance-baseline.json`。

在 63 张验证图上将参考原子对按 32 token 的间距分层，在每个样本和层内取与参考键等量的候选。正确图像和同分辨率错配图像在近距层分别命中 3,818/19,390 和 3,703/19,390，远距层均为 0/67。在这个参考序列诊断中，正确图像的可见收益集中在近距候选。见 `output/molsight-long-ring-edges.yurP6w/distance-strata-summary.json`。

保持初始权重、128 张训练图及样本顺序，改用分距离的成对排序损失。每组正边与最高分负边比较，近距和远距项等权。第 128 步在参考序列诊断中，远距命中由 0/67 到 34/67，错配图像时为 7/67。近距命中由 3,818/19,390 降至 2,188/19,390；不分层的全图排序由 810/19,457 降至 283/19,457。该方向可作为远距专用分数研究，完整结构收益仍待自由解码验证。见 `output/molsight-ring-edge-ranking.ZhsXVm/summary.json`。

合并 9 张原生 512 像素大环肽的两组贪心输出与同图 768 像素输出，共有 18 条逐图去重候选，覆盖 6 张有可解析输出的图。即使使用参考答案为每图挑选，去立体连接图和完整结构均为 0/9。另对按 ID 固定选出的 3 张图各以温度 0.3 采样三次，9 条候选全部终止、5 条可解析，去立体连接图与完整结构均为零。现有候选池未提供可由远距分数重排恢复的命中。见 `output/molsight-reviewed-joint.hK4LJR/long-cycle-available-candidate-oracle.json` 与 `output/molsight-ring-free-candidates.RkuvOv/summary.json`。

在同一 9 张原生 512 像素大环肽图上，用人工核验组第 32 步权重跑束宽 5。45 条候选均自然生成 EOS，逐图文本无重复，43 条可解析。至少有一条可解析输出的图由贪心的 5/9 增至 9/9。全部候选的去立体连接图及完整结构仍为 0/45。见 `output/molsight-ring-beam-full.PIxUBu/summary.json`。

固定每域按记录 ID 取前 6 张 512 像素验证图，比较同权重的贪心与束宽 5。小分子完整结构为贪心 5/6、束搜索首位 4/6、任一候选 4/6；发现集多肽为 2/6、1/6、2/6；Markush 完整标注均为 0/6。三组各产生 30 条正常结束的束候选。该开发样本不支持以束搜索直接替换贪心作为通用策略。见 `output/molsight-beam-multidomain.9dHzvY/summary.json`。

在 6 张发现集多肽图的自由候选上，用远距边头给候选自身的远距键打分。4 张图至少有一条候选可对齐并含远距键。仅按边分数重排后完整命中为 1/6，与束搜索首选同分；逐图新增 1 张、丢失 1 张。贪心为 2/6。该开发样本未显示单独使用远距边分数的净收益。见 `output/molsight-beam-multidomain.9dHzvY/distant-rerank.json`。

在同一 6 图候选池中，对每条可评分候选分别使用正确图像和同分辨率错配图像，按远距键分数差重排。正确图像的分数逐条复现上一轮。差分改变 1 张图的首选，但该图两次均未命中。完整命中仍为 1/6。见 `output/molsight-beam-multidomain.9dHzvY/distant-rerank-image-contrast.json`。

复核空间监督数据源。已准入的 visible v7 有 2,396 张合成环肽训练图带坐标与目标文件，其中 268 张属于专利风格大环子集。另一份 637 张真实图的坐标全部是小分子伪标签。真实多肽候选清单 232 张均无坐标或目标文件。现成坐标监督可支撑合成图训练，真实多肽坐标仍缺独立标注。见 `output/molsight-coordinate-coverage.s7FbjA/summary.json`。

像素图分支从同一冻结 backbone 启动，两组逐步使用相同的 128 个训练样本，其中 18 个是专利风格大环，16 个启用图读取损失。对照使用普通损失，实验组加入中心召回和困难原子损失。194 张合成验证图上，两组均无可解析或完整匹配。66 张环肽的原子定位命中为对照 7,637/8,634、实验 6,454/8,634；9 张专利风格大环为 2,301/2,870 与 1,671/2,870。两组 EMA 在该步均未输出原子。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/paired-validation.json`。

第 128 步普通损失组的 194 张留出失败中，130 张因预测芳香键与端点原子状态冲突，62 张违反原子价态，2 张会改变预测原子状态。加权组相应计数为 156、35、3。从普通损失组第 128 步原始权重续训，重建优化器并沿用数据游标，计划追加 768 步验证定位改善能否转化为可解析图。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/assembly-failures.json`。

对第 128 步 66 张环肽的组装前原始图计数。参考平均度为 2.10，普通损失组预测为 5.52，加权组为 3.04。普通组的 7,869 条预测芳香键中 1,006 条至少一端预测为非芳香；加权组相应为 1,148/2,854。加权后连接过密有所缓解，但芳香端点冲突增加，且两组完整命中均为零。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/edge-density-000128.json`。

普通损失组续训 384 步后，以同一 194 图验证集逐图比对。66 张合成环肽的原始权重由无可解析输出增到 4 张可解析、3 张完整命中，原子定位由 7,637/8,634 到 8,559/8,634。9 张专利风格大环的原子定位由 2,301/2,870 到 2,827/2,870，仍无可解析输出。小分子和线性肽的完整命中仍为零。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/extended-validation.json`。

续训第 384 步的 EMA 权重在合成环肽上定位 8,305/8,634 个原子，完整匹配为零；同一步原始权重为 8,559/8,634 和 3/66。将原始权重导出后，用固定真实专利大环候选的 15 张原图做只读推理，15 张均不可解析，完整命中为零。逐图校验图像哈希并确认推理未修改模型。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/real-384/report.json`。

追加 768 步完成。匹配同一 194 张合成验证图，原始权重完整命中 56 张，其中小分子 6/64、线性肽 29/64、环肽 21/66。9 张专利风格大环定位 2,856/2,870，仍无可解析结构。EMA 完整命中 0/194。两种权重在同一 15 张真实专利大环候选图上均为 0/15 可解析、0/15 完整命中。第 384 步的真实图失败主要来自价态（11/15），其余为单端口可见组度数（3/15）及芳香状态（1/15）。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/extended-validation.json` 与 `real-768/report.json`。

在 9 张合成大环上向第 768 步原始权重提供参考可见原子坐标。元素正确 2,866/2,870；3,008 条参考边中找回 3,003 条，其中 2,945 条键类别完全正确。共预测 3,017 条边，9 张仍无可解析结构。即使原子点位给定，少量边和状态误差仍足以破坏整图。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/oracle-locations-768.json`。

在相同 9 张合成大环的参考坐标上单独替换监督。只替换原子状态（含元素、氢数、芳香性和可见组）后可解析 1/9、完整命中 0/9。只替换参考边及双键立体标注后仍为 0/9。两类同时替换恢复 9/9 完整结构，验证了组装路径在正确监督下可用。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/oracle-factorial-768.json`。

同一 15 张真实候选中，最终第 768 步原始权重有 13 张因价态被拒绝、1 张因芳香状态冲突、1 张因单端口组度数错误。该权重用作下一对 256 步实验的共同起点，比较普通损失与权重 0.2 的原子度数、价态和芳香一致性损失。见 `output/molsight-spatial-coordinate-pilot.M17ZxO/real-assembly-errors.json`。

同一权重、训练样本与顺序下追加 256 步。加入权重 0.2 的度数、价态和芳香一致性损失后，原始权重完整命中由 63/194 降至 56/194。小分子增加 1 张，线性肽新增 6、丢失 11，环肽新增 4、丢失 7。两组 EMA 均为 54/194，两种权重下的 9 张合成大环均未命中。另将两组原始权重逐图复跑 15 张真实专利候选，均为 0/15 可解析。见 `output/molsight-spatial-consistency.ylUYrR/paired-validation.json` 与 `raw-gains.json`。

用普通损失组第 256 步原始权重，在同一 15 张真实专利大环候选图上改变推理分辨率。512、768 和 1024 像素均为 0/15 可解析、0/15 完整命中。改变输入尺度未解决这组真实图的组装失败。见 `output/molsight-spatial-consistency.ylUYrR/real-resolution-failure-summary.json`。

已准入的 268 张专利风格大环训练图来自 67 个不同结构分量，每个结构有四种视图。普通损失组的三段训练中，实际参与图读取损失的该类样本共 135 次，覆盖 57/67 个训练分量。9 张同类验证图来自 9 个独立分量，与训练分量无重叠。后续扩充时以结构数和实际暴露计量。见 `output/molsight-large-ring-identity-coverage.FW8mJ6/summary.json`。

复核已有专利风格大环渲染池。在 500 个候选结构中，492 个至少有一张通过 768 像素输入质量检查的图。按去立体连接图排除当前像素训练及验证清单的环肽后，剩 479 个独立候选。渲染及审查清单的训练准入标志为 false，因此这些图尚未计入训练。见 `output/molsight-rendered-ring-pool.CnOgRD/summary.json`。

479 个独立大环候选均至少有一张 768 像素图通过独立 SVG 审查及输入筛查。逐结构导出一张图，全部通过图像哈希、分子身份、坐标范围、可见立体化学往返与上下文长度检查。共导出 479 条带坐标及键标注的候选，供后续准入检查。见 `output/molsight-ring-render-audit.XK1f0z/export-verification.json`。

将 479 条坐标候选按规范异构 SMILES 对齐至已准入的专利语料分割。395 个结构只进入训练候选清单，30 个属于验证分割，54 个属于测试分割。对 395 个训练候选再排除与这批验证及测试候选相同的去立体图，计数不变。见 `output/molsight-ring-render-audit.XK1f0z/admitted-source-join.json`。

从已准入专利训练源重渲染 395 个大环，全部通过来源图像哈希、原子顺序与立体化学往返及坐标几何核验。新增结构与该来源全部肽类验证、测试分割的去立体图及结构分量不重叠。新清单含 7,517 条训练记录，原 194 条像素验证记录逐条一致。现有 VisibleDataset 在 512 像素下成功读取抽查的八条新增样本。见 `output/molsight-spatial-ring-expansion.NNhHc9/summary.json` 与 `loader-verification.log`。

扩充坐标语料后，以同一权重、配置及 256 步预算训练。两组各有 127 次环肽更新，扩充组实际使用 28 个新增结构、各一次。194 张合成验证图上，原始权重完整命中从 63 到 57，EMA 从 54 到 56，9 张专利风格大环均未命中。扩充组原始权重在同一 15 张真实专利候选仍为 0 张可解析。见 `output/molsight-spatial-ring-expansion.NNhHc9/paired-expansion.json` 与 `real/report.json`。

用对照及扩充组的原始权重，在同一 9 张合成大环图上以 512 和 768 像素对照。扩充组原子定位召回率从 98.95% 到 99.44%，对照组从 99.20% 到 99.58%。四组均为 0/9 可解析、0/9 完整命中。见 `output/molsight-spatial-ring-expansion.NNhHc9/paired-synthetic-resolution.json`。

大环专项对照完成。各 108 个专项更新覆盖原语料 51 个和扩充语料 93 个独立分量，其中扩充组有 81 个新增分量；全部更新共覆盖 88 个新增分量。按 194 张同图验证，原始权重完整命中由 53 到 36，EMA 由 55 到 54。9 张合成大环及 15 张真实专利候选，两组均无可解析输出。扩大实际覆盖仍未改善该大环子集的组装。见 `output/molsight-spatial-focused-rings.etMroJ/paired-expansion.json` 与 `real-expanded/report.json`。

### M2S 候选覆盖

对齐同一份 M2S 清单的哈希、103 个样本 ID、参考标注分层及逐图基线评分。初始 MarkushGlyph、原子标注试训和同源对照的候选并集覆盖 64/103 张完整结构和 77/103 张基础图。加入第五轮 MolNexTR 与联合 MolSight 后，完整结构仍为 64/103，基础图增至 79/103。相对初始 MarkushGlyph 新覆盖的五张完整结构中，三张已有正确基础图，两张同时修复了基础图。五路候选全部未命中的 39 张中，15 张至少有一个正确基础图，24 张连基础图也未命中。带可变位置的 29 张中仅覆盖 11 张完整结构。这些计数用参考答案选取候选，只用于定位生成瓶颈。逐图结果见 `output/m2s_markush_comparison_20261128/verified_candidate_union.json`。

### MolNexTR 联合训练的可变位置监督

重新计算 `molnextr-joint-scale.UDmEZB` 训练 CSV 与重复组 JSONL 的 SHA-256，两者均与启动审计一致。233,895 条序列目标均为无 CX 扩展的 SMILES，6,081 条重复组旁路记录也都没有 `m:`。加载器从该旁路读取组内原子成员，位置锚点及候选连接原子没有进入损失。现有 MarkushGlyph 训练档案中有 896 张本地可读图携带 1,558 条位置变体。这批标签按目标表达式的原子顺序索引，接入坐标解码器前需验证与坐标、边表索引的对应关系。计数及输入哈希见 `output/m2s_markush_comparison_20261128/joint-scale-position-supervision.json`。

从 MarkushGlyph 训练档案导出 896 张图的 1,558 条位置变体。原子序号与同条标准 CXSMILES 的原子图对应，每条记录均核验了锚点度数和候选原子索引。896 张图的 SHA-256 互异，与 M2S 的 103 张图无精确图像重合。导出工具为 `training/molsight_runtime/export_markush_positions.py`，产物为 `output/m2s_markush_comparison_20261128/glyph_position_graphs.jsonl`。导出提供图拓扑和位置标签。图像中的原子坐标仍需另外取得并核验。

对初始 MarkushGlyph 在 M2S 含可变位置的 29 张图复评。逐图核对清单、预测分片及图像哈希。移除预测与参考的 `m:` 标注后重新解析，保留其他标注及立体化学。严格命中由 11 增至 13，仅样本 11 和 83 可由位置标注修复独立挽回。其余 16 张含 12 张基础图错误及 4 张基础图正确但仍有其他差异。在同批样本上，完整位置模型的收益应与基础图及其余标注分别评估。见 `output/m2s_markush_comparison_20261128/m2s_position_only_ablation.json`。

将 896 张位置标注图按源 ID 与 USPTO-MOL-M-54K 固定快照 `e90868c` 连接，逐图核对源像素。以相同方式感知芳香性后，564 张的描画坐标图与导出的原子身份和边索引一致。使用现有 OCR 锚点与键笔迹配准工具，489 张通过阈值，共保留 776 条位置变体。408 张使用多锚点拟合，81 张使用单锚点和键笔迹搜索。其余样本未加入坐标导出。这里的坐标是经图像配准推得的标签，尚未人工复核。逐图产物及拒绝计数见 `output/m2s_markush_comparison_20261128/glyph_position_image_pose_registered*.json*`。

分配准方法固定抽取 12 张叠图，核对锚点与候选连接点。可变位置锚点常落在环内，表示示意连线终点，需在视觉监督中与普通原子中心分别处理。单锚点样本 17160 的右侧五元环候选有明显残差，说明整体键笔迹通过仍可能漏掉局部错位。叠图和统计见 `output/m2s_markush_comparison_20261128/glyph_position_registration_review.*`。

增加可变位置候选端点的局部笔迹评分。排除示意锚点的边，按图中键长中位数归一化，在每个候选原子附近检查键笔迹，并检查候选集合内部各键。在 0.12 阈值下保留 394 张的 620 条位置记录。已知偏移样本 17160 得分约 0.097，仍会通过 0.12，低于其得分的 0.08 阈值可剔除该样本。分数与标记见 `output/m2s_markush_comparison_20261128/glyph_position_pose_local_edges.jsonl`。现有抽检规模仅支持诊断，阈值尚未在独立人工标注集上校准。

在固定的 101 条位置验证标签上，逻辑回归使用已配准的虚拟锚点、候选原子坐标和已知图拓扑。完整集合命中为 90/101，仅坐标为 1/101，仅拓扑为 3/101。冻结训练模型，仅沿图像坐标轴移动虚拟锚点。以图内中位键长计，四个方向上的偏移 0.1 对应 88–92 条完整命中，偏移 0.25 对应 85–90 条，偏移 0.5 对应 51–63 条。该消融只扰动锚点，候选原子及图拓扑仍来自配准参考。结果见 `output/m2s_markush_comparison_20261128/glyph_position_offset_*.json`。

在相同的 262/59 张分子图划分上训练虚拟锚点检测器。输入为已配准图中的一度节点、邻接关系及其相对环的位置。验证集中 101 个通过局部核验的锚点全部检出，另有 3 个误报及 10 个未评分检测。将预测锚点直接传给候选集合分类器，精确恢复 90/101 个集合，49/59 张图的所有可评分锚点和集合同时正确。此验证集每张图均有至少一个可变位置标注。仍需用无可变位置的图评估整图误报，用模型预测的图和坐标评估端到端性能。见 `output/m2s_markush_comparison_20261128/glyph_position_anchor_baseline.json`。

冻结锚点检测器，在 35 张无可变位置标注且通过图像配准的 Markush 图上评估，整图误报为 0/35，原 59 张正例的逐图指标一致。负例与训练及验证正例的图像哈希和基础分子图均无重合。该结果限于已通过配准的负例。逐图检测见 `output/m2s_markush_comparison_20261128/glyph_position_negative_baseline.json`。

以 MolNexTR 第六轮 `9cb706aec5a1` 从原图解码同一批 59 张位置正例和 35 张负例。核对样本 ID 和图像哈希。正例基础图命中 29/59，42 张的解码原子及边索引与生成 molfile 一致，可供位置分类器读取。冻结坐标和拓扑基线直接读取预测图，共在 15 张正例上产出锚点候选。负例有 29 张可读取索引，2 张误报，共 3 个锚点。正例的候选数量只表示模型有输出，尚未做预测图到参考图的锚点身份评分。逐图结果见 `output/m2s_markush_comparison_20261128/molnextr_position_panel_results.json`。

在 59 张位置正例中，29 张基础图正确且可建立分子图同构。若有多个同构，仅按预测与参考坐标的几何误差选映射，选择过程不读取位置标签。按全部 101 条参考计，MolNexTR 原图预测接冻结分类器命中 8 个正确锚点、2 个完整集合，1/59 张的全部可评分位置同时正确。在相同的 29 张图和同一映射上替换为配准参考坐标，分别增至 42 个锚点、40 个完整集合、27/59 张。该替换使用参考数据，用于量化正确基础图条件下的坐标误差。逐图结果见 `output/m2s_markush_comparison_20261128/molnextr_position_panel_aligned*.json`。

固定同一批 MolNexTR 输出、分类器和参考原子映射。恢复白边裁剪及 5 像素补边的坐标变换后，正确锚点从 8 增至 12，完整集合从 2 增至 6。再用键笔迹距离对预测坐标做幅度受限的局部优化，正确锚点为 14，完整集合仍为 6。正例分母为 101 个可评分位置，两种坐标处理均有 3/59 张整图位置正确。笔迹优化对完整集合的增益还未得到验证。逐图结果见 `output/m2s_markush_comparison_20261128/molnextr_position_panel_pose_*.json`。

在相同的裁剪校正、预测图和原子映射上分角色替换坐标。按 101 条参考计，原始预测命中 12 个锚点、6 个完整集合。只替换虚拟锚点坐标后为 25、12，只替换其余原子为 9、4，两类都替换为 42、40。混用参考与预测坐标会保留两者之间的空间残差，这组干预说明虚拟锚点值得单独监督，同时也需要改善普通原子坐标。见 `output/m2s_markush_comparison_20261128/molnextr_position_pose_role_*.json`。

只在 262 张训练图上加入独立高斯坐标扰动，每图使用原坐标及四份固定种子扰动坐标。验证固定为原始 MolNexTR 预测和裁剪校正。以中位键长计，标准差为 0、0.15、0.30 时，101 条中的完整集合分别为 6、6、8，59 张正例中整图位置命中为 3、3、5。0.30 对照的正确锚点和负例误报与无扰动对照相同，分别为 12 个和 2/35 张。该小幅收益仍需独立复验。见 `output/m2s_markush_comparison_20261128/molnextr_position_jitter_*.json`。

以第六轮 MolNexTR 解码 262 张训练图。119 张的基础图正确且索引可对齐，共有 157 条位置。等量对照各在原训练集追加这 119 张，唯一变化是追加记录使用配准参考坐标或裁剪校正后的解码坐标。后者在固定原图验证上将正确锚点从 12 提至 36，完整集合从 6/101 提至 11/101，整图命中从 3/59 提至 6/59。35 张负例的整图误报从 1 增至 3。两组追加记录已逐字段核对，只有坐标不同。见 `output/m2s_markush_comparison_20261128/molnextr_position_training_matched/`。

对相同追加样本分别切换锚点检测器和候选集合分类器的训练坐标。两者均用参考坐标，正确锚点及完整集合为 12、6。仅检测器使用解码坐标为 36、6，仅集合分类器使用解码坐标为 12、8，两者都使用则为 36、11。仅替换集合分类器时，35 张负例仍只在 1 张上产生锚点误报，整图位置命中从 3/59 增至 5/59。四组结果使用相同预测与数据划分，见 `output/m2s_markush_comparison_20261128/molnextr_position_training_matched/results_*.json`。

按分子图感知的环检查参考集合，训练为 380/390，验证为 100/101。冻结解码坐标训练出的检测器与成员分类器，将逐原子阈值改为优先选择平均分为正的最高分环。固定 94 张原图的预测与映射，完整集合从 11/101 增至 23/101，整图位置命中从 6/59 增至 13/59，正确锚点仍为 36，35 张负例的 3 张锚点误报也不变。该结果来自以环为主的同一验证集，其他位置模板的泛化尚未核验。见 `output/m2s_markush_comparison_20261128/molnextr_position_training_matched/results_decoded_*_sets.json`。

在官方 M2S 全部 103 张图上以第六轮 MolNexTR 重跑解码，核对参考标签和图像哈希。29 张有可变位置，56 条参考集合中 55 条为单个完整环。仅 12/29 张位置正例的基础图正确。在基础图同构下评判位置集合，逐原子解码与整环解码分别恢复 14/56 与 18/56 条，整图位置为 6/29 与 8/29。74 张无位置标注图中，两组均有 7 张产生锚点误报。此评分只比较基础图与可变位置，不计其他 Markush 标注，基础图的同构对称性由评分器等价处理。逐图参见 `output/m2s_markush_comparison_20261128/official_m2s_positions_*_score.json`。

过滤空候选集合后，官方 M2S 的位置命中维持 18/56，负例误报由 7/74 降为 6/74。若进一步要求三原子及以上的候选凸包包含预测锚点，M2S 的位置集合仍为 18/56，整图位置由 8/29 增至 11/29，负例误报降至 3/74。同一几何条件在内部验证上把位置集合从 23/101 降至 5/101，只过滤空集合则保留 23/101。凸包条件对预测坐标偏差敏感，保留为诊断选项。见 `output/m2s_markush_comparison_20261128/official_m2s_positions_ring_{nonempty,inside}.json` 与 `molnextr_position_training_matched/results_ring_{nonempty,inside}.json`。

将第六轮 MolNexTR 的编号通配符恢复为 CXSMILES 原子标签，再按 SMILES 序列化原子顺序写入预测的 `m:` 集合。从已保存的预测推导两种输出，生成时未读取参考结构。在官方 M2S 103 张图上，完整结构严格评分为原始 SMILES 0/103、恢复标签 14/103、标签加位置 17/103。位置集合使用整环解码并过滤空集合。使用带可变位置和原子标签的人工构造图验证重排后可解析。该数字可以与本地 59/103 的 MarkushGlyph 严格评分对照，仍有显著差距。逐图评分见 `output/m2s_markush_comparison_20261128/official_m2s_position_cxsmiles_scores.json`。

对齐官方 M2S 的 103 个 ID、图像哈希和完整参考标注，复算初始 MarkushGlyph 与输出可变位置的第六轮 MolNexTR。两者都正确 13 张、仅 Glyph 正确 46 张、仅 MolNexTR 正确 4 张、两者都错 40 张。用参考答案选择的两路上界为 63/103。只在 Glyph 输出无法解析而 MolNexTR 可解析时切换，实际切换 5 张，严格命中从 59/103 增至 60/103。该规则只在当前面板上评估过。见 `output/m2s_markush_comparison_20261128/m2s_enhanced_markush_complement.json`。

对第六轮 MolNexTR 增强版完整输出做四因素消融，在预测与参考中分别去除原子标签、重复组、位置以及立体化学后重算严格等价。103 张中有 46 张的基础图不同。基础图正确但完整错误的 40 张里，仅移除一个因素即可匹配的有原子标签 17 张、重复组 6 张、位置 5 张、立体化学 1 张，其余 11 张同时涉及多类信息。维持其余因素时，去除原子标签的严格命中从 17 增至 34。消融使用参考答案，仅用于归因。见 `output/m2s_markush_comparison_20261128/official_m2s_enhanced_error_attribution.json`。

用 M2S 提供的参考文字框诊断原子标签。基于裁剪校正坐标，在通配符预测与文字框之间做带拒绝代价的一对一匹配。仅限编号 R 标签和扩展到常见变量的两组诊断均为 14/103，低于原始标签及位置输出的 17/103。两种替换均无新增严格命中，并丢失相同的三张原有正确结果。参考框参与了诊断，不代表可部署的识字性能。见 `output/m2s_markush_comparison_20261128/official_m2s_position_text_cell_ablation.json`。

在仅原子标签出错的 17 张图中，逐图比较规范化标签的多重集合。17 张全部有漏识，共缺 54 次标签，其中 52 次可在面板提供的参考文字框文本中找到。将参考框仅用于填充尚未命名的通配符，严格命中由 17/103 变为 18/103。标签覆盖和原子绑定仍各自需要监督和评估。见 `output/m2s_markush_comparison_20261128/official_m2s_label_inventory.json` 与 `official_m2s_position_text_cell_fill.json`。

从位置试训划分对应的 USPTO-MOL-M-54K 源记录抽取原子标签框。仅保留结构和图中文字均唯一且中心距离不超过中位键长 0.35 的对应项。训练保存 254 张图的 1,164 个框，验证保存 59 张图的 253 个框。逐框可裁出非空笔迹，训练与验证的图像哈希和基础图互斥。标签集合允许跨划分复现，适合字符级识别和原子绑定试训。见 `output/m2s_markush_comparison_20261128/glyph_markush_label_crops/`。

在 1,164 个专利标签图块上训练字符级 CNN、双向 GRU 和 CTC，共 28 轮。固定验证的 253 个参考框精确命中 185 个，其中训练出现过的拼写为 175/206，未见拼写为 10/47。从保存权重独立加载并重跑，253 条输出逐条一致。该评分使用参考裁剪，图中文字框检测和原子绑定仍未计入。权重与输出见 `output/m2s_markush_comparison_20261128/glyph_markush_label_ocr_ctc/`。

冻结字符识别器，以 MolNexTR 预测的通配符坐标为中心，在原图按训练框相对键长裁剪。无参考文字框，仅用高置信度且符合变量格式的输出补充无标签原子。官方 M2S 的严格命中仍为 17/103。逐图预测及字符置信度见 `output/m2s_markush_comparison_20261128/official_m2s_position_predicted_crop_ocr.json`。

对 29 张基础图可对齐的独立验证图做 94 个标签框的配对评估。预测中心裁剪中仅 16 个与参考框相交，9 个覆盖至少一半参考框。原识别器在参考框与预测框分别命中 74/94、2/94。等量试训各追加相同的 430 个训练标签，单独改变裁剪来源。参考追加对照在两种验证框分别命中 79/94、2/94，预测框追加试训为 71/94、12/94。数字说明预测框提取仍是主要瓶颈，训练改善以参考框成绩为代价。见 `output/m2s_markush_comparison_20261128/glyph_markush_label_ocr_paired/`。

将预测框追加训练所得权重放入原图推理，官方 M2S 完整结构仍为 17/103。见 `output/m2s_markush_comparison_20261128/official_m2s_position_paired_crop_ocr.json`。

在 29 张可建立参考原子映射的验证图上，裁剪校正后 661 个原子的坐标误差中位数为 2.28 个键长。使用参考坐标逐图拟合轴向缩放和平移后仍为 0.79。42 个虚拟锚点相应为 4.95 和 1.63。参考拟合是诊断，说明整体坐标系偏差和局部误差并存。见 `output/m2s_markush_comparison_20261128/molnextr_position_coordinate_frame.json`。

联合训练首轮权重 `69caf05d959f` 在同一 103 张官方 M2S 图上重新解码。固定完整评分、位置分类器及后处理，与初始化的第六轮相比，严格命中由 17/103 到 18/103，基础图两组均为 57/103，完整位置集合从 18/56 变为 17/56。两轮逐图核对了图像哈希。见 `output/m2s_markush_comparison_20261128/molnextr_joint_ep0_m2s_{positions,strict}.json`。

首轮联合检查点在 94 张独立图上同一次解码输出序列坐标和空间头坐标。核验空间输出的原图像素哈希、尺寸和解码原子序号。25 张基础图正确的正例使用同一原子映射，空间头将 38 个虚拟锚点的中位误差从 5.11 降至 3.74 个键长，但 521 个其余原子的误差从 2.41 增至 3.37。37 张可读取预测图的正例中，空间头有 19 张的中位键长为零。以相同分类器评分，完整位置集合从 20/101 降至 8/101。坐标坍缩计入失败。见 `output/m2s_markush_comparison_20261128/molnextr_joint_ep0_validated_pose_*.json`。

对同一联合检查点和 94 张图，将空间头的逐原子最大分单元改为一对一最大总分分配。两次解码的图、序列坐标、ID 和图像哈希逐图相同。2,537 个原子在逐原子选择下仅占 404 个逐图去重单元，使用一对一分配后全部独占单元。37 张图索引可用的正例全部通过键长检查，完整集合从 8/101 增至 23/101，高于序列坐标的 20/101。整图位置同为 11/59，负例误报由序列坐标的 5/35 增至 7/35。相对于空间头逐原子选择，锚点和其余原子的中位参考误差分别从 3.74、3.37 变为 3.85、3.41 个键长。分配改善了坐标可用性，仍需训练改善定位。见 `output/m2s_markush_comparison_20261128/molnextr_joint_ep0_validated_pose_unique.json`。

在同一首轮联合权重和一对一空间分配上混合序列与空间源像素坐标。内部 94 图验证中，空间权重 0、0.25、0.5、0.75、1 对应位置完整集合 20、22、28、25、23，整图正例全部匹配 11、10、15、13、11。将等权配置复验于官方 M2S，序列、等权及空间坐标的完整位置分别为 17/56、16/56、13/56，完整 Markush 严格匹配分别为 18/103、18/103、16/103，无位置图的误报分别为 6/74、10/74、11/74。内部收益未复现于官方面板。见 `output/m2s_markush_comparison_20261128/molnextr_joint_ep0_m2s_unique_*.json`。

首轮联合权重与第六轮初始化采用同图和同解码上限比较。7 张人工核验环肽均正常终止，两组可解析 6/7、基础图 4/7、完整立体结构 0/7。另有 9 张合成专利风格大环，训练清单中两张的去立体结构共出现 8 次，排除这两张后 7 张大环两组仍均无可解析输出。该子集的正常终止从初始化的 7/7 降为首轮的 2/7。图像文件路径无直接重合，核对了预测输入哈希和 512/1,600 token 上限。见 `output/molnextr-joint-ring-pair.MDcNpz/`。

对无已查明结构重合且在 1,600 token 上限未终止的 5 张大环，用同图、同权重及同 tokenizer 复评。参考目标长度为 1,270–1,575 token，均可容纳于原预算。模型在原上限已多生成 22–75 个原子。提升到 2,048 token 后 4 张正常终止，但 5 张仍均无法组装，原子数比参考多 78–141 个。提高上限改善终止计数，未恢复结构。见 `output/molnextr-joint-ring-pair.MDcNpz/budget_probe_summary.json`。

用同一 7 张未发现结构重合的大环图进行参考原子数约束。保持两组权重不变，同设 2,048 token，仅在贪心解码中限制完成坐标对的原子数。初始化和首轮联合模型均 7/7 正常终止且原子数完全正确，但两组仍均为 0/7 可解析结构。该诊断使用参考原子数，说明仅修正计数不足以修复当前大环结构生成。见 `output/molnextr-joint-ring-pair.MDcNpz/count_bound_summary.json`。

保存正确原子数约束下的原始图，逐图核对两次解码的终止信息。7 张大环中，初始化与首轮的元素多重集合差异中位数分别为 30、14 个原子（这是元素替换的下界）。首轮仍预测 286–878 条边，参考为 235–401 条，逐图均过多。首轮原始图全部在 RDKit 的价态属性检查失败。这支持下一步直接约束边预测，并保留元素错误作为单独指标。见 `output/molnextr-joint-ring-pair.MDcNpz/raw_graph_error_summary.json`。

用首轮联合模型在参考原子数约束下的原始边做离线筛选。边按预测坐标中的距离排序，保留原预测键型，拒绝使端点超价的边。连通优先方案先尝试连接不同分量，再补环内边。7 张图的两种方案均通过局部价态约束，但最终均在芳香键 Kekulé 化时失败。连通优先将分量范围由 9–36 降至 8–24，仍无单一连通结构。筛边未读取参考边，仍需改善边排序和芳香环结构。见 `output/molnextr-joint-ring-pair.MDcNpz/joint_ep0_sparse_graphs.json`。

在同一 7 张参考原子数约束大环上重放，保留模型的预测键置信度。逐图核对原子、坐标、边和解码信息一致。固定价态与连通优先规则，仅将边排序由距离改为置信度，连通分量中位数从 13 降至 7，最大分量的原子数中位数从 159 增至 171。严格可解析及完整图仍为 0/7。这次只比较已预测为有键的候选。见 `output/molnextr-joint-ring-pair.MDcNpz/joint_ep0_sparse_confidence.json`。

保留每原子最高连接概率的四个候选中被判为无键的原子对。固定原子数、预测原子、初始键及置信度，仅在置信度排序的初步连通后允许候选非芳香键连接不同分量，继续检查价态。7 张的分量数中位数从 7 降至 4，最大分量原子数中位数从 171 增至 314，严格可解析仍为 0/7。减少断裂不能确认补入的边正确。见 `output/molnextr-joint-ring-pair.MDcNpz/joint_ep0_sparse_alternatives.json`。

固定置信度排序、次优桥边及筛选后边集合，仅将预测芳香键改为单键并清除芳香标记，作为组装诊断。连通优先方案从 0/7 到 6/7 通过化学检查，去立体完整图仍为 0/7。通过检查的图中，最大感知环为 6–20 原子，对应参考为 81–120 原子。所有图的连通分量及边数保持不变。该结果表明芳香键错误解释了多数解析失败，而骨架连接本身也未恢复。见 `output/molnextr-joint-ring-pair.MDcNpz/joint_ep0_sparse_aromatic_{typed,untyped}.json`。

在同 7 张大环上，用裁剪校正后的预测坐标与参考坐标作全局最小距离一对一匹配。匹配不使用元素或边。2,273 个原子中仅 115 个落在参考位置 0.3 个中位键长以内。30 条参考键的两端都满足该距离条件，原始边覆盖 22 条，次优候选再补 4 条。强制将预测分布缩放到参考图坐标范围后，近距离匹配缩至 82 个原子，说明结果对坐标系和原子对应敏感。以近距离子集作诊断，不能将全图按坐标对应计算的边重合视为真实召回率。见 `output/molnextr-joint-ring-pair.MDcNpz/edge_recall_by_coordinate_match.json`。

联合训练第二轮权重 `45bd9e9745ee` 在官方 M2S 维持首轮的 18/103 严格命中，逐图无增减。基础图从 57/103 增至 59/103，位置集合从 17/56 增至 18/56。另在固定跨域短评的 15 张图上，以 480 token 严格复评，与第六轮初始化逐图命中一致。小分子 2/3、线性肽 1/3，Markush、环肽及专利长环肽各 0/3。15 张的去立体基础图与当前训练清单无精确重合。见 `output/molnextr-joint-ep1-panel.F0Byn2/paired_strict.json` 和 `output/m2s_markush_comparison_20261128/molnextr_joint_ep1_m2s_strict.json`。

第二轮联合权重复评同一环肽面板。7 张人工核验环肽的基础图从首轮 4/7 增至 5/7，可解析仍为 6/7，完整立体结构仍为 0/7。排除两个训练结构重合样本后，7 张合成大环仍全部无法解析，正常终止由首轮 2/7 降至第二轮 1/7。重放两轮的单进程分布式随机采样，每轮 16,384 行，有专用大环标签的分别为 308 和 346 行，对应 284 和 315 个优化更新。该暴露计数按采样器与实际训练步数重建。见 `output/molnextr-joint-ring-pair.MDcNpz/joint_ep1_paired_summary.json` 与 `joint_sampler_exposure.json`。

MolScribe 训练仓库提交 `fdd53cd` 为每次优化更新提供可选的 `--macrocycle-rows-per-update`。静态 CSV 用布尔列 `macrocycle_replay` 标识专用大环样本，也能与可变位置配额同时使用。基于当前清单的 4,740 条专用大环记录重放，在单卡、每步 8 行、每步配额 1 的条件下，两轮共 4,096 个更新均得到一条大环样本，采样无重复行。该结果为调度预检，现有训练进程继续使用原采样配置。

用第二轮联合权重做 32 步配额对照，冻结并逐张量核对图像编码器，两组从同一清单、同一分布式洗牌种子出发。专用大环行从 4 次、4 张增至 32 次、31 张，每步配额为 1。7 张人工核验环肽上两组均可解析 6 张、基础图正确 5 张、完整立体结构 0 张。7 张无已查明结构重合的合成大环仍全部无法解析，正常终止从 1 张增至 2 张。两份权重已核验各完成 32 次更新。见 `output/molnextr-ring-quota.WYYcg1/paired_summary.json`。

在同一 32 步大环配额方案下加入权重 0.1 的原子度数损失。输入 CSV 实际为同一文件，两份检查点各 32 个更新，图像编码器逐张量相等。7 张未发现结构重合的大环中，6 张的预测边数下降，整图平均原子度数的中位数由 3.07 降至 2.83。两组均为 0/7 可解析，正常终止从 2/7 降至 1/7。7 张人工核验环肽的基础图均为 5/7，完整立体结构均为 0/7。见 `output/molnextr-ring-degree.feKrbz/paired_summary.json`。

固定同一 7 张大环图和前述两份短训权重，将经图像变换的参考原子序列及坐标提供给边头。逐图核对参考原子元素顺序与无向边索引。以参考键数为候选预算，未加度数损失与加损失分别命中 2,257/2,390 和 2,275/2,390 条边，跨度至少 32 原子的边为 7/9 和 8/9。固定 0.5 连接概率，预测键从 2,963 降到 2,676，正确键从 2,374 降到 2,354，精度从 80.1% 到 88.0%。两组均无完整连接图。该评测使用参考序列与坐标，边头表现与自由解码的差距提示需同时提升原子序列及坐标。见 `output/molnextr-ring-degree.feKrbz/reference_edge_predictions.jsonl`。

保持 7 张大环图像、元素序列、边头权重及候选预算固定，仅对参考坐标加噪后重新量化 token。以中位键长计，噪声标准差 0、0.25、0.5、1.0 对应的连接命中为 2,275、2,230、2,123、1,837（共 2,390 条），跨度至少 32 原子的边为 8、8、7、4（共 9 条）。零扰动重跑逐图复现前次评测。噪声是独立高斯扰动，不能代表自由解码中原子漏识或坐标成簇错误。结果见 `output/molnextr-ring-degree.feKrbz/reference_edge_coordinate_noise.jsonl`。

MolScribe 提交 `f6e0cd5` 可对指定大环训练行扰动解码器输入的坐标 token，词法、坐标监督目标和非大环输入保持原值。沿用 32 步大环配额及度数损失，加入两格标准差的扰动，人工核验环肽基础图仍为 5/7、完整 0/7，合成大环仍 0/7 可解析，正常终止由 1/7 降到 0/7。在提供参考原子序列的半键长扰动诊断中，边命中从对照 2,123 降到 2,108，远距边从 7/9 到 3/9。此幅度的输入扰动未显示可用收益。见 `output/molnextr-ring-coordinate-jitter.H3wERh/`。

在同一 32 步大环配额和度数损失下加入难负例，比例为每个正例最多四个高损失无键对。两组冻结编码器逐张量相等。7 张合成大环自由解码的中位原子度数从 2.83 降至 2.66，仍为 0/7 可解析。7 张人工核验环肽的基础图均 5/7，完整均 0/7。给定参考序列并以真实键数作候选预算，命中从 2,275/2,390 增至 2,289/2,390；在半键长坐标扰动下，远距键从 7/9 增至 9/9。参考诊断显示了边排序增益，未转化成结构命中。见 `output/molnextr-ring-hard-negative.pY69tZ/paired_summary.json`。

在同一 7 张大环上为下一 token 提供参考前缀及图像，并施加与贪心解码相同的合法 token 掩码。第六轮初始化到第二轮联合模型，词法命中从 3,608/5,290 到 4,816/5,290，坐标精确到格的命中从 1,516/4,546 到 2,513/4,546，参考终点处 EOS 排第一的图从 2/7 到 4/7。难负例短训为 4,823、2,518、5/7。三组在 7 张图上的首次错误都为坐标 token，中位发生在第 2 个输出 token。该诊断提供了干净参考前缀，不能直接代表自由解码表现。见 `output/molnextr-ring-hard-negative.pY69tZ/teacher_forced_token_summary.json`。

在相同 7 张大环及难负例短训权重上，分别强制首原子及坐标、前 64 个参考 token，之后恢复自由贪心解码。三组均为 1/7 正常终止、0/7 可解析；原子数中位数为 370、373、376。逐图确认权重、输入哈希及 token 上限一致。这一参考前缀干预未减少后续过度生成。见 `output/molnextr-ring-hard-negative.pY69tZ/prefix_probe_summary.json`。

将已有连续坐标权重 `98cdabfaea73` 及其联合蒸馏版 `b4329768c1b4` 放到同一 7 张合成大环上，固定 1,600 token。两份直接训练清单均无去立体结构精确重合。两份连续权重均 0/7 终止、0/7 可解析，预测原子数中位数为 1,599。离散联合第二轮为 1/7 终止、0/7 可解析，原子数中位数为 375。现有连续解码权重的自由生成表现不支持直接替换，差异同时涉及训练和表示。见 `output/molnextr-joint-ring-pair.MDcNpz/compact_paired_summary.json`。

审计已有直接像素到图分支的归档。14 份含逐图原子匹配计数的结果覆盖相同 24 张专利风格合成长肽，归档中可辨认 10 个不同权重哈希。逐图核对路径、图像内容和参考原子数。按参考逐图选取，最多有 4/24 张化学可解析、1/24 张连接和立体结构正确。每张选取原子定位最好的版本，共匹配 5,669/5,751 个原子。两项并集是有参考的候选覆盖诊断，不能作为部署成绩。该 24 图与近期 7 图面板无图像哈希重合。见 `output/molnextr-joint-ring-pair.MDcNpz/spatial_graph_archived_union.json`。

对同一 24 张直接图归档做键级候选并集。按相同元素、原图 5 像素内的一对一匹配将预测端点对齐到参考坐标，保留键型和楔键方向。14 份归档合计覆盖 5,708/5,751 个原子、5,979/6,054 条无类型键和 5,978 条严格键，另有 193 个映射后多余的原子对。9/24 张的全部参考键均在并集中，而单个完整结构的逐图最优覆盖仍为 1/24。该并集使用参考原子对应，仅用于区分候选缺失与选择错误。见 `output/molnextr-joint-ring-pair.MDcNpz/spatial_graph_edge_union.json`。

对已有像素图输出按权重哈希去重，以单图候选命中版本作固定锚定，在预测原子之间按相同元素及 5 像素做一对一对齐，组装前不读取参考坐标或键。固定主模型的原子集合并只评非立体连接，过半投票将单连通图从 11/24 提至 14/24，但可解析和正确连接均仍为 1/24，且正确图相同。要求至少两份支持而不要求过半时，单连通为 16/24，可解析为 0/24。主模型选自同一开发面板，结果用于诊断投票局限。见 `output/molnextr-joint-ring-pair.MDcNpz/spatial_graph_fusion_results.json`。

在同一批 24 张直接图预测上试验整数选边，固定主模型原子，只用至少两份权重支持的边，按投票对数比打分并限制原子总价。加入连通分量约束前后，单连通为 3/24 和 8/24，两者均 0/24 通过化学检查。过半投票对照仍为 14/24 单连通、1/24 连接精确。简单价态上限与连通约束未恢复结构，实验未用参考键或参考坐标。见 `output/molnextr-joint-ring-pair.MDcNpz/spatial_graph_valence_results.json`。

不变更整数选边的连接关系，只修正芳香键标注。将不在环上的芳香键退为单键，连通约束方案有 20/24 通过化学检查。再对剩余环内芳香边做不共享端点的双键分配，24/24 可解析，其中 8/24 单连通，完整连接和忽略键型的元素骨架均未恢复。可解析改进不能作为识别正确率使用。见 `output/molnextr-joint-ring-pair.MDcNpz/spatial_graph_aromatic_results.json`。

扩大空间读出头的训练后，在配对的 23 张合成长环图上，5 像素内的原子匹配从 5,740/6,787 增至 5,933/6,787，20 像素内从 6,340 降至 6,333。两份读出头均未得到连通的合法结构。小分子同一指标从 396/550 降至 388/550，32 张外部 Markush 图从 254/962 增至 279/962。这里计数的是原子位置及元素命中。

另取固定面板中的 6 张正常终止图，逐图核对样本 ID，并固定第二轮联合权重、占用预测及图像键打分器。仅替换空间读出头，以每图参考键长中位数的 0.35 倍作匹配半径，原子命中从 1,547/1,757 增至 1,564/1,757；两组均有 5/6 通过化学检查，连通合法结构及连接完全匹配均为 0/6。报告见 `molnextr-joint-scale.UDmEZB/spatial-readout-expansion-paired.json` 和 `macrocycle-spatial-readout-expanded-fusion.json`。后续选边对照应固定读出头，分开测量参考边覆盖、错误边和连通性，避免把坐标命中率当作结构恢复率。

复跑这 6 张图并记录每个选边阶段。核对了图像、权重哈希及逐图原有指标。采用元素和坐标偏移的配置共有 1,849 条参考边，1,563 条的两端原子均已对齐，其中 1,560 条进入四近邻候选，1,558 条获得非空键预测，1,133 条通过当前贪心价态筛选。筛选保留的其余 489 条边中，488 条至少一端未对齐，1 条连接了已对齐的错误端点。这里按无向端点计数，未考查键型和立体方向。选边可先针对已提出却在组装丢失的 425 条参考连接做对照。逐图数据在 `molnextr-joint-scale.UDmEZB/macrocycle-spatial-readout-edge-audit.json`。

固定这 6 张长环图的预测原子、2,435 条候选边及其键型，对照贪心价态筛选的排序。以两个端点各自最近两原子的距离中位数取几何平均，用它归一化边长。按归一化距离升序，保留的参考连接从 1,133 增至 1,156，错误连接从 489 增至 491。距离分数加上 `0.25 × log(1 + max(置信差, 0))` 后保留 1,154 条参考连接和 483 条错误连接。三组均有 5/6 通过化学检查，连通合法及连接完全匹配均为 0/6。单独调整顺序仍有至少 402 条已提出的参考连接在组装时丢失。逐图结果见 `molnextr-joint-scale.UDmEZB/macrocycle-spatial-readout-edge-ranking.json`。

沿用同一批原子、候选边、键型和距离置信分数，用二元整数规划最大化分数指数之和，按元素、电荷和显式氢限制各端点总价，再用原有组装程序复核。6 个问题均求得最优解。相对采用同一分数的贪心组装，保留的参考连接从 1,154 增至 1,162，错误连接从 483 增至 513。新增错误全部涉及至少一个未对齐端点。两组均为 5/6 通过化学检查、0/6 连通合法、0/6 连接完全匹配。仅施加总价上限的全局求解未改善完整结构。见 `molnextr-joint-scale.UDmEZB/macrocycle-spatial-readout-global-valence.json`。

第三轮联合权重 `271771a62cfc` 完成 882 张固定面板评测，排除暴露登记中的 62 个结构组件。小分子完整命中为初始化 142/365、部署权重 141/365、第三轮 143/365。第三轮相对初始化新增 5 张、丢失 4 张，配对 95% 区间为 −1.37 至 +1.92 个百分点。相对部署权重新增 8 张、丢失 6 张。三份权重的 Markush 均为 0/75，多肽均为 1/330，其中线性肽 1/85、环肽 0/231。第三轮未通过相对初始化或部署权重的跨域提升门槛。报告见 `molnextr-joint-scale.UDmEZB/third-stage/capability-gate.json`。

按同一门槛的环肽分组，逐图核对 231 张评测记录、参考清单和暴露登记的哈希。初始化到第三轮，未输出 EOS 的样本从 119 降至 25，已终止但图重建失败的样本从 11 增至 111。初始化未终止的 119 张中，有 92 张转入图重建失败，1 张恢复去立体结构匹配。去立体结构命中总计从 87 降至 78，完整立体结构仍为 0/231。后续解码评测需要同时跟踪 EOS、图重建和立体匹配。逐图转移汇总见 `molnextr-joint-scale.UDmEZB/third-stage/cyclic-error-transitions.json`。

用固定面板已有预测离线模拟回退。第三轮只有在未正常终止、未重建分子图或解析失败时，才尝试采用满足这三项检查的旧权重预测。选择过程不读取参考结构。回退到第六轮初始化时，环肽触发 10/231，去立体命中从第三轮的 78/231 回到 87/231，完整命中仍为 0/231；小分子触发 6/365，完整命中从 143/365 增至 145/365，初始化为 142/365。改用部署权重回退，环肽去立体命中为 84/231，部署单独为 70/231，完整命中仍为 0/231。回退没有恢复跨域完整命中，延迟尚未实测。报告见 `third-stage/parse-fallback-gate.json` 和 `third-stage/parse-production-fallback-gate.json`。

对两份权重都得到正确去立体结构的 76 张环肽，用元素与键型匹配原子，比较四面体 CIP 标签。参考结构有 603 个已指定中心，初始化输出保留 0 个，第三轮保留 23 个。第三轮各自命中的 78 张中，每张至少缺 1 个已指定中心，共缺 596 个。在按最少差异选择的图同构映射下，没有发现 CIP 标签反转或在参考未指定中心新增标签。这是连接正确子集上的分析，未单独验证每张图中的楔键可见性。见 `third-stage/cyclic-stereo-error-audit.json`。

沿 76 张两份权重都匹配连接图的环肽追溯渲染。76 张均通过面板 PNG 哈希校验，其中 74 张能找到同样式 SVG、原子坐标及 Molfile。清空 Molfile 的四面体标注，只用 SVG 楔键形状和坐标重建，74/74 恢复参考完整立体结构。SVG 检出 587 条楔键，对应子集有 587 个已指定中心。其余 2 张缺少所需渲染源文件，本次未验证楔键。该检查直接读取矢量渲染源，PNG 缩放后的楔键可辨识度尚未单独测量。见 `third-stage/cyclic-render-stereo-audit.json`。

第三轮补跑了 23 张合成长环固定面板，逐图核对图像哈希及参考原子数和 token 数。384 像素输入、1,600 token 上限下，参考最大为 1,521 token。初始化、首轮和第三轮分别有 23、4、2 张正常终止，三者均为 0/23 合法图。预测原子数减参考原子数的中位数分别为 −63、+78、+87。宽口径环肽评测的 EOS 改善没有延伸到这批长环图。见 `third-stage/macrocycle-holdout-evaluation.json`。

同一 14 张楔键诊断图上，逐图对齐首轮和第三轮输出。给定参考原子序列，410 条真实楔键中，第三轮检出 71 条，其中 54 条方向正确，首轮两项均为零。第三轮另将 1,935 条普通单键中的 4 条误报为楔键。该对照使用参考序列，适合定位方向头误差；完整结构仍需自由解码评测。见 `wedge-direction-ep0.json` 和 `third-stage/wedge-direction-ep2.json`。

局部键监督权重 `f322c11ab974` 对照 `c363f65867d7`，在同一 14 张图和参考序列上将方向正确的楔键从 0 提至 231/410，普通单键误报楔键从 0 增至 45/1,935。自由解码的 882 张固定面板评测排除 62 个登记暴露组件后，小分子完整命中从 142/365 降至 37/365，环肽仍为 0/231，Markush 仍为 0/75。随后修正芳香键标签的权重 `ab702387138e` 在同一诊断上方向正确为 242/410，普通单键误报 40/1,935。官方 M2S 的位置锚点从 3/56 恢复至 13/56，完整位置集合仍为零。芳香修正版的 882 张自由解码评测仍在进行。报告见 `joint-markush-local-bonds/capability-gate.json` 与 `joint-markush-aromatic/wedge-direction-paired.json`。

推理消融固定局部键权重 `f322c11ab974`，局部分支只在全局输出的单键端点上选择普通单键、实楔或虚楔。相对同权重的完整局部分支，小分子完整命中从 37/365 恢复到 142/365，新增 105 张且无命中丢失。再与原回放权重逐图对照，231 张环肽中有 41 张在连接图相同的情况下增加了已指定手性中心，完整命中仍为 0/231；两边均可解析但连接图不同的有 7 张。后一比较同时改变了权重和推理策略。见 `joint-markush-local-bonds/stereo-only-frozen/same-weight-small-molecule-pair.json` 和同目录的 `stereo-only-change-audit.json`。

在局部立体推理和原回放权重都命中去立体结构的 76 张环肽上，对齐原子并比较 CIP。606 个已标注中心中，原权重正确 0 个，局部立体推理正确 120 个，剩余 486 个均缺失。在最少差异同构映射下未发现反转或多加标签。没有一张图恢复全部已指定中心。逐图结果见 `stereo-only-frozen/stereo-only-cyclic-center-audit.json`。

芳香键修正将 Markush 回放中 3,600 行的 46,584 条芳香键标签统一为芳香类，逐行验证其他字段和边端点一致。在 84 张预先选出的局部键重建失败小分子上，局部分支引起的芳香转单双键从 612 次降至 1 次，完整分支可重建从 0/84 恢复到 84/84。该集合按旧模型失败选取，结果只衡量对应错误是否修复。

同两份权重在 14 张长肽诊断图上，用相同图像哈希、384 输入和 1,600 token 自由解码。芳香修正版正常终止从 11/14 降到 8/14，合法图从 1/14 降到 0/14。两侧都能做原子价态统计的 13 张图上，违规数从 625 增到 836，完整结构均为 0/14。这项修正改善了选定小分子的芳香键重建，长肽仍有原子过量和价态错误。见 `joint-markush-aromatic/small-molecule-bond-types-paired.json` 和 `long-free-decode-paired.json`。

芳香修正版 `ab702387138e` 完成 882 张固定面板的自由解码。排除 62 个登记暴露组件后，相对未修正版，小分子完整命中由 37/365 恢复至 141/365，新增 104 张且无丢失。相对部署权重，小分子总命中持平，新增和丢失各 8 张。多肽由 1/330 升至 4/330，其中环肽由 0/231 升至 2/231，线性肽仍为 1/85。Markush 仍为 0/75。两组跨域提升门槛均未通过。见 `joint-markush-aromatic/capability-gate.json`。

在相同固定面板上模拟芳香修正版与部署权重双向回退，仅在主输出未正常终止、未重建或解析失败时切换。芳香修正版优先时，小分子为 142/365，保留两张完整环肽和一张新增分支肽。部署权重优先时，小分子为 143/365，也保留两张环肽，但未恢复该分支肽。两模型的小分子正确候选并集为 149/365，说明仍有 6 张正确候选无法由较优的失败回退顺序选出。Markush 在各策略下均为 0/75，线性肽均为 1/85。选择过程未读取参考结构，并集仅用来估计上限。见 `joint-markush-aromatic/parse-fallback-comparison.json`。

重新校验训练 CSV 哈希，按实际单卡 DistributedSampler 顺序和每轮 16,384 次取样回放前四轮。专用长环肽取样依次为 308、346、332、322 次，占四轮总取样约 2.0%。以去立体分子图去重，专用池 395 个结构中累计覆盖 382 个，第四轮只新增 13 个。1,308 次长环肽取样中，484 次对应至少 300 个原子；已覆盖结构中有 52 个只见过一次。统计限于清单的专用长环肽段，未计旧数据段中的潜在同结构样本。第四轮检查点已写出，固定面板正在复评。取样明细见 `macrocycle-coverage-first-four-epochs.json`。

将专用长环肽池按原图路径与回放段连接，395 张中有 303 张也在坐标回放段。按同一随机顺序回放前四轮，回放段另提供 321 次相同原图取样。合计 1,629/65,536 次，占 2.49%，覆盖 388/395 张专用池原图。第四轮的 422 次中，322 次来自专用段，100 次来自坐标回放。这项补计按原图路径，未捕捉其他路径的同一结构。见 `macrocycle-exposure-with-replay.json`。

将两个已完成的候选权重逐图配对。第三轮联合模型到芳香修正版，231 张环肽的图重建失败从 111 降至 98，未终止从 25 增至 29。去立体结构命中从 78 增至 87，包含两个完整命中。其中一个在第三轮图重建失败，另一张在第三轮只有去立体结构正确。两条训练链有多处差异，这项比较只衡量最终输出。见 `joint-markush-aromatic/cyclic-transitions-vs-joint-ep2.json`。

对第三轮与芳香键修正版都匹配连接图的 75 张环肽，逐原子核对四面体手性。596 个参考中心中，第三轮正确 30 个，芳香键修正版正确 292 个，余下 304 个缺失。另与局部立体推理配对，两侧均命中连接图的 84 张共有 693 个参考中心，正确数由 146 增至 354。两组比较均未检出反转或额外标注。子集按双方连接正确筛选，两条训练链和推理方式存在差异。见 `joint-markush-aromatic/cyclic-transitions-with-stereo.json` 和 `cyclic-transitions-vs-stereo-only.json`。

第四轮 `ff3df32b558a` 与第三轮使用同一批 72 张定位诊断图，逐图核对图像哈希、参考原子数及分组，固定 512 长边预处理和一对一网格分配。原图 5 像素内、元素一致的原子定位 F1，多肽 16 张为 0.1774→0.1701，小分子 23 张为 0.0773→0.0810，外部 Markush 32 张为 0.0988→0.0996。三个配对区间均跨零。另 1 张内部 Markush 两侧该口径下均为零。定位诊断未显示第四轮相对第三轮有明确提升。见 `fourth-stage/runtime-pose-vs-third.json`。

在 USPTO-5719 上，以相同 512 token 预算逐图复核第六轮初始化和首轮联合权重。核对训练清单哈希，排除 20 条与当前训练清单去立体结构重合的参考和 6 条不可解析参考。剩余 5,693 张中，完整立体命中从 3,985 增至 3,995，净增 0.18 个百分点，逐图新增 49、丢失 39，双侧配对检验 `p=0.337`。连接图命中从 4,954 增至 4,955。明确标注立体的 1,552 张中，完整命中从 351 增至 353。这项对照排除了当前清单的精确去立体结构重合，历史预训练重叠尚未核验。见 `molnextr-joint-scale.UDmEZB/uspto5719-paired.json`。

多尺度占用读出的难正例版本在同一 95 张图上复评。23 张长环图的 5 像素定位精确率由 99.13% 升至 99.63%，召回率由 95.71% 降至 94.77%，F1 从 97.39% 降至 97.14%，配对区间跨零。23 张小分子的精确率从 83.05% 升至 88.10%，32 张外部 Markush 从 23.68% 升至 25.54%，两组 5 像素 F1 的配对区间也跨零。长环的参考原子匹配少了 64 个。此评测只计位置占用，尚不能用于判断元素、连接或完整结构。已核对评测产物的哈希。见 `multiscale-hard-positive-paired.json`。

将独立训练的楔键头迁移到首轮和第四轮联合权重，复评同一组 48 张 USPTO 图。24 张按初始化权重连接正确但手性缺失选出。迁移后完整命中分别由 0/24 升至 18/24 和 19/24。另 24 张按初始化权重准确识别且参考无立体标注选出，迁移后首轮从 24/24 降至 23/24，第四轮从 23/24 降至 22/24。两组每张的预测连接图、原子序列及定位在迁移开关前后均相同。选样排除了当前清单中已知结构重合以及供体诊断面板，这个诊断子集的收益不能直接外推到完整 USPTO 或环肽。见 `stereo-head-transfer-uspto.json`。

对第三轮联合权重 `271771a62cfc` 做环肽楔键头迁移。固定面板排除登记暴露后，按组件哈希选取 12 张原模型连接正确、完整结构不匹配且不超过 115 原子的图。逐图校验原图哈希，迁移前后原子序列与源坐标一致，连接均为 12/12。独立楔键头 `20c52354cdb0` 将完整命中从 0/12 提高到 6/12，90 个参考四面体中心的正确数从 1 增至 84，仍缺 3 个并错判 3 个。这是连接正确的诊断子集，未测长环、全量环肽或供体训练重叠。见 `stereo-head-transfer-cyclic.jsonl`。

核对环肽迁移实验的供体权重包，内含训练检查点哈希与冻结重拟合权重一致。供体重拟合和上游联合微调使用的同一混合训练表有 1,408 行，全部原图可读取，12 张环肽均无图像哈希重叠。1,405 条可解析训练结构与这 12 张图均无去立体结构重叠，另 3 条训练结构不可解析。历史主干预训练和近似结构未核验。见 `stereo-head-transfer-cyclic-exposure.json`。

第四轮独立楔键头在 USPTO 小分子诊断子集做置信度筛选。锁定阈值 0.85 后，48 张测试图中，缺手性组仍恢复 19/24，原本参考未指定四面体手性的组仍由 23/24 降至 22/24，与不设下限一致。校准与测试的记录 ID 无重合，但共享 16 个专利号，这组数据不能证明阈值跨专利泛化。阈值没有挡住这批测试中的误加手性。见 `stereo-head-confidence-evaluation.json`。

在定位面板的 16 张肽图中，第三轮和第四轮都未返回原子位置的有 4 张。用训练词表编码参考结构，长度分别为 1,302、1,046、1,378 和 1,304 token，均无未知 token，且低于 1,600 上限。专用长环肽池前四轮在 1,046–1,378 token 区间实际取样 840 次，占专用段 1,308 次中的 64.2%。已有长度覆盖仍未解决这 4 张图的定位输出缺失。见 `fourth-stage/peptide-reference-token-budget.json` 和 `macrocycle-token-exposure.json`。

第四轮 `ff3df32b558a` 完成 882 张固定面板。排除 62 个登记暴露组件后，小分子完整命中 142/365，与初始化持平，较部署权重多 1 张；Markush 0/75，线性肽 1/85，环肽 0/231。两组跨域提升门槛均未通过。相对第三轮，环肽连接命中 78→79，未终止 25→29，已结束但图重建失败 111→107。在两轮都命中连接的 77 张环肽上，610 个参考四面体中心的正确数从 24 升至 49，两轮均未在该子集恢复全部中心。见 `fourth-stage/capability-gate.json` 和 `cyclic-transitions-vs-third.json`。

在 16 张专利风格肽图上，提供正确参考前缀，并在参考 EOS 位置应用与自由解码相同的词法掩码。第三轮和第四轮均有 0/16 把 EOS 排第一，概率中位数由 0.087 降至 0.062。最高分 token 分别有 16/16 和 15/16 是分隔多组分的句点。只在这个参考位置移除句点，EOS 会在 15/16 和 14/16 张升至首位。该结果只反映已知正确前缀之后的选择，连通结构约束对自由解码的影响仍需实测。见 `fourth-stage/gold-termination-masked.json`。

在固定长环面板按参考 SMILES 长度均匀选 6 张单连通图，使用第三轮权重、384 像素输入和 1,600 token，在同一 CPU 进程对照原解码和全程屏蔽分隔符 `.`。六组终止状态、预测原子数和结构指标逐图一致，均仅 1/6 终止，0/6 重建合法图。屏蔽句点在参考前缀诊断中可改变 EOS 排名，但在这组从图像自由解码的测试里没有恢复结构。见 `macrocycle-connected-decode-pilot.jsonl`。

第四轮在固定面板 75 张未登记暴露的 Markush 图上，从预测 Molfile 恢复别名。原 SMILES 可解析 72/75，完整命中 0/75。23 张可导出别名，每张的去标签骨架与原预测一致。用别名导出并对其余图保留原输出，完整命中升至 2/75；只导出编号 R 基与导出全部可读别名的命中相同，75 张中只有一条输出不同。共 4 张图的独立编号导出与运行时编号表示不同，表明部署前还需核对编号到原子索引的映射。见 `markush-alias-export-ep3.json` 和 `markush-alias-runtime-divergence.json`。

复核 4 条 Markush 离线与运行时显示差异。把离线 ESMILES 中的编号按其原子索引写回通配原子，再与运行时同位素通配符比较。3 条的编号及其连接完全等价，只是序列化形式不同。余下 1 条的编号清单相同，但去标签结构也不同，所以不能从该对照归因于索引错配。见 `markush-alias-runtime-semantic-audit.json`。

长序列终止短训的普通损失对照 `1d9d5d148d75` 已保存。以参考前缀给定正确原子序列的 16 张图中，对照在 4 张把 EOS 排第一，候选位置 EOS 概率中位数为 0.223。另在过去至少一轮丢失定位的 6 张图上，直接从图像解码只得到 2 张带 Molfile 和原子位置的输出，4 张仍因未终止被拒绝。这份对照从芳香键修正版出发，与主联合训练的第四轮属于不同链。专项臂与该普通损失对照统一采样计划和初始化，4,096 次取样中只有 119 条达到新增终止损失的长度要求，分布在 109/512 次更新。专项臂仍在训练。见 `long-sequence-termination/gold-termination-control.json`、`runtime-peptide-pose-control.json` 和 `termination-sampling-audit.json`。

同一 4,096 次短训采样计划中，句点出现在 1,933 条短序列目标，包括 512 条位置回放。119 条满足终止辅助损失长度门槛的目标均无句点，专用长环肽段全部 4,740 行也无句点。该短训切片未发现长环目标本身教模型在结束位置输出句点。普通损失对照在 4 张连续缺失定位的长肽上仍未自由终止，附完整参考前缀时却全部把 EOS 排第一。见 `long-sequence-termination/fragment-separator-audit.json`、`gold-terminal-token-audit.json` 和 `runtime-recovered-control.json`。

终止辅助损失权重 `48a4e62262a2` 与普通损失对照 `1d9d5d148d75` 配对。16 张参考前缀诊断图的 EOS 概率均提高，中位数从 0.223 升至 0.314，但 EOS 首位仍为 4/16。在此前持续丢失定位的 4 张图上，辅助损失臂得到 1 张 Molfile 和原子位置，对照为 0/4。该图预测 357 个原子，参考为 294，原图 5 像素内匹配 83 个，完整结构仍未命中。两臂的 882 张固定面板仍在评分。见 `long-sequence-termination/gold-termination-termination.json` 和 `runtime-recovered-termination.json`。

复核终止专项的 4 张长肽自由解码。对照和专项臂的全部 8 条输出均未生成句点。7 条跑满 1,600 token，唯一终止的专项输出用 1,540 token，其中最常重复的 24 字符片段出现 23 次，参考序列的最高频 24 字符片段出现 4 次。该预测返回坐标与 Molfile，但原始字符序列未通过独立结构解析。这里的重复计数用于诊断，尚未验证去掉重复片段能恢复真实闭环。见 `long-sequence-termination/runtime-token-repetition.json` 和 `raw-chartok-graph-audit.json`。

对同一 6 张长环图尝试重复惩罚。第三轮权重、384 像素和 1,600 token 预算保持固定。解码前 256 步后，从词元历史剔除坐标，某个 8 词元片段已出现至少 4 次时，将会完成该片段的候选分数减 2。每张原首选词元被扣分 227–309 次，正常结束从 1/6 增至 3/6，两臂均为 0/6 合法图。短期结果只表明惩罚能改变终止，不足以用于抑制具有真实重复序列的肽。见 `macrocycle-repetition-penalty-pilot.jsonl`。

第四轮 Markush 图注干扰对照覆盖 32 张外部图。干扰组只在分子图像上方添加文字，分子区域逐字节一致。原图 5 像素内的元素匹配 F1 从 0.0996 降至 0.0827，配对区间为 −0.0336 至 −0.0006。模型在结构框外新增 179 个预测原子，其中 71 个为通配原子。已核对配对汇总与逐图结果的哈希。针对该问题的图注训练准备了 160 对图像，加载测试确认两臂目标原子数与位置锚点索引一致，两臂训练和复评仍在进行。见 `markush-caption-pairs/caption-robustness-ep3-effect.json` 和 `loader-audit.json`。

增加线性肽回放后，在同一 14 张长线性肽图上固定 384 输入和 1,600 token。原回放权重 `8bb1e9f5ccdf` 和扩展版 `33a7a3e21e1a` 都是 8/14 正常终止、0/14 合法图。扩展版预测原子过量的均值从 65.3 增至 113.2 个，配对差值区间为 +13.1 至 +91.7 个。参考均未超过 token 预算，逐图核对了输入哈希与原子数。另一个 882 张面板在 876 张时停写，已用原设置恢复剩余 6 张，续跑等待 GPU 显存。见 `linear-replay-paired/linear-long-decode-diagnostics.json` 和 `evaluate-structure-resume-final.log`。

扩展线性肽回放的 882 张面板已完成。GPU 跑完前 876 张，余 6 张用 CPU 补齐，切换前两条复算与 GPU 归档逐字段一致。续跑时末条结果被写入两次，核对内容逐字段相同后，用保留 882 个唯一组件的副本评分，原档保留。用包含两臂的暴露登记排除 62 个组件后，线性肽 85 张正常终止由 80 升至 81，可解析和图重建均为 55/85，完整匹配均为 1/85。小分子均为 138/365，Markush 和环肽仍为零。见 `linear-replay-paired/capability-strata-paired.json`。

第五轮 `ec416501a7fd` 和第四轮使用同一批 72 张定位图，逐图核对图像哈希及参考原子数。原图 5 像素内且元素一致的 F1，多肽 16 张由 0.1701 升至 0.1819，带坐标输出从 11 张增至 12 张。小分子 23 张为 0.0810→0.0811，外部 Markush 32 张为 0.0996→0.0984。多肽和外部 Markush 的配对区间均跨零。完整结构面板仍在运行。见 `fifth-stage/runtime-pose-vs-fourth.json`。

Markush 图注增强与干净图训练对照均已在同一 32 张外部图上评分，逐图核对源哈希。结构框外的通配原子误检从 67 降到 56，全部原子误检从 147 增到 152。带干扰图的 5 像素元素 F1 从 0.0799 升至 0.0817，干净图从 0.1031 降到 0.0966，两项配对区间均跨零。增强臂从已保存的最后权重恢复评分。见 `markush-caption-pairs/caption-robustness-resume-paired.json`。

图注增强另在官方 M2S 的 103 张图上复核可变位置。29 张正例中，正确位置锚点由 9/56 增至 12/56，来自 2 张图的改善，完整位置集合两组仍为零。74 张无位置变体的负例中，至少误报一个位置的图由 26 增至 27，总误报锚点由 47 增至 52。两组训练清单与这些测试图的登记审计均无精确重叠。结合外部图注面板，当前增强仅显示局部锚点收益。见 `markush-caption-pairs/caption-experiment-paired-summary.json`。

终止专项的普通损失对照已在完整结构面板上与其芳香键修正版起点逐图对齐。两次评分使用同一面板及暴露登记，排除登记中的 62 个组件后剩 820 张。小分子完整命中持平为 141/365，各新增和丢失 1 张。多肽完整命中从 4/330 升至 5/330，新增 1 张大环头尾肽，芳香头尾肽各新增和丢失 1 张。同期多肽可解析数从 174/330 降到 167/330，专利长环肽仍为 0/32 可解析。专项损失的效果应以这个续训对照为基线。见 `long-sequence-termination/control-vs-initial.json` 和 `control-vs-initial-changed-exact.json`。

按参考字符与坐标序列长度复算普通损失对照，32 张至少 768 token 的大型专利头尾环肽中，正常终止由 8 张降至 5 张。17 张同长度档的其他专利头尾环肽两轮均有 13 张终止。两组的 49 张均未得到可解析结构。长度档报告现在同时记录解析、图重建和终止，见 `long-sequence-termination/control-vs-initial-by-length.json`。

第五轮多肽定位增益受输出可用性影响。限定第四、第五轮均返回坐标的 11 张图，元素匹配 F1 只从 0.2166 升至 0.2198，配对 95% 区间为 −0.0112 至 +0.0184。第五轮新增可定位的 1 张专利肽有 215 个参考原子，输出 302 个，其中 59 个在原图 5 像素内匹配元素与位置。见 `fifth-stage/pose-availability-vs-fourth.json`。

第五轮完整面板的 882 条预测已配齐。与第四轮逐组件核对预测身份，按两轮暴露登记的并集排除 62 条后，小分子完整命中由 142/365 升至 143/365，Markush 为 0/75，线性肽为 1/85，环肽为 0/231，后三项逐图持平。环肽图重建失败由 107 降至 99，未终止由 29 增至 33。在两轮连接结构均匹配的 78 张环肽上，正确 CIP 中心由 49/616 升至 53/616，仍无一张的全部中心正确。见 `fifth-stage/fourth-vs-fifth-exact.json` 和 `fourth-vs-fifth-cyclic.json`。

终止辅助损失与普通损失对照完成 882 张配对评测，剔除登记暴露后剩 820 张。参考序列至少 768 token 的 49 张专利头尾环肽中，正常终止由 18 升至 31，图重建、可解析和完整命中两臂均为 0。8 张同长度档线性肽的正常终止由 4 升至 7，两臂也均无可解析结果。全档完整命中为小分子 141/365 持平、Markush 0/75 持平、线性肽 1/85 持平、环肽 3/231 升至 4/231。见 `long-sequence-termination/termination-by-length-verified.json` 和 `capability-gate.json`。

逐图追踪终止辅助损失新增的 14 张长专利环肽输出。13 张仍多生成原子，超量为 14 到 155 个，余下一张少生成 55 个。原子数绝对偏差中位数为 94 个，14 张均未通过图重建。判断长环肽解码改进时应同时记录原子数偏差和图重建。见 `long-sequence-termination/newly-terminated-patent-cyclic.json`。

同一 23 张长环肽图以相同编码器、原子分类器和边分类器对照 2×2 与 3×3 分块。逐图核对图像 SHA-256 和参考原子、键计数。细分后原图 5 像素内的原子定位 F1 由 0.9912 降到 0.9765，未匹配预测由 14 增到 76，覆盖参考键从 6,995 降到 6,774。可组装连通图由 9/23 降到 0/23，连接结构完全匹配由 1/23 降到 0/23。现有合并和边评分配置下保留 2×2。见 `macrocycle-tile-grid-comparison.json`。

对同一 23 张长环肽图比较全图与 2×2 分块。按原图 5 像素并要求元素匹配，定位命中由 6,458 增至 6,678，未覆盖的参考键由 466 降至 153。可组装连通图由 5/23 增至 9/23，其中 6 张新增、2 张丢失，配对精确检验 p=0.289。连接结构完全匹配由 0/23 增至 1/23。分块缩小了这个诊断面板的原子与候选键缺口，但只有一张恢复了完整连接结构。见 `macrocycle-tiled-structure-paired.json`。

固定 2×2 分块定位，在同一 23 张长环肽图上把每个原子的候选邻居数由 4 增到 6 或 8。三组均覆盖 6,995 条参考键并得到 9/23 张连通图，增加邻居后分别多提出 18 和 36 条键。四邻居组唯一连接结构完全正确的图有 353 条键，六邻居和八邻居仍覆盖全部参考键，但候选成键提案分别增至 354 和 355，最终结构失配。见 `macrocycle-neighbor-paired-summary.json` 和 `macrocycle-tiled-neighbor-ablation.json`。

编号 Markush 专项的坐标修复已做逐行核验。编号臂与共享对照各有 254,027 行，两臂各自对比修复前版本，差异均落在相同 180 行的 `node_coords` 字段，图像路径和其他训练字段逐行一致。加载器审计覆盖全部修复行与 84 条编号样本，标注 SMILES 可往返。该对照可测量坐标监督修正的贡献，完整结构评分仍待归档。见 `markush-numbered-training-vertex-repair/{audit,loader-audit,shared-control/audit}.json`。

定位头的分块训练和全图对照共用初始化、种子及每域 32 张回放图。分块臂以 32 张源图的 128 个裁块训练，全图臂按相同样本槽重复这 32 张完整源图。复核了裁块清单及 128 张图像的 SHA-256，共含 15,058 条原子位置标签。重叠区域的原子和键标签已通过一致性审计。两臂用相同分块推理流程验证长环肽，评测仍在运行。见 `macrocycle-tile-training/cross-tile-label-audit.json`。

对第五轮联合模型与其第六轮 wildcard 初始化权重，复核 75 张未登记暴露的 Markush 图的分层结果。第五轮骨架匹配由 33/75 降至 32/75，其中 2 张新增、3 张丢失。两者满足语义标签匹配的图均为零，也没有完整结构命中。当前生产对照在相同分母上有 37 张骨架匹配，完整结构同为零。见 `fifth-stage/markush-structure-layers.json`。

分块定位头训练的 23 张长环肽结构评测已配齐。相同 2×2 推理、原子识别和成键模型下，原始定位头、全图训练及分块训练分别覆盖 6,995、7,053、7,109 / 7,148 条参考键，连通图分别为 9、15、16 / 23 张，连接结构完全正确分别为 1、0、5 / 23 张。分块训练相对全图训练新增 5 张完整连接命中且无丢失，配对精确检验双侧 p=0.0625。这里的连接结构评分忽略立体化学。见 `macrocycle-pose-training-comparison.json`。

分块训练定位头在 95 张诊断图上与原始定位头对照，以原图 5 像素内的坐标一对一匹配计算微平均 F1。长环肽 23 张从 0.9912 升至 0.9976，普通多肽 16 张从 0.9882 升至 0.9892，小分子 23 张从 0.8206 升至 0.8302。外部 Markush 32 张从 0.2849 降至 0.2502，未匹配预测从 1,109 增至 1,556。另 1 张内部 Markush 的匹配数从 3 降至 2。当前证据支持继续验证该权重的长环肽用途，跨域替换会引入 Markush 定位回退。见 `macrocycle-tile-pose-training.json`。

编号 Markush 权重 `e8508606dbcc` 与普通损失对照 `1d9d5d148d75` 在固定面板的 75 张 Markush 图完成配对。参考含编号的图中，编号检出由 16 张升至 20 张，新增 4 张且无丢失，负例误检仍为 1 张。精确编号位置都为 7/75，完整 Molfile 都为 2/75，解析后的文本结构命中均为 0/75。生产对照的精确编号位置为 9/75。见 `joint-markush-numbered/markush-first-{report,paired}.json`。

官方 M2S 位置面板上，将编号专项使用的普通损失对照与其芳香键修正版起点按样本 ID、正负组别和参考锚点数对齐，共 103 张。29 张正例的正确锚点维持 13/56，完整位置集合由 0 升至 1 张。74 张负例上，至少误报一次位置的图由 27 降至 23，逐图有 7 张消除误报、3 张新增误报。该结果量化了普通续训本身的变化，编号训练的独立效果仍需候选臂与该对照直接配对。见 `joint-markush-numbered/official-control-vs-initial.json`。

对原始与分块训练定位头分别在另外 24 张图上锁定阈值，再比较 72 张非长环肽留出图。32 张外部 Markush 的分块训练 F1 从原阈值 0.2502 升至校准后 0.2976，原始定位头校准后为 0.3004，两者配对差值区间为 −0.0221 至 +0.0211。分块头校准后仍有 903 个未匹配预测，原始头为 860 个。普通多肽校准后为 0.9837 → 0.9892，小分子为 0.8101 → 0.8008。此实验只评分坐标匹配，尚无完整结构收益证据。见 `crop-pose-calibration-{summary,paired}.json`。

编号专项候选已在官方 M2S 位置面板与普通损失对照逐图配齐。29 张正例中，正确锚点从 13/56 升至 18/56，来自 2 张新增可映射图。完全正确的位置集合从 1 个增至 2 个，两组均只在 1 张图上得到这类集合。74 张负例中，至少误报一次位置的图从 23 降至 22，误报锚点从 25 降至 22。该评测衡量位置标签，整图结构命中使用独立评分。见 `joint-markush-numbered/official-position-paired.json`。

复算分块训练命中的 5 张长环肽，逐图哈希与 23 图原评测一致。5 张的连接结构全部复现，保留立体化学的完整命中为 0/5。参考共有 172 个明确指定的手性中心，当前组装输出没有赋予手性。见 `macrocycle-crop-exact-stereo.json`。

坐标修复前后的编号专项四臂在同一 75 张 Markush 图上逐图配齐。原版与修正版的编号位置精确命中均为对照 8/75、编号组 10/75，四臂完整 Molfile 均为 2/75。这个四臂实验没有观察到坐标修复对编号训练收益的影响。见 `markush-numbering-coordinate-repair-comparison.json`。

终止专项在两臂均返回坐标的 12 张多肽图上，10 像素坐标匹配 F1 由 0.6631 升至 0.6828，配对差值区间为 +0.0039 至 +0.0359。5 像素 F1 从 0.2658 升至 0.2788，区间跨零。另 1 张只在专项臂返回定位，357 个预测原子中有 228 个在 10 像素内匹配，参考有 294 个原子。宽松距离的收益也出现在两臂均有定位的图上，精细定位和完整结构仍是不同的验收条件。见 `long-sequence-termination/runtime-pose-peptide-coverage.json`。

第五轮 Markush 自动裁切在选中的 29 张图上完成配对。裁切后均返回可投回原图的原子坐标，别名导出后的完整命中仍为 1/29，命中同一张图。当前裁切方案在该子集未增加完整识别。见 `fifth-stage/markush-automatic-crop-summary.json`。

在将现有楔键头迁移到分块定位头的 5 张长环肽连接命中前，核对了供体使用的 1,408 行训练清单及全部训练图像哈希。5 张中有 3 张同时命中供体训练图像和去立体结构，另 2 张均无精确重叠。清单有 3 条结构无法解析。迁移结果应分别报告 3 张已暴露图和 2 张无精确登记重叠图，独立评测还需扩大样本。见 `macrocycle-crop-stereo-donor-exposure.json`。

将现有 MolNexTR 楔键供体的暴露审计扩大到全部 23 张长环肽。8 张与供体训练清单的去立体结构重叠，其中 5 张也有图像哈希重叠。剩余 15 张未检出这两类精确重叠，分块模型在其中有 2 张完全正确的连接结构。见 `macrocycle-full-stereo-donor-exposure.json`。

另用像素楔键分类器对 5 张连接正确的分块结果复评。在 0.70 阈值下赋予 149 个手性中心，0.85 阈值下赋予 141 个，参考共有 172 个明确中心。各试验阈值的含立体完整命中均为零。赋值数量尚未按参考 CIP 匹配评分。见 `macrocycle-crop-pixel-stereo.json`。

逐中心复核像素楔键分类器在 5 张连接正确的长环肽上的 CIP 赋值。阈值 0.70 时 172 个参考中心中正确 149、漏标 23、反转和额外中心均为零。0.85 和 0.95 的正确数分别为 141 与 122，仍无反转和额外中心。含立体完整命中均为 0/5。单独核对该像素分类器的 183 张训练图与 23 张校准图，均未发现与 5 张评测图的精确图像哈希重叠。见 `macrocycle-crop-center-accuracy.json` 和 `macrocycle-crop-pixel-stereo-image-exposure.json`。

在相同 5 张连接正确的长环肽上探索降低像素楔键阈值。阈值 0.05 恢复了 168/172 个正确 CIP 中心，无反转或额外赋值，完整立体命中 2/5。阈值 0.10 为 167/172 和 1/5。完全取消阈值时只剩 79 个正确中心并有 43 个反转。低阈值是在这 5 张图上探索得到，命中率需要另用独立面板验证。见 `macrocycle-crop-center-{floor,low-thresholds}.json`。

把从 5 张长环肽诊断图得到的 0.05 像素楔键阈值固定后，复跑原分类器的独立 93 图面板。逐图核对基线命中及可评分的参考楔键数与原归档一致。21 张交联肽的完整命中从 0 升至 19，205 条可评分参考楔键中正确识别 197 条，另有 14 条错误提案。30 张真实小分子的完整命中从 27 降至 24，28 张 Markush 完整命中仍为零，后者的 141 条新提案均未匹配标注。低阈值的交联肽收益不能外推为跨域默认设置。见 `locked-wedge-holdout-005.json`。

像素楔键阈值 0.025 经参考图校准后，应用于 23 张长环肽的预测图。分块训练组的含立体完整命中由 0/23 升至 3/23，全图训练组为 0/23，配对双侧精确检验 p=0.25。另对 3 张真实专利图使用相同设置，分块组未组装出连通图，完整命中仍为 0/3。合成诊断面板显示了连接和手性串联的收益，真实图上的连接断裂仍需解决。见 `macrocycle-stereo-calibrated-paired.json` 和 `macrocycle-crop-stereo-real-patents.json`。

复核 3 张真实专利长环肽的组装图。最大连通分量分别覆盖预测原子的 148/150、137/147 和 148/149，各图分别有 3、3 和 2 个分量。首尾两个结果在主分量之外合计为 3 个孤立原子，中间一张的主分量之外为 10 个非孤立原子。三张来自同一历史训练已覆盖的专利，其中一张还匹配历史训练图路径，因此该组只用于诊断真实图失败。原子索引级真值对齐尚不足以区分伪原子和漏键。见 `macrocycle-crop-real-patent-graph-review.json`。

真实专利图的孤立原子消融复算了 3 张图。移除孤立原子后，2 张变为单一连通图，另一张仍为 3 个分量，三张均未恢复正确连接结构。另在排查训练暴露后选出的 4 张长环肽确认图上，沿用已锁定的 0.025 阈值，分块训练组含立体完整命中 2/4，全图训练组 1/4，命中图为包含关系。确认集规模很小。见 `macrocycle-patent-isolate-removal.json` 与 `macrocycle-stereo-confirmation-evaluation.json`。

对 4 张长环肽确认图复跑原预测，按原图坐标逐阶段核对候选边、分类提案和组装图。分块组两张失败图中，一张定位全部 338 个原子，组装保留全部 355 条参考键且键型正确，但多加了 1 条键。另一张漏定位 1 个原子，对应有 2 条参考键在候选阶段已缺失，后续没有进一步漏键或错判键型。复跑的原评分逐项一致。见 `macrocycle-confirmation-edge-diagnostics.json`。

在 4 张长环肽确认图上测试提高成键分差阈值。0 到 2 的六个阈值均保持原有 2 张连接结构命中，也均未修复多加一键的图。该图的虚假键在成键与无键的分差为 7.074，最低正确键的分差为 1.985，因此单一分差阈值无法移除虚假键并保留全部参考键。见 `macrocycle-confirmation-edge-margin-trace.json`。

跨域成键读出在固定参考原子的校准集上减少了小分子键型错误，但接到 4 张长环肽确认图的分块预测坐标后，完整连接命中从 2/4 降至 1/4。两张原失败图均未恢复，丢失的命中新增 1 条键并误判 11 条键型。逐图核对了图像、编码器、原子分类器和定位头身份。当前长环肽流程保留原成键读出。见 `macrocycle-confirmation-cross-domain-bonds.json`。

真实专利 SEQ68 的自动角点已落在人工诊断顶点的 0.5 像素内，两条跨分量边均通过距离门槛。失败来自成键图像采样的尺度：把未验证角点纳入全图最近邻间距后，两边单键分差为 −30.84 与 −3.72。仅用原预测原子计算采样间距，分差恢复为 +11.66 与 +8.79，自动选择该角点，分量从 3 个减到 2 个，完整连接仍不匹配。另两张真实图未产生连接候选。见 `macrocycle-patent-vertex-fixed-spacing.json`。

复用固定采样尺度产生的跨分量顶点提案。每次只接受可减少当前分量数的有效组装，再更新分量并重排剩余提案。真实专利 SEQ68 自动加入 2 个顶点后由 3 个分量降至 1 个，原子数从 147 增至 149，参考为 150，完整连接仍未匹配。另两张专利图没有接受新顶点。见 `macrocycle-patent-vertex-iterative.json`。

将跨域成键读出扩展到 95 张固定坐标诊断图，比较完整的预测图。23 张长环肽的有效连通图从 16 增至 17，精确连接却从 5 降至 4。23 张小分子的有效连通图从 0 增至 6，精确连接两组均为零。16 张普通多肽的精确连接维持 1 张，33 张 Markush 仍无命中。跨域成键头在参考原子校准上的改进未转化为该面板的精确连接收益。见 `cross-domain-bond-structure-summary.json`。

固定尺度自动补点在 23 张长环肽诊断图上复跑。它在 5 张断开的预测图各补入 1 个与参考匹配的原子，5 张重组后均连通，其中 1 张恢复正确连接结构。未触发补点的 18 张保留原结果，整体连通由 16/23 增至 21/23，精确连接由 5/23 增至 6/23。新增正确图的立体化学未评分。见 `macrocycle-vertex-rescue-holdout.json`。

复跑自动补点新增的连接命中，使用此前自动选出的顶点及已锁定的 0.025 像素楔键阈值。该图的 235 个原子和 252 条键均通过连接结构匹配，26 个参考 CIP 中心全部正确恢复，含立体化学的完整结构命中。该病例来自原 23 张诊断图，属于同面板增量复评。见 `macrocycle-vertex-rescue-stereo.json`。

第六轮联合权重 `5d04636e4375` 已保存，检查点内的全局优化步为 12,288，较第五轮增加 2,048。结构评测已开始写出预测。评测输入已核对与第五轮使用相同面板、暴露登记、初始化对照及生产对照，完整配对统计须等 882 条预测配齐。见 `sixth-stage/capability-inputs.json`。

第六轮与第五轮的 75 张 Markush 别名导出评测逐图对齐。两轮骨架均命中 32/75，别名清单均匹配 3/75，别名导出后完整结构均命中 2/75。这三项均为逐图持平，75 条记录中仅一条的预测文本字段发生变化。生产对照骨架为 37/75，别名导出完整命中亦为 2/75。见 `sixth-stage/markush-alias-paired.json`。

第六轮与第五轮的 72 张定位诊断图按路径、图像哈希、组别和参考原子数逐图对齐。16 张多肽的原图 5 像素元素匹配 F1 从 0.1819 降至 0.1711，配对差值区间跨零。两轮均返回坐标的 11 张从 0.2185 降至 0.2157。第六轮少返回一张有 168 个参考原子的图，第五轮在该图输出 255 个原子，52 个在 5 像素内匹配位置与元素。见 `sixth-stage/runtime-pose-vs-fifth.json` 和 `pose-availability-vs-fifth.json`。

对 Markush 非编号别名做局部识别诊断。269 张图的别名坐标通过结构对齐，按去立体基础图分割训练和验证，验证为 41 张图、125 个标签。闭集局部分类器逐字命中 31/125，众数基线为 11/125，验证有 41 个标签文本未在训练中出现。字符序列模型在同一批标签上全部输出单字符 R，只命中 3/125，未见标签命中 0/41。该实验提供参考位置，尚未测自由定位或完整 Markush 结构。见 `markush-nonnumeric-alias-audit/{local-alias,character-alias}-validation.json`。

固定参考位置与去立体图划分，在当前别名清单上测试像素模板最近邻。以归一化余弦相似度比较九个小平移，129 个验证标签中逐字命中 32 个，同一清单的众数基线命中 10 个。89 个验证标签文本曾在训练中出现。当前清单的验证分母与先前神经模型的 125 条不同，需在同一清单复跑后比较。见 `markush-nonnumeric-alias-audit/nearest-alias-validation.json`。

在同一 125 条别名验证记录上，按来源 ID 和目标文本配对字符模型与 2,788 张合成裁块预训练版本。43 条单字符标签的准确数由 3 升至 6，82 条多字符标签两臂均无命中。预训练版在多字符子集也没有输出任何多字符预测。见 `markush-nonnumeric-alias-audit/character-pretraining-paired-summary.json`。

第六轮 882 张固定面板预测已配齐。与第五轮逐组件核对身份并排除 62 个登记暴露组件后，小分子 143/365、Markush 0/75、多肽 1/330，逐图命中无得失。线性肽为 1/85，环肽为 0/231。环肽未终止从 33 降至 28，图重建失败从 99 增至 103，去立体连接匹配从 80 升至 81。两轮均命中连接的 80 张环肽，正确 CIP 中心从 63/643 降至 61/643。见 `sixth-stage/fifth-vs-sixth-exact-verified.json` 和 `fifth-vs-sixth-cyclic.json`。

按参考序列长度复算第五、六轮。231 张环肽中，8 张由未终止变为正常终止后图重建失败，另 3 张出现反向变化，没有未终止案例直接转为正确连接。49 张至少 768 token 的专利头尾环肽，终止从 16 增至 22，所有终止输出仍多生成原子，两轮可解析数均为零。见 `sixth-stage/fifth-vs-sixth-by-length.json`。

在 23 张长环肽、23 张小分子和 32 张外部 Markush 图上复核自动补点的启用条件。根据预测结构，只在候选图合法但断开、至少 100 个原子且至少 12 个酰胺键时启用。该条件保留了 5 张长环肽的原补点结果和 1 张精确连接增益，55 张非肽图中未启用。若无该条件，补点会在这 55 张图中的 12 张提出修改。本次只是同面板回放。见 `vertex-rescue-routing-paired.json`。

在另行筛查暴露的 4 张长环肽确认图上，原样执行基于预测图的补点启用条件。分块组 4 张均已连通，因此没有触发补点，2 张精确连接命中均保留。该规则不能处理这组已连通但多键或缺原子的错误。见 `macrocycle-vertex-rescue-confirmation.json`。

长环肽确认图中高分误判的 S–N 键在原图长 19.11 像素，为该图组装键长中位数的 0.925 倍，且未与任何组装键相交。移去该键后，两个端点仍经 13 个原子的路径连通。该错误没有明显的键长或交叉异常。见 `macrocycle-confirmation-edge-geometry.json`。

复算原成键分类器选取的 96 张训练图及三种坐标采样条件。S–N 端点组合共出现 187 次候选，全部标注为无键，训练图中没有真实 S–N 键。分类器只输入键线像素裁块，没有显式端点元素输入。该覆盖缺口说明现有训练无法评估添加元素条件后对合法 S–N 键的影响。见 `ink-bond-sn-training-support.json`。

冻结原成键模型，使用跨域训练表为每种无序端点元素对拟合三类分数偏置。只纳入参考原子数与键索引均能直接对齐的记录，训练排除 50 张，校准排除 6 张。可用训练对中 S–N 有 52 个无键样本、1 个二类成键样本。参考原子校准上，多肽误键从 5 降至 3，小分子和 Markush 计数不变。在 4 张长环肽确认图的预测坐标上，逐图漏键、误键、键型与完整连接评分均未变动。见 `bond-endpoint-offsets.json` 和 `macrocycle-confirmation-conditioned-bonds.json`。

在芳香键修正版的 72 张定位诊断图上，开启坐标条件化成键，逐图核对原图哈希及两臂坐标一致。16 张多肽有 15 张的成键输出变化，正常终止仍为 11/16，可重建图和完整命中仍为零。32 张外部 Markush 的可重建图由 25 增至 27，完整结构仍无命中。23 张小分子的成键和结构输出逐图一致。见 `pose-conditioned-edges-{paired,exact}.json`。

Markush 标签框在运行时预测坐标上复评。排除直接路径暴露的两张图后剩 247 个参考标签。允许全部预测原子作为锚点时，匹配到相同的 166 个位置，增加 10% 裁框留白让精确转写从 92 升至 104，其中 19 个新增、7 个丢失。仅允许通配原子时，匹配 85 个位置，精确转写从 53 升至 58。该指标仅在配对到的参考标签处评分，未计无参考位置的候选误报或整图重建。见 `markush-nonnumeric-alias-audit/label-box-padding-runtime-paired.json`。

将 Markush 局部别名转写接到 57 张运行时预测图上。只替换既有通配原子的别名时，骨架命中保持 18/57，别名清单命中由 0 升至 1，骨架与别名同时正确仍为 0/57。允许重分类普通原子后，骨架命中降至 6/57，完整命中仍为零。另有 18 张输出无法解析为 Molfile。见 `markush-nonnumeric-alias-audit/runtime-alias-graph-validation.json`。

在 57 张运行时 Markush 组装诊断图中，18 张 Molfile 未通过化学有效性检查，其中 17 张在 kekulization 失败，1 张在原子属性检查失败。18 张的原子数与定位输出一致，只有 12 张的边端点也一致。尝试逐个调整候选芳香氮的氢数，3 张得到唯一通过有效性检查的图，其中只有 1 张的结构图与参考一致。该结果是离线诊断，未验证完整 Markush 标注。见 `markush-nonnumeric-alias-audit/runtime-molfile-failure-audit.json`。

从编号专项权重出发的终止损失消融完成 103 张官方 M2S 位置图配对。两臂逐图保留相同的 25/56 个正确位置锚点，完全正确的位置集合均为 4 个，分布在相同 2 张正例图上。74 张负例中，至少一次位置误报由 22 降至 21，只有一张失去误报。全域完整结构评测仍在运行。见 `numbered-termination.0ydFWj/official-position-paired.json`。

在同一官方 M2S 位置面板加入编号专项起始权重 `e8508606dbcc`。起始权重、普通续训和终止损失三组的正确锚点依次为 18/56、25/56、25/56，精确位置集合为 2、4、4。两个续训组相对起点均有 4 张正例图增加正确锚点，3 张新增可映射参考图，无正例倒退。74 张负例中有位置误报的图分别为 22、22、21。锚点增益在普通续训中已经出现。该评测仅覆盖编号位置。见 `numbered-termination.0ydFWj/official-position-from-start.json`。

复核编号专项起点与普通续训前 260 条配对中的一张小分子失分图（记录键前缀 `3fbdd92984be`）。原图反离子标作 SbF₆⁻，现有参考把它拆成中性 SbF₅ 和 F⁻。生产对照与普通续训均输出中性 SbF₆ 和游离 F⁻，编号专项起点输出中性 SbF₅ 和游离 F⁻。按原图提出的带负电 SbF₆ 参考重算，三组均未命中。冻结面板的原始分数仍按其参考统计。见 `numbered-termination.0ydFWj/starting-small-regression-label-audit.json`。

普通续训已与编号专项起点完成 882 张逐图配对，排除 62 张登记暴露样本后，小分子完整匹配由 142/365 降至 141/365，失分图为上述反离子标注偏差。线性多肽由 1/85 升至 3/85，新增一张修饰线性肽和一张短线性肽。Markush 完整匹配均为 0/75，环肽总命中持平。长线性肽新增 4 张正常终止，但四张均输出过多原子。见 `numbered-termination.0ydFWj/starting-checkpoint-control-complete.json`。

终止损失与普通续训在 72 张运行时原子定位图上配对。16 张多肽中，有坐标输出的图由 11 增至 14，原图 5 像素容差的元素一致微平均 F1 由 0.201 升至 0.243。只取两组均输出坐标的 11 张，F1 由 0.257 升至 0.267。新增坐标的三张图均输出过多原子，且记录中没有通过独立投影核对。小分子 F1 持平，32 张外部 Markush 的同项 F1 由 0.125 降至 0.122。见 `numbered-termination.0ydFWj/runtime-pose-{paired,control,termination}.json`。

以相同权重和运行时设置复跑新增坐标的三张多肽图，逐图核对原图哈希与坐标原子数。两张的 Molfile 和 SMILES 都未通过 RDKit 解析；第三张两种输出均可解析，但均有 352 个原子，参考为 294 个。三张均来自独立定位面板，在 882 张完整结构面板中没有同哈希图。见 `numbered-termination.0ydFWj/runtime-pose-gains-structure.json`。

将同一批多肽定位图与编号专项起点逐图对齐。16 张图中，起始权重、普通续训和终止损失分别在 12、11、14 张图上返回坐标。终止损失组比普通续训多出三张，其中一张恢复起点已有的坐标，两张首次返回坐标。五像素元素一致 F1 从起点的 0.209 升至 0.243，逐图配对自助法 95% 区间为 +0.008 至 +0.066。见 `numbered-termination.0ydFWj/runtime-pose-{starting-vs-termination,peptide-coverage-transitions}.json`。

前 506 对预测中，终止损失组有三张环肽从无法解析变为可解析。三张的元素计数、成键拓扑、键级及环尺寸均与参考一致，完整立体结构均未命中。按 RDKit 移除立体化学后，三张的规范 SMILES 皆与参考完全一致。见 `numbered-termination.0ydFWj/early-cyclic-parse-gains-topology.json`。

枚举上述三张环肽的不计立体化学图同构，逐个比对已指定的四面体构型。共 43 个参考中心，37 个正确，6 个漏标，每张漏 2 个。未发现构型相反或多标中心，三张参考均无指定双键立体构型。所有可用同构给出相同计数。见 `numbered-termination.0ydFWj/early-cyclic-parse-gains-stereo.json`。

在同三张环肽上启用运行时字符解码手性恢复。原始输出和字符候选的无立体化学拓扑均正确。现有恢复规则跳过已带部分手性的输出，三张均未改写。单独核对字符候选，仅一张保留全部已指定构型且满足拓扑一致的扩展检查，三张候选均未完整命中参考。见 `numbered-termination.0ydFWj/early-cyclic-runtime-token-recovery.json`。

编号专项起点的终止损失试验完成 882 张配对。排除登记暴露后，231 张环肽中，可解析结构由 98 增至 104。不计立体的拓扑匹配由 82 增至 88，共新增 6 张，无拓扑命中丢失。该项使用可直接解析的 210 张参考；另有 21 张参考无法按字面 SMILES 解析。按冻结面板计入立体化学的完整结构匹配由 4/231 增至 5/231，新增一张芳香环肽。见 `numbered-termination.0ydFWj/cyclic-topology-paired.json`。

六张新增环肽拓扑命中均在 768 token 以下的参考分组中。49 张参考达到 768 token 的专利环肽，正常终止从 16 增至 33，其中 19 张新增、2 张丢失。19 张新增中，18 张仍输出过多原子，原子数绝对误差中位数由 119 降至 89；两组在该分组的可重建图与可解析结构均为零。见 `numbered-termination.0ydFWj/patent-long-ring-termination-trace.json`。

同一环肽面板回溯到编号专项初始化。对可直接解析的 210 张参考，起点、普通续训和终止损失的无立体拓扑命中分别为 84、82、88。终止损失相对普通续训新增的六张中，有三张恢复起点命中、三张首次命中；另有一张普通续训已命中并被保留。因此相对起点净增四张，原有命中全部保留。见 `numbered-termination.0ydFWj/cyclic-topology-{starting-vs-termination,gains-from-start}.json`。

六张新增拓扑命中中有五张未达到完整立体匹配。枚举不计立体化学的同构后，其 69 个已指定四面体中心中有 58 个构型正确、11 个漏标，未发现构型相反或多标。以酰胺或酯相邻的 α 碳子结构归类，62 个此类中心漏标 8 个，其余 7 个中心漏标 3 个。见 `numbered-termination.0ydFWj/cyclic-topology-gains-stereo-environment.json`。

将已有图像楔键分类器接到五张立体失分环肽的运行时预测坐标上。沿用长环肽诊断的 0.025 阈值，使用等比白底补边和局部墨迹对齐，每图提出 36 至 56 条楔键。五张均未通过保留原拓扑与已指定构型的扩展检查，完整命中仍为零。该离线探查使用运行时坐标，图像预处理与原分类器校准流程存在差异。见 `numbered-termination.0ydFWj/cyclic-pixel-stereo-probe.json`。

在相同五张图上，把像素楔键候选限制为从预测 Molfile 中尚未赋值的潜在手性中心出发。逐图核对 Molfile 和定位输出的原子数及键端点索引。候选数从 237 降至 15，其中一张没有候选。五张输出仍无一通过保留原拓扑和既有立体构型的扩展检查。该试验使用相同的低阈值和离线图像预处理。见 `numbered-termination.0ydFWj/cyclic-pixel-stereo-gated.json`。

逐条应用上述 15 个受限楔键候选，无一通过完整立体扩展检查。加入零编辑回放后发现，离线组装器在五张图上均不能从运行时坐标和键列表复现原始立体 SMILES。因此这条重组路径的失败无法用来衡量单条像素楔键是否正确。后续应在原始 Molfile 上做局部手性编辑，并以零编辑回放核对序列化。见 `numbered-termination.0ydFWj/cyclic-pixel-stereo-single.json`。

改为在原始预测 Molfile 上局部赋值。五张零编辑回放均复现原立体 SMILES。逐条应用 15 个图像候选，全部通过原拓扑与已指定构型保留检查，其中 11 个与参考立体构型相容，覆盖三张图。单条编辑的完整命中仍为零。逐候选评分仅用于离线诊断，尚未验证免参考的多中心合并。见 `numbered-termination.0ydFWj/cyclic-molfile-local-reference.json`。

在原始预测 Molfile 上合并局部手性编辑，每个未指定中心按图像分数选最高的可用候选，参考结构只参与最后评分。五张诊断图中四张通过拓扑、既有构型及 Molfile 往返检查，其中两张恢复完整立体结构，一张仅补对部分中心，另一张补入错误构型。第五张无楔键候选。该规则仍需在独立面板上测试误补率。见 `numbered-termination.0ydFWj/cyclic-molfile-combined.json`。

锁定的像素楔键合并规则在其余 83 张基础拓扑已命中的环肽图上完成运行时复评。排除前述五张诊断图、登记暴露样本及与楔键训练或校准图相同的图像哈希。完整立体命中从 5/83 增至 19/83，新增 14 张，原有命中全部保留。68 张通过合并及序列化检查，其中 30 张的编辑结果与参考构型不相容。该面板按已知拓扑正确筛选，结果不能外推至全部环肽；新增错误归因另行复跑。见 `numbered-termination.0ydFWj/cyclic-molfile-holdout-summary.json`。

按环肽类型复算同一 83 张图。中等头尾环肽由 0/10 升至 3/10，7 张接受补标，结果均与参考构型相容。内酰胺套索肽由 0/18 升至 1/18，17 张接受补标，其中 11 张补标后的构型与参考不相容。分层结果可用于后续选取校准数据，组内样本量仍小。见 `numbered-termination.0ydFWj/cyclic-molfile-holdout-groups.json`。

归因复跑覆盖全部 83 张，主评测的逐图输出指标一致。68 张接受补标，改前均与参考构型相容；改后 38 张仍相容，30 张引入了不相容构型。只补一个中心的 24 张中仍有 8 张引入错误。规则在该面板增加 14 张完整命中，但错误补标的比例为 30/68，当前证据仅支持离线诊断。见 `numbered-termination.0ydFWj/cyclic-molfile-attribution-summary.json`。

复核 MolNexTR 推理成键分数向量化（`3599e14`）。以固定种子的 float32 七类分数矩阵交替运行新旧实现，各六次。64、256、512 原子的解码中位耗时分别由 47.70、1187.60、4770.54 ms 降至 0.69、19.51、104.19 ms。边类别、置信度映射和原地写回的概率逐元素一致。该计时只覆盖成键分数解码。

用同一编号终止权重在 CPU 上交替运行原版与向量化成键解码，各三次。固定的小分子和环肽图在两臂的 SMILES、Molfile、原子和键输出均一致。整图推理中位数分别为 5.66→5.59 秒、23.57→26.29 秒。共享主机上的两例未显示一致的端到端提速。见 `numbered-termination.0ydFWj/vectorized-edge-runtime-timing.json`。

按编号专项训练表、位置配额和种子 42 复算坐标计数消融实际会读取的前 1,024 个微批次。按参考序列长度和坐标字段筛选，29 个微批次符合计数监督条件，分布在 26/128 次更新中；其中 23 次各一条，3 次各两条。该短程试验能验证训练通路，监督覆盖率限制了对损失强度的判断。见 `coordinate-count.Qk872s/coordinate-count-schedule-coverage.json`。

从长环肽回放表抽取前 24 条记录，以正式 tokenizer 构造移位训练标签。209 至 296 个原子的参考均与坐标条数及 Y token 数逐条一致。使用 float16 logits 做偏高和偏低两组反传，梯度有限且方向与修正计数偏差一致，填充位置的梯度为零。该检查验证损失计算，模型效果仍以自由解码评测为准。见 `coordinate-count-replay.oJdZcw/coordinate-count-real-target-smoke.json`。

复算普通采样和长环肽配额两套 128 步计划，各 1,024 条训练图均可读取。逐条对冻结面板核对解析后路径、图像 SHA-256 和去立体化学的规范结构，两套计划均未找到现有暴露登记之外的匹配项。该检查限于本轮计划读取的样本和上述匹配方式。见 `coordinate-count-replay.oJdZcw/scheduled-replay-exposure.json`。

普通采样计数消融的对照保存检查点 `b4ccc12c0e0e`。相对起始权重 `e8508606dbcc`，编码器 351 个张量逐元素一致，解码器 196 个张量中 195 个发生变化，全部浮点权重有限。检查点全局步数和已有解码器优化器状态均为 128。见 `coordinate-count.Qk872s/control-checkpoint-weights-audit.json`。

核对上一轮 49 张长专利环肽的字符加坐标参考长度，全部低于 1,600 token 预算，最少余 59 token，中位余 517。普通续训正常终止的 16 张均超过各自参考长度；终止损失正常终止的 33 张中，31 张超过各自参考长度。两组已终止输出的超长中位数分别为 276.5 和 262 token。见 `coordinate-count.Qk872s/patent-ring-budget-headroom.json`。

用计数损失检查点 `419345a5ec82` 检查运行时 token 掩码设备端查表（`ce1dde6`）。一张小分子和一张外部 Markush 图在旧逐 token 掩码和新查表下返回相同的 SMILES、可解析 Molfile、原子和投影坐标。两张分别有 6 和 5 个输出原子。该验证覆盖两张 CPU 推理图。见 `coordinate-count.Qk872s/runtime-token-mask-valid-pose-parity.json`。

普通采样 128 步续训的四张 CPU 长环肽探查图均正常终止，均未重建分子图。最长样本的预测与参考均为 355 个原子，但预测有 560 条边，参考为 374 条。四张图的边数均高于参考。计数损失组仍在同面板解码。见 `coordinate-count.Qk872s/cpu-long-control-binding-audit.json`。

复算成键头预测坐标回放试验，训练以 0.35 概率用定位头预测替换参考坐标。长专利环肽的 17 张常规组，键数平均绝对误差从 154.65 降至 126.00；32 张大型组从 120.97 升至 144.53。49 张两组可解析结构均为零，正常终止从 37 降至 27。全域配对中，小分子增加两张完整命中，Markush 和环肽逐图命中持平。见 `edge-pose-replay.106W9I/paired-edge-count-errors.json`。

普通采样计数损失的四张长专利环肽 CPU 对照完成。正常终止由 4/4 降至 2/4，可解析结构均为 0/4。原子数平均绝对误差由 62.0 升至 66.5，键数平均绝对误差由 156.75 降至 126.75。该子集按参考长度等距抽取，完整 882 张面板仍在评测。见 `coordinate-count.Qk872s/cpu-long-paired-score.json`。

普通采样对照已输出的前 712 张与编号专项起点配对。排除登记暴露后，小分子完整命中逐图保持 122/322，Markush 严格匹配保持 0/60，线性肽保持 1/64。环肽完整匹配由 4/158 降至 1/158，两张失分图仍保留正确无立体拓扑，另一张变为无法解析。这是普通续训对照相对起点的前缀结果。见 `coordinate-count.Qk872s/initialization-control-prefix.t6CKQe/{report,lost-exact-review}.json`。

前 712 张中两例拓扑保持正确的环肽失分，全部无立体图同构给出一致的手性计数。大型头尾环肽判对 9/11 个参考中心，芳香环肽判对 6/8 个，两例各漏 2 个，均无构型判反或多标。见 `coordinate-count.Qk872s/initialization-control-prefix.t6CKQe/stereo-regression-centers.json`。

普通采样对照与编号专项起点完成全 882 张配对。排除 62 张登记暴露后，环肽完整匹配由 4/231 降至 1/231，三张失分均已在前缀核对。210 张可解析参考上的无立体拓扑命中由 84 降至 79，纯损失五张。小分子 142/365、线性肽 1/85、Markush 0/75 的完整命中逐图持平。见 `coordinate-count.Qk872s/initialization-control-full/report.json`。

对普通续训相对起点丢失的三张环肽，在 CPU 上以相同推理设置重跑普通续训和计数损失。两组逐图的可解析、无立体拓扑和完整立体匹配状态一致。两张仍保留正确拓扑但未完整匹配，第三张两组均无法解析。见 `coordinate-count.Qk872s/cpu-regression-paired-score.json`。
