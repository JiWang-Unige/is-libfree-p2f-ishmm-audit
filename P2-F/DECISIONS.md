# DECISIONS — P2-F（Vipsania 式 IS 结构模型）

格式：编号｜日期｜方案｜选择｜理由。主会话决定见仓库根目录 DECISIONS.md（G-19 启动本方向）。

**F-01｜2026-12-12｜封存隔离（G-14/G-16 落到基因组级）**
- 核对：D-P1 的 517 个基因组与 sealed v2 中 T-* 事件所在的 568 个组装交集为 0。但 `dp1_tfamily_supplement.tsv` 的 72 个 T-FAMILY 事件分布在 45 个 D-P1 基因组里；D-NEW 的 385 个组装中有 106 个同时含 T-* 事件。
- 选：这 45 个 D-P1 基因组、106 个混合 D-NEW 组装，以及全部 T-* 组装，**不进入 P2-F 的任何步骤**：无监督训练、目标基因组微调、模型选择、评测都不用。理由：无监督训练会读到整条基因组序列，基因组里只要有一个封存元件，它的序列就会被模型看到。
- D-NEW 的基因组不在 ont（P2-D 在别处挖掘）；D-P1 去掉 45 个后还剩 472 个基因组，无监督训练够用。暂不调 D-NEW，需要时再找主会话。

**F-02｜2026-12-12｜实现方式：按 Vipsania 原理用 torch 重写，不直接用 Vipsania 代码**
- 读了 ont 上已装的 Vipsania 1.1.0 / hidten 1.0.0 / bricks2marble 0.1.3 源码。Vipsania 的 HMM 是 `bricks2marble.AnnotationHMM`，拓扑写死为真核基因结构（12 + 3×内含子链个状态）。发射有三部分：
  1. 可训练的 stream emitter，作用在网络嵌入上；
  2. **冻结**的核苷酸发射器，写入遗传密码、起止密码子和剪接信号；
  3. repeats emitter，输入是软屏蔽的重复序列。
- 含义：Vipsania 的基因结构并非从零涌现。MLM 训练的是嵌入和 stream emitter，可辨识性很大程度来自写进 HMM 的生物学先验。SYNTHESIS 里两家 AI 争论的「纯 Vipsania」，Vipsania 自己其实也没做到。
- 选：用 torch 重写一个 IS 版本，保留 Vipsania 的核心要素：
  - 掩码语言模型目标：盲点编码器，每个碱基都只由上下文预测，等价于每个位置各掩一次的 MLM；
  - 网络内嵌 HMM 层，按 IS 拓扑连接：宿主 ×3 → TIR_L 链 → body → TIR_R 链 → 宿主，IS 类别 C = 2；
  - 每个状态都有基于嵌入的发射；
  - 结构化的生物学发射：拷贝对位碱基、TIR 臂、TSD；
  - 重复序列作为输入；
  - 在目标基因组上训练。
  不改 Vipsania 原代码：它的 AnnotationHMM 拓扑和发射器都绑定真核基因，改起来比重写还难。
- IS 版的「拷贝发射」：某个碱基若在基因组其他拷贝里有对位碱基（自身 blastn 比对 HSP 逐碱基映射，两端再无空位外延 40 bp），IS 状态可以选择「照抄其他拷贝」来预测它。这是 MLM 意义下的跨拷贝可预测性，不用任何标签；边界就是可预测性中断的位置。核查（smoke 基因组，见 LOG）：真值元件内部一致率约 1.00，紧邻的 20 bp 侧翼为 0.2–0.9。

**F-03｜2026-12-12｜监督强度分档细化（BRIEF 的 U0/U1/U2 → 四档）**
- 依据 F-02：BRIEF 的 U0（纯无监督）在 Vipsania 语境里有两种理解。
- 选：
  - **U0a 纯 MLM**：只有序列和 IS 拓扑，没有任何 IS 特异信号。检验 AI Studio 的「机制上不可能」。
  - **U0b Vipsania 对等**：U0a 加上无标签的结构信号，包括拷贝发射、TIR 臂分、TSD 长度观测通道，以及编码器的轨道输入。这对应 Vipsania 的冻结生物学发射加重复序列输入；发射参数由似然无监督学习。
  - **U1 锚点弱监督**：U0b 加转座酶锚点通道（复用 P2-A 的 pyrodigal + pyhmmer 锚点，profile 是 ISEScan clusters 和 digIS fams）。P(锚点 | 宿主) 固定为 1e-3，作为软约束；P(锚点 | IS 状态) 由学习得到。
  - **U2**：U1 加结构先验（长度 / 拓扑超参）；strict 标签只用于选模型（seed、类别数、超参），不进损失。
  - 「要多少监督才可辨识」按这四档回答。

**F-04｜2026-12-12｜smoke 数据**
- 合成：宿主取 GCF_037713025.1（锚点最少的非封存、非供体基因组），切除全部锚点 ±3 kb 和自身重复区，取 1.5 Mb。供体是 11 个家族各一个 D-P1 真值 body（IS110、IS200/IS605、IS630、IS3、IS4、IS5、IS1、IS256、IS30、ISL3、IS66），每个插 1–5 个拷贝，随机方向，按家族复制 TSD，每个拷贝 0.5% 替换，含少量截短拷贝。共 30 个拷贝，IS 占 2.3%。另建一个不同 seed 的副本 syn2。IS21、IS481 不作供体，因为封存补充集是这两个家族。
- 真实：GCF_013488105.1（IS110 10 个、IS4 7 个等，共 22 个事件）和 GCF_901543625.1（IS200/IS605 11 个、IS630 4 个，共 16 个），都不在 45 个补充集基因组内。
- 这 2 个真实基因组、合成宿主 GCF_037713025.1 和 7 个供体基因组（GCF_000018185.1、GCF_000017085.1、GCF_000364385.3、GCF_000520895.1、GCF_000784925.1、GCF_001077555.2、GCF_001573085.1），**不进入后续的确认性评测集**，因为它们的结果在 smoke 阶段已被看过。
- smoke 只判断机制：是否可辨识、是否退化。不据此调整任何门槛。

**F-05｜2026-12-12｜smoke v1：U0b 全基因组退化为 IS；加入「拷贝存在」观测通道**
- 结果（logs/smoke_v1.log，runs/smoke_v1/）：U0b 训练 300 步后，syn1 的 IS 占比 1.000（真值 0.023），acc2 = 0；GCF_013488105.1 的 IS 占比 0.9999，acc10 = 0.045。整条基因组都落在 body 状态，偶尔经过 TIR 链。其余 v1 运行（U1 已开始、U0a 未开始）在得出这个诊断后中止，部分输出保留在 runs/smoke_v1/。
- 机制：v1 中 body 状态的发射是宿主的超集（多一个「照抄其他拷贝」项）。没有拷贝对位的位置，两者的发射完全相同；对位存在的位置，body 至少不差。似然里没有任何力量把这些位置留给宿主，最优解就是全部 IS。这正是 SYNTHESIS 里 AI Studio 担心的不可辨识，在这里表现为退化，而不是随机。
- 修正（属 smoke 阶段的机制修正，PREREG 尚未冻结）：把「此处有无其他拷贝」（cov 分 4 箱：0 / 1 / 2–3 / ≥ 4）作为观测通道，由各状态组发射，对应 Vipsania 的 repeats emitter。初值让宿主偏向「无拷贝」（logit 3:0:0:0），IS 组偏向有拷贝；参数由无监督似然学习，不用标签。U0a 不受影响，仍为纯 MLM。加 `--no_covobs` 开关可复现 v1。
- 预期代价：单拷贝 IS 在 U0b 下无法检出，非 IS 重复（rRNA 操纵子等）会被判成 IS。前者由 U1 锚点补救，后者由 U1 的锚点约束过滤。这两点都会在 smoke2 中检查。
- 同时把前向算法改成 TorchScript（数学不变），单通道 4 线程约 2.5 s/步。

**F-06｜2026-12-12｜smoke2/3 结论与单 seed 配置**
- smoke2（v2，加拷贝存在通道）与 smoke3（v3，逐拷贝因子化）的数字见 PREREG §3。
- 选：
  - 拷贝通道采用 v3 逐拷贝因子化。IS 状态组下各对位碱基独立地以 1 − ε_g 一致，ε_g 学习；宿主下固定为 1/4。理由：v2 的混合形式取 3 个拷贝的平均，侧翼的偶然一致不受罚。v3 在两个合成集上 acc2 都从 0.33 升到 0.50；GCF_013488105.1 的 acc10 从 0.32 升到 0.59；GCF_901543625.1 的 acc10 从 0.06 升到 0.38，其中 IS200/IS605 从 0 升到 0.45。
  - 保留 v2 混合形式作为单 seed 的消融（U1mix），也作 U2 的候选底模型。
  - U2 网格改为解码阶段的超参（内缩 δ × 最短片段 × 底模型），取消训练配置网格（PREREG §5 偏离 v0.1）。理由：smoke 的误差来自系统外扩和碎片；每个训练配置要约 2 h。
- 不改的：门槛（PREREG §6）、评测集、对手。
- 风险，事先写明：真实基因组上 acc2 很可能远低于 P2-A 的 0.81，因为参照拷贝在真值边界外普遍还一致 5–8 bp。若主比较为 STOP，P2-F 的价值看 §6.1 的可辨识性回答和 §6.3 的互补性。

**F-07｜2026-12-12｜ChatGPT R1 预注册审阅：修订后冻结（Major）；逐条处理见 discussion/CHATGPT_prereg_R1.md**
- 对话：https://chatgpt.com/g/g-p-6aff20a462a08191bddc0ab485ec6377-texiang-mu/c/6b1ca66d-2cbc-83eb-a5f5-939b88fd09b2（TE项目，思考 high，读 f13b1cb）。P0 12 条、P1 8 条、P2 5 条。
- 主要事实修正：
  1. **坐标**（P0-01，已核实）：truth v2 和 P2-A 锚点都是 0-based 半开区间（P2-A PREREG §0：body = T[b0:b1]；a01_anchor 写 begin − 1, end）。核查结果：在 IS3/4/5/ISL3/IS256/IS30 事件上，`s[b0:]` 起点处 TIR 首 3 碱基吻合 40 例，按我原来的口径 `s[b0−1:]` 只有 3 例。P2-F 原来按 1-based 闭区间处理，左端偏 1 bp；f00 读锚点也多减了 1。全部改为 0-based 半开，smoke 用修正后的坐标重跑（smoke4）。v1–v3 的 smoke 数字保留，标注「修正前」。
  2. **补充集基因组数是 44，不是 45**：F-01 把 supp_genomes.txt 的表头算进去了，被新加的断言发现。被排除的仍是这 44 个，加上那个无害的 "genome" 字符串，所以实际排除集合没有变化（f04 重跑后训练池和 S-elem 与之前逐行相同）。
  3. **HSP 未去重**（P0-03）：同一拷贝位点的重叠 HSP 可能占据多个对位槽，逐拷贝因子化会重复计数。改为按 query 和 subject 各自 ≥ 50% 重叠去重，外延不得落回本拷贝；cov 改为去重后的位点数。
- 定义与措辞：
  - 目标函数改称「复合发射目标」，不再说严格 MLM 或联合似然（P0-02）；轨道对 x_t 的依赖由 f06 量化；
  - 四档改称证据类型，不再称为递增的标签剂量（P0-04）；U2 = 有监督的事后边界校准（P0-06）；
  - 边界链改称左右边界状态，不是 TIR（P1-01）；
  - 结论措辞用操作上可恢复（P0-09、P1-07）。
- 新增：
  - 诊断模型 U0b-hostlearn 和 U1 锚点先验 1e-2 / 1e-4（P0-04）；
  - U2 分成 OOF 与 final，S-species 只用冻结的 final，平局规则写死（P0-06）；
  - 一对一匹配（P0-07）；U2-final 的全基因组指标（P0-08）；
  - AnchorOnly / CopyOnly 基线、新合成面板（3 hard + 1 easy + 1 负对照）、f07 的 Q1 判定（P0-09）；
  - 裁定表与 verdict.json，Holm 只用于三个单家族（P0-10）；
  - 互补性的救回计数与 Clopper-Pearson 上界，措辞限于「候选源潜力」（P0-11）；
  - 全链 fail-closed 与原子写（P0-12）；
  - Viterbi 硬掩码（P1-03）、拷贝数分层按实现重定义（P1-05）、困难合成场景（P1-06）、Q3 等计算量对照（P1-08）、标签预算曲线、δ oracle、侧翼一致性诊断（R1 §5–6）。
- 采纳 ChatGPT 建议的裁定数字（GO-specific 要求困难家族 ≥ +10 pp 且 CI 下界 > 0，总体 ≥ −2 pp；CONTINUE 要求 Δ ≥ 0 且 CI 下界 > −2 pp）。理由：比 v0.2 更可操作，并且在看任何正式结果之前写定。
- 单元测试 7 项全部通过（test_p2f.py）。

## F-08 ChatGPT R2 的处理（2026-12-12）
R2（commit 56a4091）裁定 Minor Revision：R1 的 P0 闭合 6/12，残留 6 条，均为局部实现问题。逐条处理见 `discussion/CHATGPT_prereg_R2.md`。要点：
- **HSP 逐位置去重**（P0-03-R2）：同一 query 位置上 subject 坐标相差 ≤ 10 bp 的配对视为同一拷贝。cov 和 cpb 语义随之变化，所以全部轨道重建（tracks_v1），旧轨道作废但保留不删。
- **全新运行目录** /home/ji/p2f/v1 与 prep_v1.sh / single_v1.sh（P0-12-R2）：清单哈希校验、模型 / 解码按哈希复用、步数写死。旧 prep_chain.sh、single_chain.sh 及其输出保留，不再用于正式实验。
- **S-species 重定义**（P0-05-R2）：加 independent = 1 和两端已解析，1,334 → 886 个事件。训练池（32）和 S-elem（1,372 / 206）不变，已核对与 v0.3 逐行一致。
- **第二个负对照**（P0-09-R2）：synp_neg2 保留宿主重复。§6.1 非退化改为两个负对照都 ≤ 1%。这一条比 v0.3 更严，改在看结果之前。
- **STOP-mechanism 需 seed 2 确认**（P0-10-R2）；**互补性排除需保守上界**（P0-11-R2）。
- **新增诊断模型 U0b-noTrackEncoder**（P1-01），不进任何裁定。
- 所有改动都发生在正式模型训练和面板解码之前；没有任何正式结果被看过。

## F-09 PREREG v1.0 冻结（2026-12-12）
ChatGPT R3 确认 3b8b50e 可冻结。prep_v1 于 05:45 完成；按 R3 版 prep_v1.sh 的命令重写清单（加入 P2-A pred.tsv、pairs.tsv），校验通过，存为 `freeze/MANIFEST_v1.sha256`（sha256 4655ee4a…5b7e）。ont 上 v1/scripts 与仓库逐文件一致。此后任何改动都记为偏离。

## F-10 偏离：f05 的 pairs 子集检查范围（2026-12-12）
seed 1 训练、解码完成后，f05 在 20:00 fail-closed：「pairs.tsv events not a subset of the P2-A pred.tsv events」。核查：P2-A 的 pairs.tsv 有 2,617 个事件，dec_a_elem/pred.tsv 有 1,505 个；多出的 1,113 个**全部不在** S-elem 评测集（1,372 个）里，是 P2-A 其他设置的事件。评测集内 pairs 覆盖 1,371/1,372，且全部在 pred.tsv 中。所以这是检查写得过宽，不是数据错位。
- 处理：检查改为只对评测集内的事件做（pairs 先按评测集过滤），并打印覆盖数。缺的 1 个事件按原代码记 P2-A 未答对（对互补性略偏宽松，影响 ≤ 1/1,372）。
- 不改任何门槛、模型、轨道或解码。新增 `resume_eval_v1.sh`：除 f05 外按冻结清单校验，f05 新哈希（a871c95c…2584）钉在 `MANIFEST_v1_F10.sha256`，逐个复核模型哈希，然后重跑 single_v1.sh 的第 3–5 步。失败时的 selem 输出另存为 `results/seed1/selem.failed_f05`（未读取指标）。

## F-11 seed 1 结果与 seed 2 启动（2026-12-13）
- seed 1 在 2026-12-12 23:48 写出 SINGLE ALLDONE（F-10 续跑）。结果见 `RESULT_P2-F.md` 和 `results/seed1/`。
- 头对头：Δ = −69.8 pp，CI [−75.5, −60.2]；冻结裁定 INCONCLUSIVE（STOP-performance 要求半宽 ≤ 3 pp，实际 7.7 pp；保守互补上界 6.2 pp）。按用户通用规则（CI 整体 < 0），建议停止性能线。
- §5.6 扩规模条件全不满足 → 不跑 seed 3，不评测 S-species。
- Q1：mechanism_status = PENDING_SEED2_CONFIRMATION（U1 只在 neg2 上占比 1.5% > 1%）。按 §6.1 跑 seed 2：`single_v1.sh 2`，2026-12-13 23:22 启动。
- 为让 seed 2 用同一冻结流程，ont 上 `MANIFEST_v1.sha256` 中 f05 一行换成 F-10 的新哈希（a871c95c…），其余 273 行不变；原清单另存为 `MANIFEST_v1.frozen.sha256`（与仓库 `freeze/MANIFEST_v1.sha256` 一致）。新清单 sha256 3a9fc296…6e。属于 F-10 的延续，不是新的偏离。

## F-12 G-22 自查：72 个封存补充事件（2026-12-14）
主会话 G-22（7e32a00）：shared/splits_DP1*.tsv 含 sealed_v2/dp1_tfamily_supplement.tsv 的 72 个封存补充事件（44 个基因组）。P2-F 自查结论：**无污染，不需要重跑**。
- 设计上已隔离：f04_sets.py 把补充文件作为输入，44 个补充基因组整体列入 excluded_genomes（reason = supplement_T-FAMILY_genome），并在 prep_v1 时断言通过（`sets/isolation_assertions.txt`：pool / S-elem / S-species 的基因组 ∩ 补充基因组 = 0；补充事件 ∩ S-elem / S-species 事件 = 0）。
- 用 shared/sealed_v2 当前文件独立复核（sha256 a022d61f…，与 ont 上 prep 用的 /home/ji/p2f/dp1_tfamily_supplement.tsv 一致）：S-elem 1,372 事件 / 206 基因组、S-species 886 事件、训练池 32 基因组、评测基因组、合成面板宿主和 11 个供体事件、seed 1 的 pred_events，与 72 个事件和 44 个基因组的交集全部为 0。
- U2 校准（OOF 与 final）和选模只在 S-elem 上做，因此也不含这 72 个事件。无监督预训练只用训练池 32 个基因组，同样不含。seed 2 使用同一 sets/，结论相同。

## F-13 seed 2 结果：STOP-mechanism 确认（2026-12-15）
seed 2 于 2026-12-14 14:12 写出 SINGLE ALLDONE（同一冻结流程，清单见 F-11）。f07（--seed2）输出 mechanism_status = **STOP-mechanism**：U1 在两个 seed 下都只因 neg2 占比 1.51% > 1% 不满足非退化。头对头 seed 2 与 seed 1 一致：Δ = −68.7 pp [−74.5, −58.8]，冻结裁定仍为 INCONCLUSIVE；按用户通用规则（CI 整体 < 0）建议停止性能线。P2-F 整体为负面收束 → 按规则建公开仓库，ChatGPT + AI Studio 双审（stage-audit）；建仓库前先告知主会话。

## F-14 事后诊断：约 8 bp 外扩的来源（2026-12-15，不在 PREREG 内，不改任何裁定）
stage-audit 前自查「负面是否来自实现错误」。新增 `scripts/diag/d01–d03`（ont `scripts/diag/`、输出 `diag/`，仓库副本 `results/diag/`），只读冻结的 tracks_v1、sets 和 seed 1 预测：
- d01：单条 HSP 的端点越界中位数 +1 bp，越界部分一致率中位数 1.0 → f00 坐标没有系统偏移；外扩来自 cov > 0 对所有拷贝对取并集。
- d02 / d03：按拷贝数多数投票定边界（truthfree，f = 0.75），acc2 0.622；比 U2 高 +50.9 pp [41.2, 58.4]，比 maxB12 低 −19.0 pp [−25.4, −11.7]。f 为事后选择。
- 处理：写进 RESULT §6 第 8 条作为解释。负面结论不变（换更好的拷贝证据编码，仍明确输给最强基线）。不开新实验：这属于 P2-A 的特征工程范围，建议由主会话决定是否交给 P2-A。

## F-15 F-14 不交给 P2-A；公开审阅副本的范围（2026-12-15，主会话决定）
- 主会话决定：拷贝多数投票**不交给 P2-A**。理由：它比 maxB12 还低 19 pp；P2-A 的 M1xh 已含拷贝偏移特征，信息重叠。
- 负面收束 → 公开仓库 JiWang-Unige/is-libfree-p2f-ishmm-audit（主会话确认名字和范围）。只含 directions/P2-F 的副本；P2-A 是正面线、仓库私有，副本中删去 P2-A 自有模型（M1 系列）的逐事件结果和汇总数字（行与列都删，RESULT 中写「见私有仓库」）；P2-E（正面线）的数字同样写「见私有仓库」。保留复核 −69.8 / −68.7 和 F-14 所需的规则 / 现成工具基线逐事件 acc2（maxB12、B0–B2、ISEScan(+TSD)、digIS(+TSD)）。本私有仓库的原文件不动。
