# P2-F Vipsania 式无监督 / 弱监督 IS 结构模型（MLM + 可微 HMM）

来源：用户 2026-12-12 要求「并行推进参照 Vipsania 架构的研究，看这种想法用于 IS 模型的效果」。这条线原是 SYNTHESIS 里暂缓的 C5，现由用户启动。主会话决定见 DECISIONS G-19。

## 背景
- Vipsania（Gaius-Augustus/Vipsania，bioRxiv 10.64898/2026.08.26.747235）用 masked language modelling 训练。网络里嵌有 HMM（hidten 可微 HMM 层），基因结构作为解释序列所需的隐状态自己涌现，从不看参考注释，推荐在目标基因组上做短时微调。实现用 TensorFlow，依赖 bricks2marble 和 hidten。
- 调研时的分歧（SYNTHESIS 第 48 行）：IS 在细菌基因组里很稀疏，纯照搬时隐状态可能不可辨识。AI Studio 认为机制上不可能，ChatGPT 认为只是难。本方向要用实验回答这个分歧。

## 问题
1. 用 IS 结构 HMM（host → TSD → TIR_L → 转座酶 ORF / body → TIR_R → TSD → host，加正反链和残缺拷贝状态），以 MLM 或序列似然为目标在细菌基因组上训练，IS 边界能否不靠标签涌现？
2. 加入少量弱监督（转座酶 HMM 命中作为锚点，或 strict 标签只用于选模型）后，相对经典工具表现如何？
3. 在目标基因组上做测试时微调（Vipsania 的 --finetune），在未见家族或远缘基因组上有没有帮助？

## 方法建议（PREREG 定稿前可调）
- **先做机制 smoke**，最便宜的一步：在合成序列（已知 IS 插入的模拟基因组）和 1–2 个真实基因组上，检查状态是否可辨识、是否出现退化解（全部归为 host）。
- **三档监督强度**：
  - U0 纯无监督；
  - U1 锚点弱监督，用 pyhmmer 找转座酶 ORF 作为 body 状态的软约束；
  - U2 结构先验加少量 strict 标签，只用于选模型。
  比较三档，回答「要多少监督才够」。
- **骨干**：Vipsania 原架构，或「冻结 GLM 嵌入 + hidten HMM 层」。后者可与 P2-E 共享骨干，由 P2-E 先做冻结嵌入。
- **数据**：未标注训练可用 shared/sealed_v2 中 D-NEW-TRAIN 物种的基因组，加 D-P1 训练折的基因组。封存物种和基因组（T-*）不进任何训练，包括无监督训练，否则就不再是封存。
- 评测标签只来自 D-P1 / D-NEW-DEV 的 strict 本体真值。

## 对手与门槛（在 PREREG 里先写定）
- 基线：ISEScan(+TSD)、digIS、P2-A 的 max(B1,B2)，以及 P2-E 的监督微调。
- 主终点：端到端事件 F1@±2 bp，按元件簇 bootstrap CI；另报 TIR/TSD 状态与真值的重合度。
- 判定按 P2_DATA_PROTOCOL 的门槛：GO ≥ +5 pp 且 CI 下界 > 0；持平按 CONTINUE；STOP 需功效足够、CI 上界 < +2 pp、无子组增益，或机制上做不到（smoke 中状态退化且锚点也救不回）。
- 立足点：即使总分不赢，只要在无 TSD 或无 TIR 的家族（IS110、IS200/IS605）、未见家族或远缘基因组上更好，或标签成本更低，也算立足点②/③。

## 推进与规则
- smoke → 单 seed → 扩规模；PREREG 交 ChatGPT（「TE项目」，思考 high）审一轮再跑。
- 算力：
  - 机制 smoke 用 CPU 或小 GPU 即可。ont 上 CPU ≤ 8 核，避开逻辑核 0 和 8；GPU 用前先查 nvidia-smi 和 TE_GPU_CLAIM。
  - win3090 只在数据能下载、磁盘充裕时用；
  - 要上 Baobab 或 CAU，先给主会话报价。
  - 长任务分片落盘、可续跑，并挂内存守护。
- 收束前做 stage-audit：负面结果建公开仓库，ChatGPT 和 AI Studio 双审；正面结果用私有仓库，ChatGPT 先审。建新仓库前先告诉主会话仓库名。
- DECISIONS.md 和 LOG.md 放在本目录；只提交 directions/P2-F；shared/ 只由主会话发布。回复用简体中文。不删除任何东西。
