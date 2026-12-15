# P2-F stage-audit R1 — 独立复核请求（负面收束）

请你作为独立审阅者，读公开仓库 **JiWang-Unige/is-libfree-p2f-ishmm-audit**（main，commit 见文末）的全部代码与中间表，判断这条研究线的**负面收束是否成立**，以及负面结果是否可能来自实现错误而非方法本身。请直接读仓库文件，不要只凭本提示的摘要。

## 背景（一段话）
细菌插入序列（IS）注释：目标是在单个基因组里、不依赖目标家族库，找到 IS 元件并给出 bp 级左右边界。P2-F 参照 Vipsania（掩码序列预测 + 网络内嵌可微 HMM）构建 IS 结构模型：盲点双向膨胀卷积编码器 + 21 状态 IS 拓扑 HMM，发射通道包括拷贝间对位碱基、拷贝存在（cov 分箱）、IR/TSD 信号、转座酶锚点。四档监督 U0a / U0b / U1 / U2（U2 = 事后用标签选内缩 δ 和最短长度，fold_v1 OOF）。对手是同一项目里的规则基线 maxB12（P2-A，私有正面线；本仓库只保留其逐事件 acc2）和 ISEScan(+TSD)、digIS(+TSD)。

## 结论（待你复核）
- Q2 头对头：U2 − maxB12 的 S-elem acc2 = −69.8 pp [−75.5, −60.2]（seed 1）、−68.7 pp [−74.5, −58.8]（seed 2）。冻结裁定 INCONCLUSIVE（STOP-performance 要求 CI 半宽 ≤ 3 pp，实际 7.7；互补性保守上界 6.2 pp 未排除）；按项目通用规则（CI 整体 < 0 = 明确输给最强基线）建议停止。
- Q1：mechanism_status = STOP-mechanism（seed 1 PENDING → seed 2 确认）；U1 两个 seed 都只因保留宿主重复的负对照 neg2 占比 1.5% > 1% 不满足非退化。
- 诊断：模型 ≈ CopyOnly 平凡基线；边界对称外扩约 8 bp；F-14 事后诊断认为外扩来自对所有拷贝对取并集（单条 HSP 越界中位数 +1 bp），拷贝多数投票可到 acc2 0.622，仍比 maxB12 低 19.0 pp [−25.4, −11.7]。

## 请逐项给出 PASS / WARN / FAIL 与证据（文件:行号）
A. **诚信清单**：
  1. 门槛是否在看结果前写死（PREREG v1.0 冻结记录、freeze/MANIFEST_v1.sha256），冻结后的偏离（DECISIONS F-10、F-11、F-14）是否只是实现修复 / 诊断、没有改门槛或挑结果；
  2. 主数字能否从 `results/seed*/selem/pred_events.tsv` + `sets`（elem_cl_v1）按 PREREG §4.5 独立重算（分组 bootstrap 10,000 次，seed 20261209）；
  3. verdict.json / q1_verdict.json 是否按 PREREG §6 的优先级与条件正确得出（含 STOP-mechanism 需 seed 2 的逻辑）；
  4. 有无数据泄漏：训练池 / S-elem / 合成面板 / 封存集隔离（f04_sets.py 的断言，F-12）；U2 的 OOF 选择是否真正按折隔离；
  5. 运行完整性：fail-closed、哈希绑定、复用规则是否可能让旧模型或旧解码混进正式结果；
  6. 报告是否与表一致（RESULT_P2-F.md 的每个数字回到 results/ 中的文件）。
B. **实现正确性（重点：负面是否是 bug）**：
  1. f00_tracks.py 的 HSP → 逐位置 cov / cpb 映射（0-based 半开坐标、负链、去重、PW 聚类）；
  2. f01_ishmm.py 的 HMM 拓扑、发射、Viterbi 解码到片段的坐标换算；
  3. f05_eval.py 的事件中心 acc2、有符号误差方向、δ 内缩方向、U2 网格与 OOF；
  4. f07_identify.py 的非退化 / 元件级 / 边界级判定；
  5. diag/d01–d03 的诊断逻辑是否支持「外扩来自拷贝并集而非坐标错误」。
C. **领域正确性**：IS 末端 / IR / TSD 的处理与细菌 IS 生物学是否一致；拷贝证据作为边界信号的局限是否被正确描述；单拷贝元件盲区、宿主重复假阳性的解释是否合理。
D. **结论措辞**：负面结论的范围是否恰当（限本架构、证据、预算，开发集，两个 seed）；有没有过度推广（如「无监督方法都不行」）。
E. 你认为**必须修**才能关闭的问题（P0）、建议修的（P1），以及如果发现实现错误，最小的修复与重跑方案。

最后请给一句总判定：负面收束 **成立 / 有条件成立 / 不成立**。
