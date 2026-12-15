# ChatGPT R2（commit 56a4091，PREREG v0.3）逐条处理

对话：ChatGPT 项目「TE项目」中的「P2-F预注册审稿」（与 R1 同一对话），思考强度高，2026-12-12 04:35 提交。
R2 裁定：修订后冻结（Minor Revision）。R1 的 12 条 P0 中 6 条闭合（01、02、04、06、07、08），6 条有残留（03、05、09、10、11、12）。不需要重做模型，不扩大 U2 网格，不因 smoke4 调低门槛。

| 编号 | R2 意见 | 处理 |
|---|---|---|
| P0-03-R2 | HSP 级 50% 去重不能保证同一位置的三个 partner 来自不同拷贝 | 采纳。f00 `map_hsps` 改为先收集全部 (query 位置, subject 坐标) 配对，同一 query 位置上 subject 坐标相差 ≤ 10 bp 的视为同一拷贝，只留最长 HSP 的一个；cov 只数去重后的比对 partner。去重比例写入轨道（dupfrac）。新增测试：部分重叠的同源 HSP（50 bp 比对重叠 + 2×40 bp 外延重叠，去掉 130 对）、query gap、真正不同的两个拷贝（cov = 2）。PREREG §1 |
| P0-05-R2 | 未检查 resL/resR；S-species 未用 independent；GCF/GCA 别名；prep 未调用 f04 | 采纳。f04 新增：两端已解析、S-elem 来自 A1 列表、S-species independent = 1（P2-A a05b 规则，新增第 6 个参数 panel12_truth_v2_o）、全部组装号为 GCF_ 的断言。S-species 变为 886 事件 / 208 基因组。prep_v1.sh 调用 f04，失败即停。PREREG §2 |
| P0-09-R2 | 负对照删除了宿主重复；真实基因组额外片段不能叫 FP | 采纳。f02 新增 nonehard 模式（保留宿主重复，切除锚点 ±3 kb，不插入），作 synp_neg2；§6.1 要求两个负对照占比都 ≤ 1%。§3.2 的「FP」改为「未核实调用」 |
| P0-10-R2 | f07 在 seed 1 就输出 STOP-mechanism | 采纳。seed 1 失败输出 PENDING_SEED2_CONFIRMATION；seed 2 用 `--seed2 results/seed1/q1_verdict.json` 复核，两次都失败才 STOP-mechanism。Q1 与 Q2 判定分开 |
| P0-11-R2 | 互补性上界没有真正参与 STOP；缺 pairs 被当作已排除；零救回时 CI 退化；CP 边界 | 采纳。S-elem 缺 pairs.tsv 即中止；comp_excluded 需要「已检验 + bootstrap CI 上界 < 2 + 保守上界 < 2」；保守上界 = 100 × CP 上界 × 失败事件数 / 总数；CP 在全部救回时取 1 |
| P0-12-R2 | 旧缓存可被复用；未检查必需基线、面板成员、坐标合法性 | 采纳。全新目录 /home/ji/p2f/v1；prep_v1.sh / single_v1.sh；tracks_v1 版本标记（f01 拒绝旧轨道）；MANIFEST_v1.sha256 训练前、评测前各校验；模型按清单哈希、解码按模型哈希复用；STEPS 写死；f05 校验 9 个必需 P2-A 方法、唯一事件 ID、坐标合法且不重叠；f07 校验面板恰为 6 个基因组 |
| P1-01 | 加 U0b-noTrackEncoder 诊断，不进门槛；f06 只查了 cpb 第一个槽 | 采纳。f01 `--notrkenc`；single_v1 训练第 8 个模型 U0bnte，不进 U2 候选、不参与裁定。f06 改为三个槽全查；§3.2 措辞改为「在该抽样诊断中未观察到变化」 |
| P1-02 | 门槛不需调整 | 同意，未改 |
| P1-03 | 四项诊断；不对称度量应为 \|dL + dR\| | 采纳。f05 新增 genome_quantiles.tsv（P10/P50/P90）、segments_by_support(_genome).tsv（真值 / 锚点 2 kb / 仅拷贝 / 无 支持分层，含长度分位）；U2 校准前后由 U1 与 U2final 并列给出；δ oracle 改用 \|dL + dR\| 并注明搜索范围差异。§4.4 |
| P1-04 | Q1 的 U2-final 是 in-sample | 采纳。f07 同时报 U2-OOF 的 S-elem acc10；§6.1 写明限定 |
| P2-01 | f01 顶部 docstring 旧措辞 | 待冻结前清理（不影响运行） |
| P2-02 | signed_errors 补齐四分位数 | 采纳（q25/q75 × L/R） |
| P2-03 | f10 报有效 partner 覆盖比例 | 采纳为报告要求，RESULT 中给出 |
| P2-04 | HSP 测试覆盖 | 采纳（见 P0-03-R2） |
| P2-05 | 标签预算曲线报实际事件数 | 采纳为报告要求 |

## R3（commit 60e21f8）
R2 残留 6 条中 4 条闭合（03、05、09、10）。剩余两条及处理：

| 编号 | R3 意见 | 处理 |
|---|---|---|
| P0-11-R3 | 簇级救回率上界乘事件级失败比例，簇大小不均时不保守 | 采纳。改为 size-aware 最坏情况：m = ⌈UB × 失败簇数⌉，取失败事件最多的 m 个簇的全部失败事件；无法排除则不能判 STOP-performance |
| P0-12-R3 | 复用时没有重算 model.pt 哈希；P2-A 评测输入不在清单里 | 采纳。解码前重算 model.pt sha256 与 model.sha 比较；旁注绑定模型哈希 + 轨道哈希；pred.tsv、pairs.tsv 入 MANIFEST；f05 校验 pairs.tsv 列、取值与事件子集关系 |
| 非阻塞 | §3.2「拷贝通道不泄漏」措辞；单连接聚类应写明 | 采纳，已改 |

R3 结论：两项修复后即可冻结，不再做架构层面修改。

## R3 确认（commit 3b8b50e）
ChatGPT：两条均闭合，未发现新增阻塞错误，**可冻结 v1.0**；建议用新版 prep_v1.sh 生成最终 manifest 后冻结。
