# LOG — P2-F

## 2026-12-12
- 读 BRIEF、根 DECISIONS（G-01–G-19）、P2_DATA_PROTOCOL、SYNTHESIS、prep_facts；P2-A 的 A1 S-elem 指标（1,505 事件）：ISEScan+TSD 0.647、max(B1,B2) 0.807（P2-A 自有模型的数字见私有仓库）；IS110 0.07–0.33、IS200/IS605 0.13–0.34、IS630 0.05–0.33（各方法区间）。
- ont 工作目录 /home/ji/p2f（scripts、tracks、synth、runs、logs）。torch 用 /home/ji/envs/te_benchmark（2.5.1，只读用，不往里装包）；blast / pyhmmer 用 /home/ji/envs/p2a。GPU 被 P2-A Evo 2 分片占用，smoke 全用 CPU（核 2–7、10、11，≤ 8 核）。
- 读 Vipsania / hidten / bricks2marble 源码 → F-02、F-03。
- f00_tracks.py：两个真实 smoke 基因组各约 8 s、峰值 0.55 GB。真值元件上的信号核查：拷贝对位碱基一致率，元件内约 1.00，侧翼 20 bp 为 0.2–0.9（IS110 侧翼偏高，可能因为它偏好插入相似位点）；IR 轨道在 IS3/IS4/ISL3 的确切边界 ±2 bp 处多数非零，IS110/IS200 基本为零，符合机制。
- f02_synth.py：syn1/syn2，各 30 个拷贝，IS 占 2.3%；锚点用 P2-A 的 a01_anchor.py（只调用，不改）。
- f01_ishmm.py：CPU 4 线程约 4 s/步（batch 12 × 6,144 bp）；Viterbi 解码 1.5 Mb 约 10 s。
- smoke_chain.sh 启动：{U0a, U0b, U1} × {syn1, GCF_013488105.1, GCF_901543625.1}，外加 U0b×syn2，每个 300 步，在目标基因组上无监督训练。结果写入 logs/smoke.log。
- smoke v1（U0b）退化 → F-05；smoke2 启动（加拷贝存在通道 + TorchScript 前向），日志 logs/smoke2.log。
- PREREG v0.2 推送（f13b1cb），交 ChatGPT R1：https://chatgpt.com/g/g-p-6aff20a462a08191bddc0ab485ec6377-texiang-mu/c/6b1ca66d-2cbc-83eb-a5f5-939b88fd09b2 。同时 ont 上跑单 seed 的 tracks（TRACKS_ONLY=1，确定性预处理，不涉及模型选择）。
- ChatGPT R1（discussion/CHATGPT_prereg_R1.md）：修订后冻结，12 条 P0 → F-07。核实坐标问题成立（0-based 半开），修改 f00–f05，新增 f06–f11、test_p2f.py（7 项全部通过）、prep_chain.sh、单 seed 链 single_chain.sh（fail-closed）。旧的 tracks/synth/sets 移到 tracks_v0/synth_v0/sets_v0 保留。f04 新版断言 15 项 OK；补充集基因组为 44（F-01 写成 45）。
- prep_chain.sh 启动（tests → tracks → smoke4 → 新合成面板 → 泄漏诊断）。tracks 每个基因组约 15 s。

## 2026-12-12 04:35 smoke4
- prep_chain: tests 02:57, tracks 03:46 (219), smoke4 04:32, panel 04:33（宿主 GCF_005280675.1, GCF_001900225.1, GCF_004028375.1, GCF_003288335.1）；泄漏诊断进行中。
- smoke4 结果写入 PREREG §3.2：真实基因组 acc2≈0、占比为真值 6–10 倍，困难家族仍弱。
- 05:00 提交 56a4091（R1 修订、smoke4、泄漏诊断、PREREG v0.3）并推送；ChatGPT R2 复审请求已发出（同一对话）。
- 05:10 ChatGPT R2：Minor Revision，R1 P0 闭合 6/12。按 F-08 处理残留：f00 逐位置去重、f04 隔离断言、f02 nonehard 负对照、f05 fail-closed 与互补性保守上界及新诊断、f07 面板成员与 seed-2 确认、f01 tracks_v1 版本校验与 --notrkenc、prep_v1.sh / single_v1.sh。测试 7/7 通过（新 HSP 测试）。
- 04:53 prep_v1 在 /home/ji/p2f/v1 启动（第三次启动：第一次 S-species 断言失败，按 P2-A 规则加两端已解析后通过；第二次被多余的 stale 检查挡住，已删）。训练池、S-elem 与 v0.3 一致；S-species 886 / 208。
- 05:25 ChatGPT R3：剩 P0-11（簇大小加权的保守上界）和 P0-12（重算模型哈希、P2-A 输入入清单），已修；R3 认定修完即可冻结。prep_v1.sh 正在 ont 上运行，不覆盖运行中的脚本，结束后再同步 prep_v1.sh 并按新命令重写清单。
- 05:40 ChatGPT 确认 3b8b50e 可冻结 v1.0。等 prep_v1 完成后同步新 prep_v1.sh、按新命令写清单，再冻结提交。
- 05:50 prep_v1 ALLDONE（05:45）。清单按新命令重写并校验（274 文件，sha256 4655ee4a…）。PREREG v1.0 冻结提交。
- 2026-12-12 20:00 seed1 f05 fail-closed（pairs 子集检查过宽）→ F-10 修复，22:10 起 resume_eval_v1.sh 续跑第 3–5 步
- 2026-12-12 23:48 seed1 ALLDONE；Δ −69.8 pp [−75.5, −60.2]，冻结裁定 INCONCLUSIVE；Q1 PENDING_SEED2 → 2026-12-13 23:22 启动 seed 2；RESULT 草稿
- 2026-12-14 14:12 seed2 ALLDONE → STOP-mechanism 确认；Δ −68.7 [−74.5, −58.8]；RESULT 更新
- 2026-12-15 F-14 事后诊断 d01–d03：外扩来自拷贝并集；多数投票 acc2 0.622，仍 −19.0 pp vs maxB12
- 2026-12-15 F-15：F-14 不交 P2-A；建公开审阅仓库（去 M1 系列与 P2-E 数字）
