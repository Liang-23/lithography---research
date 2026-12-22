---
schema_version: "1.0"
id: EXP-0006-RUN-LOG
type: experiment-run-log
title: "EXP-0006 追加式运行日志（METHOD-0003，DATA-0001 MetalSet）"
lifecycle_status: active
authority_class: working
authority_scope: append-only-run-history
created_by: ai
content_origin: ai-assisted
creation_authorization: "PKT-0051-EXP0006-FREEZE-PLAN"
created_at: 2026-12-21
updated_at: 2026-12-22
owner: project-lead
review_status: unreviewed
reviewed_by: null
approved_by: project-lead
approval_ref: "Project lead explicit chat approval on 2026-12-21 authorizing EXP-0006 Plan freeze (stage1 + stage2), DATA-0001 pilot reuse, and Colab L4 execution"
core_alignment: pass
experiment_id: EXP-0006
experiment_state: completed
run_ids: [RUN-EXP-0006-001, RUN-EXP-0006-002, RUN-EXP-0006-003, RUN-EXP-0006-004, RUN-EXP-0006-005, RUN-EXP-0006-006, RUN-EXP-0006-007, RUN-EXP-0006-008, RUN-EXP-0006-009, RUN-EXP-0006-010, RUN-EXP-0006-011, RUN-EXP-0006-012, RUN-EXP-0006-013, RUN-EXP-0006-014, RUN-EXP-0006-015, RUN-EXP-0006-016, RUN-EXP-0006-020, RUN-EXP-0006-021, RUN-EXP-0006-022, RUN-EXP-0006-023, RUN-EXP-0006-024, RUN-EXP-0006-025, RUN-EXP-0006-026, RUN-EXP-0006-027, RUN-EXP-0006-028, RUN-EXP-0006-029, RUN-EXP-0006-030, RUN-EXP-0006-031]
source_ids: []
data_ids: [DATA-0001]
evidence_ids: [EV-0007]
physics_constraint_ids: []
pc_ids: []
hypothesis_ids: []
method_ids: [METHOD-0003]
experiment_ids: [EXP-0006]
decision_ids: []
supersedes: null
superseded_by: null
exclude_from_synthesis: false
---

# EXP-0006 运行日志

本日志只追加（append-only）。2026-12-21 初始化时尚未执行任何正式运行，无运行记录或结果。项目负责人的批准涵盖计划冻结、pilot 复用及 Colab L4 执行范围。每次正式执行前仍须核验独立授权与干净提交。

## 冻结基线（2026-12-21）

`06_Experiments/EXP-0006/Plan.md` 的 LF SHA-256 为 `66bae09fec69da334e3b807d04bfd63ebbfabf4a10fe30dfe6cc3995702871dd`。冻结分支为 `feat/exp0006-p0-sota-ablation`，授权范围为 `stage1`、`stage2`。首次正式执行后，按实际记录追加完整提交 SHA、授权文件摘要与 Colab 环境。

只读复用 `DATA-0001` 在 `06_Experiments/EXP-0004/manifests/` 下的 pilot 清单。`EV-0007` 仍为 `unverified`。YAML 与 CSV 按 UTF-8 LF 规范化，矩阵与 payload 分别使用调度器的矩阵摘要与 pilot 内容摘要。

| 冻结项 | SHA-256 |
|---|---|
| `configs/exp0006_track1_resist.yaml` | `d5e2ee882193242cb6826c40352f6f19969aef22e7eed9d6192160c481068986` |
| `configs/exp0006_track2_litho.yaml` | `0d5f7dd058e850c5d366b828238af82a0eb833958946b9c87734f663c25d5726` |
| `MATRIX_SHA256` | `2c946056f57bda5c673abe4e0a07b9b864d4fd21a0aef76f37b9b95108360321` |
| `PAYLOAD_SHA256` | `ef18dc21a54f17583ddfc6072fd5fabd3a15f27653719fc8aa1d4567ccf9110f` |
| `pilot_train.csv` | `bcb60efc17f38ebcbe7660d4b4281415387f62cdbdc4cec925de0cfdead04b76` |
| `pilot_val.csv` | `217944800f7313f53c0e2ca9ac196919242cc134cac0d5f1f5ab44db0d1b66cc` |
| `pilot_test.csv` | `c848820d585f5d08cede485945180e82dc0a2d696f1df4c087ebaaf92ba8fc02` |

## 追加规则

每次运行按 RUN-ID 追加实际命令、代码版本、生效配置、环境、数据版本、UTC 起止时间、状态、偏离、失败及工件路径与 SHA-256。失败或停止的记录须保留，获批重试须关联原 ID 与事故摘要。更正时在末尾注明原运行、字段、旧值、新值、依据、日期和更正者，不覆盖原记录。

## 已披露偏差与执行事故记录（2026-12-22 回填）

本次按 `PKT-0057-EXP0006-FINAL-AUDIT-BACK` 追加。下列事故经过、负责人授权和归档位置依据任务单披露。提交范围经 Git 历史核对，正式运行的事件、配置和文件摘要由本次只读导出复算。事故目录、审批 JSON 原件及 Colab 控制台输出未随包导出，不能独立证明其内容或归档完整性。原批准引用仅适用于冻结和执行。

1. **Gate 0 导入阻断。** 提交 `9b103732bf12f2b04f6a62bb0f3d362dac29a66e` 在 Colab Python 3.13 下被第三方 `dist-packages/tests` 遮蔽。`602efefb58047a65b6a0df70f3066cc47e09cfcd` 补入 `tests/__init__.py`、`PYTHONPATH` 和导入来源检查。此处未产生正式评估。
2. **首轮 001 评估中断。** 在 `602efefb58047a65b6a0df70f3066cc47e09cfcd` 上，`RUN-EXP-0006-001` 已完成 $50$ 轮训练，`evaluate` 的 shuffle 复核因 CUDA 两种归约相差 $44\,\mathrm{ULP}$ 误报。按披露，原目录完整移至 `MyDrive/litho_exp0006/outputs_incident_602efef_20261221`，零删除。`c9695426cb747987a38253f073220b220bf23dbe` 统一归约依据并约束 CUDA 审计推理。正式包在新输出根从 001 重新开始，事故不计作另一条成功记录。此处沿用了 001，区别于 [Plan](Plan.md) §6 自 032 起的重试编号规则。包内 `retry_of` 全为 `null`，应保留此偏差并由负责人复核另行授权及事故现场。
3. **预算停派与方案 A。** `c9695426cb747987a38253f073220b220bf23dbe` 上 001–007 完成，事件累计 $8608.152655\,\mathrm{s}$，约 $20.50\,\mathrm{min}$ 每组。原上限 $2.5\,\mathrm{h}=9000\,\mathrm{s}$ 仅余 $391.847345\,\mathrm{s}$，不足再派一组，调度器停止。按任务单，项目负责人批准方案 A，`575f892afa3201d98983e66ab458e196405c4d76` 支持外部预算修正，将 Stage 1 与 Stage 2 上限分别从 $9000\,\mathrm{s}$、$18000\,\mathrm{s}$ 调至 $18000\,\mathrm{s}$、$36000\,\mathrm{s}$。`prior_budget_runs` 按下表 001–007 的 `artifact_sha256` 锁定原件复用，计入已用预算。`colab_env_meta_amendment.json` 单独绑定旧环境与提交。两版差异仅涉及 `src/fd_gnn/exp0006.py` 的预算、授权与重放逻辑及运行器测试，未改科学模型、训练或评估实现，也未重写计划。

## 环境、授权与调度

正式输出根为 `MyDrive/litho_exp0006/outputs/`。回填依据为负责人指定的只读导出 `C:\Users\uaena\.gemini\antigravity\brain\07708168-93f6-4d40-87d4-3d14fc362cdf\scratch\exp0006_final_audit\outputs`。下文三位后缀代表 `RUN-EXP-0006-` 后的编号。已完成 $28$ 组、$1400$ 轮，含物理门槛排除的 024。第三名未满足晋级条件，017–019 空置。裁决和诊断见 [Result](Result.md)。

| 项目 | 正式执行记录 |
|---|---|
| 设备与系统 | Google Colab Pro，NVIDIA L4，$23659151360$ 字节（$22.0343\,\mathrm{GiB}$），`Linux-6.6.159+-x86_64-with-glibc2.39` |
| 运行库 | Python 3.13.18，PyTorch `2.14.1+cu130`，CUDA 13.0，cuDNN `92400`，NumPy 2.4.6 |
| 精度 | 训练 AMP 开启，验证选择与评估前向 FP32，统计 FP64。两项 TF32、`benchmark`、`deterministic`、`cudnn_deterministic` 在环境快照均为 `false`，不能由此推断训练逐位确定 |
| 代码与数据 | 两次环境均 `git_dirty=false`。`EXP-0004` 生产、`EXP-0006` 复用同一 `DATA-0001` pilot。`area` 缩放至 $128\times128$，灰度除以 $255$，无随机平移。train、val、test 分别含 $1000$、$200$、$200$ 个独立家族 |
| 训练 | `exp0004-v2`，每组 $50$ 轮，batch $8$，AdamW、余弦调度，初始学习率 $10^{-3}$，权重衰减 $10^{-4}$，裁剪 $1$，MSE，SSIM 权重 $0$，无早停，worker 数 $0$，训练与验证缓存合计 $150\,\mathrm{MiB}$，评估缓存 $25\,\mathrm{MiB}$ |
| `source_sha256` | `9206360d75e29e2ee0278e745a26949e9681e38f1fc1343a0f22d0fea9327306` |
| `dependencies_sha256` | `9ac4e8f4c1102e9055b83e80e8decd23cba2a6d2cb4ed891a4137bdc74b2729d` |
| `preprocessing_sha256` | `a6dccabd56e1f98f9b3d2ad200098ab4d6ffa6843825b66a27952510e41f2b7e` |

| 代号 | 适用范围 | Git SHA | `--authorization-sha256`（来自事件） |
|---|---|---|---|
| A | 001–007 | `c9695426cb747987a38253f073220b220bf23dbe` | `fda61a38c03e8a699765893932bdea2b174088b28fc2c8ae26922344e0b0f3fe` |
| B | 008–016、020–031 | `575f892afa3201d98983e66ab458e196405c4d76` | `eafe6a8661e776980dcaec6a12d5942a2c4811feefccc3a3488c410dfcd96c99` |

下表的 A、B 指环境批次，B 执行获批的方案 A。按 `notebooks/exp0006_colab_runner.ipynb` 的 `schedule` 和 `events.jsonl` 还原命令。每条命令依次拼接 `python -B -m fd_gnn.exp0006`、阶段参数、`--authorization /content/exp0006_authorization.json --authorization-sha256`、对应整串摘要和下列公共尾参。事件首项为 `/content/litho_exp0006_repo/src/fd_gnn/exp0006.py`。命令仅供追溯。

`--data-root /content/litho_exp0006_data/MetalSet --manifest-dir /content/litho_exp0006_repo/06_Experiments/EXP-0004/manifests --output-dir /content/drive/MyDrive/litho_exp0006/outputs`

| 阶段参数 | 批次与证据 |
|---|---|
| `stage1` | A 与 B，分组事件包含训练和 val |
| `select` | B，Notebook 顺序及选择文件，无单独命令事件 |
| `stage2 --phase train` | B，全部 $18$ 组 `running` 与 `trained` 事件 |
| `stage2 --phase freeze` | B，Notebook 顺序及冻结文件，无单独命令事件 |
| `stage2 --phase test` | B，全部 $18$ 组 `completed` 事件 |
| `summarize` | B，Notebook 顺序及汇总文件，无单独命令事件 |

## 时间与工件汇总

下表均为 UTC，日期为 2026 年。时长合计采用 `events.jsonl` 的 `seconds`，包含调度中的核验、缓存与落盘，区别于训练和评估报告内单独计时的 `total_wall_sec`。`running`、`trained`、`completed` 来自事件。评估起点由 `completed.utc` 减评估事件耗时反推。选择、冻结、汇总无内嵌 UTC，取导出保留的文件修改时间（秒精度）作为写出时间代理，未用本机解包创建时间。相邻时间差含停顿与复核，不能代作命令耗时。

| 环节 | 起点 UTC | 终点或写出 UTC | 事件累计 |
|---|---|---|---:|
| Stage 1 旧批次，001–007 | 12-21 14:50:02.833916 | 12-21 17:15:20.786887 | $8608.152655\,\mathrm{s}$ |
| Stage 1 续跑，008–010 | 12-22 01:42:00.647411 | 12-22 02:46:43.027935 | $3842.879099\,\mathrm{s}$ |
| Stage 1 小计 | 12-21 14:50:02.833916 | 12-22 02:46:43.027935 | 训练 $10914.265259\,\mathrm{s}$，验证 $1536.766495\,\mathrm{s}$，合计 $12451.031754\,\mathrm{s}$ |
| 选择 | 未记录 | 12-22 02:54:34 | 未单列 |
| Stage 2 训练 | 12-22 04:30:04.422899 | 12-22 07:58:04.874444 | $12480.003657\,\mathrm{s}$ |
| 全矩阵冻结 | 未记录 | 12-22 08:08:21 | 未单列 |
| Stage 2 测试 | 12-22 08:13:15.479491（推算） | 12-22 08:51:47.574878 | $1998.522289\,\mathrm{s}$ |
| Stage 2 小计 | 12-22 04:30:04.422899 | 12-22 08:51:47.574878 | $14478.525946\,\mathrm{s}$ |
| 汇总 | 未记录 | 12-22 09:04:13 | 未单列 |

两阶段累计 $26929.557701\,\mathrm{s}$，均在修正预算内。末次训练先于冻结写出约 $616.13\,\mathrm{s}$，首次测试起点晚约 $294.48\,\mathrm{s}$。全部 $18$ 个训练清单均与冻结逐项一致。`Runner.check_freeze` 在测试前检查冻结，`events.jsonl` 未记录独立的测试开始事件。

| 输出根文件 | UTC 或内容 | 文件字节 SHA-256 |
|---|---|---|
| `colab_env_meta.json` | 12-21 14:50:02.685014 | `0da575076a645482298bdddb7b03469db4e45d8cf110be9d9528bba20a061756` |
| `colab_env_meta_amendment.json` | 12-22 01:38:40.643837 | `9d1cd7073718766aaacdb0fc775e46531b35e52188153599bd4135180881454e` |
| `stage1_selection.json` | 001、005 晋级 | `c6f08dd019fcd9b67f395bc075792ad610af83db30cf7fd0c657d7b50fc7e51b` |
| `stage1_selection.sha256` | JSON 字符串，值等于上行文件摘要 | `ca2220c3d790d9c431d74ba88aed45628a7404a72e93f4f27693f04c0e62a177` |
| `stage2_training_freeze.json` | $18$ 个 `training_manifest.json` 的字节摘要 | `673af90af7a30d6c2e1fed03524789ee6bc27d7717eff8132ae5a7c4c8655e5a` |
| `exp0006_summary.json` | `primary_passed` 为 `null` | `18adce969442c8920389cb30329f97590b07fe513a32b02c910e72fda8477cea` |

`exp0006.digest` 使用排序、紧凑 JSON。对应 `selection_sha256` 为 `f5600fbdba8f4f52901a9b8d468c24164bdbbe29df950a1e4a6a9da1bc1f8962`，`freeze_sha256` 为 `fb8004dfae7daae05f58bebbfabd277de224c24e0d67310cfc567b903c4a45f8`。两者的序列化格式与表中的文件字节摘要不同。

## 逐组事件与配置

各目录均依次记录 `running`、`trained`、`completed`。`case.json` 保存 spec、完整生效配置和来源。目标、模型、头及开关按 [Plan](Plan.md) §2 的同名 variant 与晋级槽位解析。011–013 沿用 001 的结构，014–016 沿用 005 的结构，含种子 $42$ 在内全部从头训练。配置摘要由冻结 YAML 和调度器逐组重建。

### Stage 1 · val

001–007 为 2026-12-21，008–010 为 2026-12-22，均为 UTC。

| RUN 后缀 | 批次 | variant | seed | 训练起点 | 训练终点 | 训练秒数 | 评估起点（推算） | 评估终点 | 评估秒数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `001` | A | `s1_r1_007_ref` | $42$ | 14:50:02.833916 | 15:08:47.719809 | $1124.871051$ | 15:08:49.761820 | 15:11:24.210296 | $154.448476$ |
| `002` | A | `s1_r2_007_const_g0` | $42$ | 15:11:40.073025 | 15:29:21.952524 | $1061.874859$ | 15:29:24.002905 | 15:32:07.427424 | $163.424519$ |
| `003` | A | `s1_r3_readout_film_only` | $42$ | 15:32:23.512243 | 15:49:59.866748 | $1056.349949$ | 15:50:02.027703 | 15:52:24.212959 | $142.185256$ |
| `004` | A | `s1_r4_graph_film_only` | $42$ | 15:52:39.935216 | 16:10:15.217790 | $1055.278041$ | 16:10:17.280415 | 16:12:45.253213 | $147.972798$ |
| `005` | A | `s1_r5_pixel_rmsnorm` | $42$ | 16:13:01.085328 | 16:31:04.501760 | $1083.410714$ | 16:31:06.560234 | 16:33:36.178947 | $149.618713$ |
| `006` | A | `s1_r6_no_norm` | $42$ | 16:33:52.100859 | 16:51:26.401588 | $1054.295128$ | 16:51:28.465225 | 16:53:55.624620 | $147.159395$ |
| `007` | A | `s1_d1_003_diag` | $42$ | 16:54:11.408973 | 17:12:47.647837 | $1116.234264$ | 17:12:49.757394 | 17:15:20.786887 | $151.029493$ |
| `008` | B | `s1_d2_003_bounded_film` | $42$ | 01:42:00.647411 | 02:01:45.571891 | $1184.919574$ | 02:01:47.661124 | 02:04:24.512771 | $156.851647$ |
| `009` | B | `s1_s1_hex_closure` | $42$ | 02:04:41.555987 | 02:22:49.887922 | $1088.327304$ | 02:22:51.897083 | 02:25:27.248720 | $155.351637$ |
| `010` | B | `s1_s2_smooth_gauge_transport` | $42$ | 02:25:43.558243 | 02:43:52.267238 | $1088.704375$ | 02:43:54.303373 | 02:46:43.027935 | $168.724562$ |

### Stage 2 · test

均为 2026-12-22 UTC。024 完成评估，因 `ShiftErr/PhaseErr` 排除，种子及原值保留。

| RUN 后缀 | 批次 | variant | seed | 训练起点 | 训练终点 | 训练秒数 | 评估起点（推算） | 评估终点 | 评估秒数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `011` | B | `s2_r_primary` | $42$ | 04:30:04.422899 | 04:49:17.857815 | $1153.428805$ | 08:13:15.479491 | 08:16:10.500450 | $175.020959$ |
| `012` | B | `s2_r_primary` | $123$ | 04:49:17.877283 | 05:08:01.194468 | $1123.312662$ | 08:16:28.800673 | 08:19:08.748067 | $159.947394$ |
| `013` | B | `s2_r_primary` | $456$ | 05:08:01.216872 | 05:26:39.587737 | $1118.365851$ | 08:19:27.146316 | 08:22:06.926381 | $159.780065$ |
| `014` | B | `s2_r_second` | $42$ | 05:26:39.606472 | 05:45:08.684208 | $1109.073177$ | 08:22:25.259903 | 08:25:00.258118 | $154.998215$ |
| `015` | B | `s2_r_second` | $123$ | 05:45:08.701741 | 06:03:37.637114 | $1108.931035$ | 08:25:18.792530 | 08:27:55.995629 | $157.203099$ |
| `016` | B | `s2_r_second` | $456$ | 06:03:37.669031 | 06:22:06.526119 | $1108.852330$ | 08:28:14.558963 | 08:30:51.470126 | $156.911163$ |
| `020` | B | `s2_r_direct_cnn` | $42$ | 06:22:06.547695 | 06:27:55.973884 | $349.420921$ | 08:31:09.939131 | 08:32:14.774124 | $64.834993$ |
| `021` | B | `s2_r_direct_cnn` | $123$ | 06:27:55.994747 | 06:33:47.541066 | $351.541349$ | 08:32:33.279054 | 08:33:37.666455 | $64.387401$ |
| `022` | B | `s2_r_direct_cnn` | $456$ | 06:33:47.562994 | 06:39:35.400393 | $347.832098$ | 08:33:55.882457 | 08:35:00.439132 | $64.556675$ |
| `023` | B | `s2_r_b0` | $42$ | 06:39:35.419275 | 06:44:38.725264 | $303.300956$ | 08:35:18.837598 | 08:36:28.816184 | $69.978586$ |
| `024` | B | `s2_r_b0` | $123$ | 06:44:38.743115 | 06:49:45.625092 | $306.877654$ | 08:36:47.164804 | 08:37:57.470887 | $70.306083$ |
| `025` | B | `s2_r_b0` | $456$ | 06:49:45.643170 | 06:54:50.615076 | $304.967555$ | 08:38:15.863286 | 08:39:25.346468 | $69.483182$ |
| `026` | B | `s2_l_001` | $42$ | 06:54:50.636410 | 07:11:36.260398 | $1005.619091$ | 08:39:43.736351 | 08:42:06.997200 | $143.260849$ |
| `027` | B | `s2_l_001` | $123$ | 07:11:36.279320 | 07:28:30.970609 | $1014.686766$ | 08:42:25.578216 | 08:44:48.742560 | $143.164344$ |
| `028` | B | `s2_l_001` | $456$ | 07:28:30.989588 | 07:45:21.120215 | $1010.125803$ | 08:45:07.239698 | 08:47:30.510983 | $143.271285$ |
| `029` | B | `s2_l_b0` | $42$ | 07:45:21.138910 | 07:49:36.630926 | $255.487351$ | 08:47:49.048421 | 08:48:56.113030 | $67.064609$ |
| `030` | B | `s2_l_b0` | $123$ | 07:49:36.666536 | 07:53:51.445835 | $254.774561$ | 08:49:14.667490 | 08:50:21.962449 | $67.294959$ |
| `031` | B | `s2_l_b0` | $456$ | 07:53:51.464418 | 07:58:04.874444 | $253.405693$ | 08:50:40.516450 | 08:51:47.574878 | $67.058428$ |

### 训练冻结与有效配置

每个 `trained.training_sha256` 绑定下表的训练清单。目录中 `training_artifacts.json` 绑定训练身份、最佳及末轮权重、训练报告和逐轮证据。`checkpoint_events.jsonl` 与 `case.json` 亦由训练清单覆盖，007、008 另含 `stability_telemetry.jsonl`。

| RUN 后缀 | `effective_config_sha256` | `training_manifest.json` 字节 SHA-256 |
| --- | --- | --- |
| `001` | `1d48c529bac430ce808bb1f2096df4334c96874564001d54dba9a3f748723f4e` | `14781af270511d3902f94737228019b6f6d9fc64a8de044a8f7833360c9cb80c` |
| `002` | `0d2df2c0e4573dfbde002fed0b7ead98b257be1b9ac1a3cd2c5341a2ddfb0ee4` | `b1517307f05b02913bb1ac6755dce6892c10064a449ea5c74646d0dd300dcad6` |
| `003` | `1f2ff7db4cd3b3cfc77ebbdeded2a6a7d802f9009725bb77c118696357ebac4b` | `3c209f3689b33b9518ab3e15efd77ec0f3d7e17e4360a26917acf3b309c147fb` |
| `004` | `83ef06bd7b8a19dc9c05a58630979e99ba7f739a748cc9f97cee988eac0a4545` | `b23a0795000a37bb8930e067fd2e0f80164505041f92c73818890d892e7fda04` |
| `005` | `2519ceb4b45001bc945d0b12cd021eb3783842d161149a3fa4e4cb27257dcb4d` | `7078200f0cc5fa89cdb5a7645f7b5caa40bd3f358f9010219c625649f266636c` |
| `006` | `9dd71098c8662c16b7c2562887dbf5ca23fe6e76103dfbb1e69b93f73b42d155` | `da6f32a7997d3e9a1fbbf5bc2e79db5b1190331c2a31adeb78235de32ada9cf8` |
| `007` | `37355d8e5671cc54b3f67c8bc85e5eeca86d871aaa1fdd801119d69266e4b362` | `3101a365da3ceb203e44bd7f4e4f072aad2b87398b1a0aa395f4b6dec5f7cee0` |
| `008` | `a6c4b49c6ffd65b28263afd655cdbe4b90361db0998b14ccff09a78fac191403` | `2798525c8b93b69f6a5ee6470d8255a5cf9b87074c32c7b71bc96fbea022bad3` |
| `009` | `08700e9d6e63fd170c65b17fa8d71e2cccb777a618b6647dfdffeb41b912a953` | `f03690baedaad157d9d78ebdeefff717ed4c887796fe92135a8b973fc17690e2` |
| `010` | `c063a17f206593995b1419192a9348e4ef2355a08d04deb0123d60aa9256e17c` | `ca1e6ebdbc9c839214243c6bd1e62d375b36ea2e56f5b5f5932923be9db09b14` |
| `011` | `1d48c529bac430ce808bb1f2096df4334c96874564001d54dba9a3f748723f4e` | `96a94bea9841a2534e700785913a1e46cc93ea4bbe51f621a3237d80cfdacd8d` |
| `012` | `bb99a81c71063c523fe1ce8544952ac640326e2bd4e2c3fd557adc84dbc3c403` | `2e89553230baa534bd1cee294e5b29e277799b73fd8372860d9920362706286b` |
| `013` | `570bcae5a3e2a27c8e743a9a03ca7c6918b5ecfc33cbd494bccd6cd5ab5833ab` | `33b3f67e46023e709083c585f5193eefc4d39cdbb9f632bbbe81f6f694534aa2` |
| `014` | `2519ceb4b45001bc945d0b12cd021eb3783842d161149a3fa4e4cb27257dcb4d` | `7f08db50651e4b09ac6a7be56a5c0b2271c46f7c06ec574f3a11bef7c6be4ae7` |
| `015` | `ec8f791ba4852d7ae2edce239a149668ebadd4a6b682c1f7a60009551ef802df` | `e91174750c85f1ad820c1a1bfa9e76131d6c67279f7a0d7df2efd14b5d07b3f5` |
| `016` | `18b0783ecb8833b002f8a35376611d2e72b58047618b93f8c84ae1a6f13c40e8` | `da378abc9e3889c7c4149da67a5bf2cd210ecfe6dc2c1282044ca32ce6f6d695` |
| `020` | `ad6b5312132007282edd25867e49005440c6bd2b70b05dcfc36739d8d936d88d` | `c2ca936e58775d0bdac40523c2964ce38bb4e404adc9699240b00180317d32bc` |
| `021` | `bb7ff03c1cb9a62604a67a8dcd9876ac670fb41a59d19477c5080213412b6ec0` | `ea566449d92da47ef376cde6d76f628222b2ba87332f13b87e72597dff357160` |
| `022` | `ac2a2bee7069d167a74c29162f0f837dd810ae8360a5dea7b2766de3e1f53201` | `20abf21c9c9541ed59579b1245688c2b49505eb657a92d1c5a30bb378a5b07b6` |
| `023` | `2f587fea15240e8e26e2ade56769b412cea2bb64b640dcadf742a93fd78c0251` | `c2cfc1efc1ca474894d9e1577c8f70918c26860e7925f88f55aa7839c1b05353` |
| `024` | `9fddbfd827d4d38429664ce571bf93fc99909473f1b6c4b2eb0df389d7fd1a27` | `c6c1c0eac0d8d2db9eed971435294ab575295df8e93a26a9551b724ef78937c2` |
| `025` | `db678a960b0261a5364fb78f4308ce6b9dfdaf522bff8810dbac0e904ae9b222` | `c3cc159f96328f81155792853883a03a6d872c4e71077c21954574c42b340ebd` |
| `026` | `f1e22e69f42661aea0a8fd39536ddddb4e53a8e245383c366ed4af75ccedf2cf` | `ea2765e531f2bd7017ebbe893fd1247aa31b62ff138ef5f292e81334f8c65c69` |
| `027` | `f4e5acdf8f728638f0b1ac448c761a92f05b14ddde945ddd81625c5f2c0a43de` | `fb6fa6f6213b9cfb756d059f6aa1f09a262590ed28539a93844595bae2085c32` |
| `028` | `0c3eeac9be2dc1bdf3057a40403e3ba3f36e8e78d90cbf4c309a9f2f0b838101` | `4663ee547c5ee7fbd60bd2619e2744f5023e2ee1c3dc474f676da2fd01216803` |
| `029` | `aa163bf2bda89a157abc6f3d4900b616123e999cd506ec8d1b60e0f6660f34df` | `642760d51287cbbad6cdc943808dd341fb2d390a151ac904fe5dabd4541cf006` |
| `030` | `67385d3e62b625322f00f2552e4379f644ab5988002722aea735d928c52a1d59` | `5d721500fa210fc66e4e962ad3baebe4df474eddff55eae2f77a1e5430185cc1` |
| `031` | `548516f7a6d87abfd32f781f120a1ccf8cea4dc25e598c44e49fa612910a17ad` | `21d30528beee2dc7567a90191c31cc19b4152e53bad205a932b0df3cffbaf214` |

### 完成清单与事件链

第一列相对于正式输出根。`completed.artifact_sha256` 为第二列，含评估、`diagnostics.json`、`artifact_index.json` 和训练证据链。`events.jsonl` 独立于完成清单，按逐行前缀哈希检查 `previous`。下列 001–007 的文件摘要即复用时须固定的七个值。

| 运行目录 | `artifact_manifest.json` 字节 SHA-256 | `events.jsonl` 字节 SHA-256 |
| --- | --- | --- |
| `RUN-EXP-0006-001` | `c1d4a56db4ce330c72505c82d2ff433a7533314935462cd7b66ede88e203454f` | `c3beafd1b4af9d4b44242a925b5cee6344c186c583b5224b6f3777fb358a6169` |
| `RUN-EXP-0006-002` | `c350c9d54791087b469574932118ec99392ed9a697c1d0ff653e7b837d880c72` | `0245eff6541bbffdc813fdb1bd1f322ef0dfed7767deee48e22736d2b7fe6121` |
| `RUN-EXP-0006-003` | `5ea97202f0dc91fb8936a89b6da51f3f2ae307dff133337f90199c7c8ea75665` | `bcbcd3d1b1d60f7d40d2f0b31c01735ddf3c92836363dfe01238dbc4df502961` |
| `RUN-EXP-0006-004` | `bd2147bfd80410acf9c4c682008acf91b44e0a4d994a0ebf3d14f5227485b6e5` | `39a57bc7e1227f469c171a3420e513c6dbf7259062f2c25793ad7c7cab5bf465` |
| `RUN-EXP-0006-005` | `08781f19e83a1afb6a042a11c993f90e31f1961e7378d75fbf4ebd0822bbd987` | `8341d89b558b19ebeea3d94f2fbd03bd4f60484109efc099d309173326a91e59` |
| `RUN-EXP-0006-006` | `f586654135d469a48372be972f2ba2580949b9ca95460328f0d4cf303647abe6` | `29dfda3d8a464fa89878fdf5fc5bf3f1687d417a84e93658184388eba4d3d34b` |
| `RUN-EXP-0006-007` | `9aed1ad4ae8900ce9f5225cfb1208bb4020816e8da86b024b768bad329482dc9` | `f1b1b77c2b5853fa615e5231da2909d73ceba0ab2a338e06ca546c8a5f40b197` |
| `RUN-EXP-0006-008` | `fac8580c3098541b4688dbe890cbea0ee4ab3ac0414bfca630f55c69e042dcf0` | `5edeb0605522c67aee00e1e6779a315ba770097415119cc4f786a26c2d9e0bab` |
| `RUN-EXP-0006-009` | `de40c613a0a8fbcbf106ebb90bc8dc641672ead5c9aa222d3b5b9573273c39c0` | `59fb1390d69008da1ed90b0db8f3d0eae9f6c367f3095cef6267e57ceb752e96` |
| `RUN-EXP-0006-010` | `46d5416ded1bdbd97be595000b27c30d00fd2cf3115cac9da82740acb5cf7ad8` | `2ef9eb8453258b7a0c729d79292dab714ad0345c4312833bd6a61948291d3ab3` |
| `RUN-EXP-0006-011` | `72a8c364fa7acf615bf1f7f56d3d1f63ee6ea1b845684455349218fad0b282bc` | `c08b6c1bd4a5bec109e3f90d994aa30e12909adee0f1050bae3365522c88830c` |
| `RUN-EXP-0006-012` | `e7bd4664b22d3c25d5f072c2c8be1e189a2239fd19cc3ce4530d44f040eeb0ad` | `458c1f9b65d8f29cb132031a11d8b46a89f7adddb463de70a4aaf5624b093c42` |
| `RUN-EXP-0006-013` | `c996159bc562975ece4e84320557b2ac4cdb3fb491307f28ae4599a1da8d20fd` | `c4ab36ab0e16cd49721f9294d1e647aec4b1f72ed3c0d42e263bb5a6d2174ea4` |
| `RUN-EXP-0006-014` | `eaa90671aa33839db572014e5f30120e16d885b5e1a387560cfe0654d6cb5b9b` | `ff7989c462aff03f3c76e53b3ab8248d33b412c3bf91f07543eb96735aeec9ec` |
| `RUN-EXP-0006-015` | `9bf05ae50569c84477a5aa757d6dd22071c15e6a1ccaa69d0e316108a6b2e5cf` | `96c4989ff6c1a1db9fd67ecb3bd7bc0b5c59326d913bcd2f359915bbb16e86f5` |
| `RUN-EXP-0006-016` | `99f9cd152c12c704fd129a0d7f3c856ec96a86c5fbad7438ec4ef99d9a4f4f0a` | `bea5bbef9caa06696667c77ccd150e42d18954148aa6672d6183b1d456931dee` |
| `RUN-EXP-0006-020` | `c7410b2886c4193501101a97cf1c334223ae27bae514ca36b548132a746f7041` | `b3fcc78718619dde72403ce9c2bfe4a148d383f8eadf7214878e2dacd9af207c` |
| `RUN-EXP-0006-021` | `0c9f6eb1d4cffee791e330d57e6aad601db6797c223f17338eecb2de3cece62e` | `0905903447dac622e6b3a9ee6f5ddf2b0d68444274340c10846d4445391aae7a` |
| `RUN-EXP-0006-022` | `d76723fc788d6ecef1ca5593e4a85948885f35d895eb91cb5dd425cbd3613653` | `7c934697ec925c7926dbb68400312d2ef9e219100bf89fe793a6d1b3ddf6bc95` |
| `RUN-EXP-0006-023` | `508d698a4aa981974ce7ea6a4a79ec595f1c697236110f7f31f36339a27a6bd6` | `fae6e26062b81bebba9a90e699bad7e675c6086ecb94dce5c4d189d76c00b51d` |
| `RUN-EXP-0006-024` | `f26343fc1d583ffddbba35d44729f24f86a20f9dd53b3bacb71cec770608205b` | `c98c11ecb73c0531584bc9e01c08782e3f7e64a777c576f3b4ce87e27dbec305` |
| `RUN-EXP-0006-025` | `55a095d9d33e07583bcb9a1b62378bb1649d8c1c2ced62c1f67df03ca78ff561` | `2e36c29e73438b6885ad9acced3ce3715d94d8470af7c1b0d4720d2325d1c534` |
| `RUN-EXP-0006-026` | `4cef5fa691f98c29e8addca28cd09adfdcaa5c22175c07b96105e967e9c97ab3` | `b11a223d8845b71d64687f5742cdecaeda0561d63f64a82c3fdb8a7ef0fa4ab6` |
| `RUN-EXP-0006-027` | `bc9e509afb4f474ba07dcf8e4667043962cb99ddc1add4bb627c3f193a487121` | `f169cc18ab96b42744a5843ef4f0fc124570f7e63f4d4df803419dbafef6477a` |
| `RUN-EXP-0006-028` | `1961b11fbeffcd08c700e8ce098b1b9910c2864140c8ca3992f987f0fbfe2f22` | `f7d5787e48f12c3135f0fd3fd63394e2012546fd7510d1f9a451ae911e071b4a` |
| `RUN-EXP-0006-029` | `608c2104633289e666cb752373a033273fd0f8dbbd829ebf648f0c497db89b2a` | `f549557487110925b88a402179fa7d71f53663878c66fe5540b93108847c6735` |
| `RUN-EXP-0006-030` | `0b006698d1d28c319575e6eee0e2377a81e3cef2c7be5d6fa2e77e5022ae6212` | `c26903d8a83d3c90045ad57e2a733a60c5ad2e11029b1a42b454599c1227524f` |
| `RUN-EXP-0006-031` | `67f180c0781f250f01a9da11b96a9494429f01f5dd2310be24956fe5dcd1b5ca` | `5819606f62fcf6642c196e5cf2329f44ca66154d35ae03859c1494552cff011e` |

## 核验边界

- 导出共 $288$ 个文件、$246584006$ 字节。$28$ 个目录中的 $226$ 个实到清单条目，逐一重算 SHA-256 与 `artifact_manifest.json` 相符。另核 $28$ 份完成清单、$28$ 份事件链和上列根文件 $6$ 份。按相对路径（正斜杠）升序，每行依次写小写字节摘要、两个空格、相对路径和 LF，拼接为 UTF-8 后的整体 SHA-256 为 `14920791d0b7e365b4e1bc18af81b66539e434ca0f58fdd3952ebf2058c2d4c6`。此值为本次回填的快照指纹。
- 每组 `*_best.pt`、`*_last.pt` 与 `epoch_evidence.jsonl` 未下载，合计 $56$ 份权重和 $28$ 份逐轮证据。仅核对清单和训练日志所记摘要及最佳权重更新链。未读取权重张量、逐轮逐图记录、PNG 原件或外部授权原件。不得把本次核对替代完整工件复审。
- 复算范围、跨环境数值差异与正式判定见 [Result](Result.md) §1、§3、§5。状态为 `completed`，尚未 `verified`。
