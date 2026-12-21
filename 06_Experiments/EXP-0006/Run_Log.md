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
updated_at: 2026-12-21
owner: project-lead
review_status: unreviewed
reviewed_by: null
approved_by: project-lead
approval_ref: "Project lead explicit chat approval on 2026-12-21 authorizing EXP-0006 Plan freeze (stage1 + stage2), DATA-0001 pilot reuse, and Colab L4 execution"
core_alignment: pass
experiment_id: EXP-0006
experiment_state: preregistered
run_ids: []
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
