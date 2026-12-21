---
schema_version: "1.0"
id: EXP-0006
type: experiment-plan
title: METHOD-0003 两阶段显影读出与全局调制消融
lifecycle_status: active
authority_class: working
authority_scope: EXP-0006-only
created_by: ai
content_origin: ai-assisted
created_at: 2026-12-21
updated_at: 2026-12-21
owner: project-lead
review_status: approved
reviewed_by: project-lead
approval_status: approved
approved_by: project-lead
approval_ref: "Project lead explicit chat approval on 2026-12-21 authorizing EXP-0006 Plan freeze (stage1 + stage2), DATA-0001 pilot reuse, and Colab L4 execution"
plan_frozen_at: 2026-12-21
run_scopes: [stage1, stage2]
experiment_state: preregistered
core_alignment: pass
source_ids: []
data_ids: [DATA-0001]
evidence_ids: [EV-0007]
hypothesis_ids: []
physics_constraint_ids: []
method_ids: [METHOD-0003]
experiment_ids: [EXP-0006]
decision_ids: []
supersedes: null
superseded_by: null
exclude_from_synthesis: false
---

# EXP-0006 — METHOD-0003 两阶段显影读出与全局调制消融

**项目负责人于 2026-12-21 批准冻结本计划为 `preregistered`，授权范围为 `stage1` 与 `stage2`。** 正式运行前仍须独立核验外部授权文件和干净工作树的提交 SHA。本文仅规定冻结协议，不记录运行结果。

## 1. 研究问题

在固定隐含光学条件下，动态全局描述符相对可学习常量能否改善显影预测？光学侧和显影侧 FiLM 各贡献多少？局部归一化能否减轻暗场梯度而保留弱信号？六阶闭合和规范传输的相位信息能否辨识？对历史配置 `003` 加入 LayerNorm 和有界缩放，能否抑制验证误差突升？最后分别与空间网络、静态光学基线比较两个目标的精度和代价。

对应 `Research_Requirement.md` 第 1–7 节的前向映射、表征、光刻一致性、物理知识融合、效率、有限数据与机制解释。`METHOD-0003` 是 tested 的 draft candidate，未被选定。本次批准限于方法局部消融，无直接适用的独立 HYP 或 PC，不调用新模拟器，不作输出投影或推理后处理。机制解释只在下述实验内成立。

## 2. 设计

独立抽样单位为 layout family。模型结构和调制为自变量，逐图误差、IoU、物理诊断、稳定性和代价为因变量。Stage 1 全部使用种子 $42$。G/M/R 依次为 graph、mode 与 readout FiLM，$1$ 表示开启。GN 表示 GroupNorm，$8$ 组、$24$ 通道、$\epsilon=10^{-5}$。除显式例外，闭合关闭、传输 `legacy`、描述符无归一化且 FiLM 无界。

| RUN 后缀 | variant | 目标 | 模型 | G/M/R | 显影头与变化 | 参数量 | 晋级池 |
|---|---|---|---|---|---|---:|---|
| 001 | `s1_r1_007_ref` | resist | `c2_g2_film` | $1/1/1$ | `circular_cnn_film` GN，动态多频带 | $444961$ | 是 |
| 002 | `s1_r2_007_const_g0` | resist | `c2_g0` | $1/1/1$ | `circular_cnn_film` GN，常量 | $371705$ | 是 |
| 003 | `s1_r3_readout_film_only` | resist | `c2_g0` | $0/0/1$ | `circular_cnn_film` GN | $303065$ | 是 |
| 004 | `s1_r4_graph_film_only` | resist | `c2_g0` | $1/1/0$ | `circular_cnn` GN | $362345$ | 是 |
| 005 | `s1_r5_pixel_rmsnorm` | resist | `c2_g0` | $1/1/1$ | `circular_cnn_film` PixelRMSNorm，$\epsilon=10^{-4}$ | $371705$ | 是 |
| 006 | `s1_r6_no_norm` | resist | `c2_g0` | $1/1/1$ | `circular_cnn_film` Identity | $371513$ | 是 |
| 007 | `s1_d1_003_diag` | litho | `c2_g2_film` | $1/1/0$ | `none`，无界 | $419616$ | 否 |
| 008 | `s1_d2_003_bounded_film` | litho | `c2_g2_film` | $1/1/0$ | `none`，无仿射 LayerNorm，缩放界 $0.5$ | $419616$ | 否 |
| 009 | `s1_s1_hex_closure` | resist | `c2_g0` | $1/1/1$ | `circular_cnn_film` GN，`triples_22` | $416761$ | 是 |
| 010 | `s1_s2_smooth_gauge_transport` | resist | `c2_g0` | $1/1/1$ | `circular_cnn_film` GN，`smooth_gauge` | $371705$ | 是 |

`reference_007_v1` 在每个种子从新生成的 `r1` 复制语义相同的参数，保留私有参数。先固定 `r2` 全部公共初值摘要，包括常量描述符。009 和 010 分别仅改变 `hex_closure_mode` 和 `complex_transport_mode`，不得导入已训练权重。`r1/r2` 比较同时改变编码器容量。`r2/r3` 联合关闭 graph 与 mode，`r2/r4` 分离显影调制。`r2/r5` 同时改变统计范围与公式，`r2/r6` 移除仿射参数。`d1/d2` 是组合干预。

Stage 2 依次以 $42,123,456$ 独立从头训练，包含重新训练的 $42$。编号前缀为 `RUN-EXP-0006-`。晋级者保留完整有效模型配置。缺少第三名时空置对应槽位。

| 槽位 | 后缀 | 目标与模型 |
|---|---|---|
| `s2_r_primary` | 011–013 | resist 第一名 |
| `s2_r_second` | 014–016 | resist 第二名 |
| `s2_r_third` | 017–019 | resist 条件第三名 |
| `s2_r_direct_cnn` | 020–022 | resist `direct_cnn`，$40$ 通道，sigmoid，$362321$ 参数 |
| `s2_r_b0` | 023–025 | resist `b0`，无 FiLM，`circular_cnn`，三残差块 GN，$35113$ 参数 |
| `s2_l_001` | 026–028 | litho `t2_c2_g0`，模型 `c2_g0`，无 FiLM 无头，$277720$ 参数 |
| `s2_l_b0` | 029–031 | litho `b0`，无头，$19128$ 参数 |

## 3. 数据和模拟器冻结范围

`DATA-0001` MetalSet 已登记、未经审核。生产实验 `EXP-0004`，消费实验 `EXP-0006`，限既有 pilot。按 `EV-0007` 保留本地 PNG 模拟器来源、物理单位和光学条件的不确定性。不声称 OOD 或工艺条件外推。`--manifest-dir` 明确给出授权只读目录，禁止新划分。依据 CSV 顺序校验 $5600$ 个 PNG、$1400$ 个家族，每家族一图，stem 和 family 均无跨集合交叉。灰度值除以 $255$，`area` 缩放至 $128\times128$，输入为既有 mask，标签为对应目标，训练关闭随机平移。

| 身份 | 样本数 | SHA-256，清单按 UTF-8 LF 规范化 |
|---|---:|---|
| payload | $1400$ | `ef18dc21a54f17583ddfc6072fd5fabd3a15f27653719fc8aa1d4567ccf9110f` |
| `pilot_train.csv` | $1000$ | `bcb60efc17f38ebcbe7660d4b4281415387f62cdbdc4cec925de0cfdead04b76` |
| `pilot_val.csv` | $200$ | `217944800f7313f53c0e2ca9ac196919242cc134cac0d5f1f5ab44db0d1b66cc` |
| `pilot_test.csv` | $200$ | `c848820d585f5d08cede485945180e82dc0a2d696f1df4c087ebaaf92ba8fc02` |

仅训练集更新参数。Stage 1 可整包逐字节验身份。禁止将测试样本送入 Dataset、模型、donor bank、标签统计、图表或排序。Stage 2 重审十组原始验证证据和选择摘要，在全矩阵训练及 best 冻结前不开放测试。

## 4. 指标与判定

### 4.1 P0 逐图证据与硬门槛

采用 `src/fd_gnn/audit_invariants.py` schema 2 和 `metrics.py`。每轮完整覆盖、同种子同序、按精确验证 NMSE 取最早最优轮。选中权重逐图 FP32 前向、FP64 统计。要求输入摘要、权重、轮次、样本和标签身份一致、全程有限。令 $p=128^2$，残差 $e=\hat y-y$，逐图存储原始和与十六进制表示。

$$
S=\sum_i e_i^2,\quad E=\sum_i y_i^2,\quad \mathrm{MSE}=S/p,\quad N=\mathrm{NMSE}=S/(E+10^{-12}).
$$

以 $t=(\min y+\max y)/2$ 同阈值二值化，$A=\{\hat y\ge t\},B=\{y\ge t\}$。$I=|A\cap B|,U=|A\cup B|>0,X=U-I$，$J=I/U$，轮廓 MAE 为 $X/p$。SSIM 用 $11\times11$ Gaussian 窗，$\sigma=1.5$，动态范围 $1$。同步循环平移 $(5,-7)$ 后重算误差。记录 Sobel、光谱相对误差、批量 $1/16$ 延迟、显存和耗时。逐图标准差按总体定义。

对 C2 与 B0 取所有平移和全局相位观测的最大相对 $L_2$ 误差，分母下限 $10^{-12}$。ShiftErr 和 PhaseErr 均须严格小于 $10^{-6}$。SOCS 最小值非负、负像素率为零。DirectCNN 仅记录平移与极性观察，无结构对称淘汰条件。对归一化残差频谱 $F$，$D=|F(0)|^2$，$P(S')=\sum_{k\in S'}|F(k)|^2$，$K$ 为瞳孔支撑。以下两种分解的绝对误差均不超过 $10^{-12}$，复核径向环、频带和 DC 比率，总误差为零时比率记零。

$$
\mathrm{MSE}=D+P(\{k\ne0\})=P(K-K)+P((K-K)^c).
$$

按家族和 stem 排序，整 split 按最大家族大小循环错配 donor。若干预前后预测距离为 $d$，则 $|\sqrt S-\sqrt{S'}|\le d\le\sqrt S+\sqrt{S'}$，零差时误差必须相等。常量描述符及输出必须不变。仅当 `r1` 相对 `r2` 验证 NMSE 至少改善 $5\%$，描述符离散比至少 $10^{-3}$，干预相对退化至少 $1\%$ 时标记探索性贡献，不用于排序。诊断记录第 $8$–$15$ 轮逐批梯度、更新和激活，$Q_e=V_e/\max(V_{e-1},10^{-12})$ 达到 $10$ 或 $80$ 时分别标突升或严重突升，单列第 $11$ 轮。

### 4.2 晋级与确证

十组须有可审计终态。仅诊断组允许保留有遥测支持的数值失稳失败。缺失、身份冲突、非有限或证据矛盾阻断；有完整证据但未过适用物理门槛者记明排除原因。仅对八组 resist 的全部 $200$ 个验证家族，按精确均值 $(V_j,-J_j,j)$ 升序，$j$ 为固定序号。前两名晋级，不足两名停止。第三名仅在 $100V_3\le101V_2$ 时晋级，$V_2=0$ 时也须为零。不得使用测试指标、参数量或耗时破平。第一名为唯一主候选。

测试按同一 seed、stem、家族和目标摘要配对。对模型 $a$ 报告每种子原值、最佳轮、全部辅助指标和跨种子样本标准差。

$$
\mu_{a,s}=\frac{1}{200}\sum_f N_{a,s,f},\quad
\mu_a=\frac{1}{3}\sum_s\mu_{a,s},\quad
\sigma_a=\sqrt{\frac{1}{2}\sum_s(\mu_{a,s}-\mu_a)^2}.
$$

$$
d_{s,f}=N_{a,s,f}-N_{b,s,f},\quad d_f=\frac13\sum_s d_{s,f},\quad
\bar d=\frac1{200}\sum_f d_f=\mu_a-\mu_b,\quad G=1-\mu_a/\mu_b.
$$

$\mu_b>0$ 且证据完整时判定。要求 $100\mu_a\le95\mu_b$，至少 $2$ 个种子和 $101$ 个家族严格改善。resist 另须 $\bar J_a\ge\bar J_b-0.002$。主候选对 DirectCNN 与 B0 分别通过才算整体通过。次名和条件第三名全部披露，不替换主候选。litho 固定比较 `001` 对 B0，IoU 辅助。缺失或无效时停止发布有效结论，相关收益为 `null`，禁止删种子或家族。

报告种子差、家族差均值、中位数、四分位数及改善、持平和退化数。NumPy PCG64 种子 $20261221$，有放回抽样 $200$ 个家族，保留全部模型和三种子配对，重复 $10000$ 次。用 `numpy.quantile` 的 `linear` 方法取 $\bar d$ 的 $0.025,0.975$ 分位点，记录版本。区间只描述条件家族不确定性，不改变门槛。

## 5. 实现冻结项

`src/fd_gnn/exp0006.py` 是唯一调度器。公共配置为 `configs/exp0006_track1_resist.yaml` 与 `configs/exp0006_track2_litho.yaml`。显影头公共值 `none`，按 Case 注入，保存完整有效配置和摘要。图半径 $16$，rank $12$，双流 $2$ 层，$(d_{inv},d_{eq},d_q,d_g)=(64,16,16,64)$，填充倍数 $2$，$\epsilon=10^{-8}$，软模长温度 $1$。C2 与 B0 输入 FFT 提升至 FP64，再按参数精度转换。物理路径禁用 autocast，关闭 TF32。

`exp0004-v2` 采样，$50$ 轮，无早停，batch $8$。AdamW 初始学习率 $10^{-3}$，权重衰减 $10^{-4}$，余弦调度，梯度裁剪 $1$。损失 MSE，SSIM 权重 $0$。圆周头与主干双参数组同学习率与衰减，DirectCNN 单组。仅训练启用 AMP。RAM 缓存，worker 数 $0$。预期训练和验证缓存合计 $150\,\mathrm{MiB}$，单独评估 $25\,\mathrm{MiB}$。

## 6. 预算、工件与停止条件

使用 `notebooks/exp0006_colab_runner.ipynb`，先核对来源、干净 commit、依赖与合成 Gate 0，再独立验批。正式入口顺序为 `stage1`、`select`、`stage2 --phase train`、`stage2 --phase freeze`、`stage2 --phase test`、`summarize`。三开关默认关闭。正式 NVIDIA L4，其他设备不得混入。Stage 1 估计 $2.2$–$2.5\,\mathrm h$，每组约 $14\,\mathrm{min}$，Stage 2 约 $4\,\mathrm h$，合计约 $6.2$–$6.5\,\mathrm h$。未实测，不含安装、冷启动、解包及异常重试。分阶段上限 $2.5\,\mathrm h$ 与 $5\,\mathrm h$，每组后重估，余量不足停止新分派。共 $10+18$ 或 $10+21$ 次训练，$1400$ 或 $1550$ 轮。不得缩减轮数、跳过慢组或用残缺矩阵晋级。

正式输出根 `MyDrive/litho_exp0006/outputs/`。保存 `colab_env_meta.json`、`stage1_selection.json` 与独立摘要、`stage2_training_freeze.json` 和 `exp0006_summary.json`。按 RUN-ID 隔离 `case.json`、追加式 `events.jsonl`、`epoch_evidence.jsonl`、`checkpoint_events.jsonl`、best 和 last 权重、训练日志、`training_artifacts.json`、`training_manifest.json`、对应 split 评估、诊断与 `artifact_manifest.json`，诊断组另存 `stability_telemetry.jsonl`。按实际字节 SHA-256 重审，完成后方可跳过；已训练未评估者复用冻结 best。只支持 Case 级恢复。

审批、代码或数据变化，泄漏、顺序错误、缺样、重复、非有限、证据矛盾、OOM 或损坏时停止，保留现场。有限突升及单纯误差较差不早停。仅经单独授权从 032 起按序重试，记录原 ID、事故摘要及新 ID，不覆盖现场。回滚停止新分派并保留旧接口。

`06_Experiments/EXP-0006/Run_Log.md` 已按本次冻结授权初始化为空白追加式日志。正式运行后按追加规则回填命令、revision、配置、环境、数据、时间、偏离、失败和工件摘要。完成有效运行汇总后创建 `06_Experiments/EXP-0006/Result.md`。

## 7. 风险与机制否证

- 六阶闭合比较四阶已足够、稀疏支撑需要跨差频闭合、收益来自幅值或容量三种解释。末轮差频 $D_q$，$u_q=D_q/\sqrt{|D_q|^2+10^{-12}}$。半平面按坐标序取 $q\le r$ 且 $q+r$ 在支撑内的 $22$ 个三元组，特征为 $u_qu_r\overline{u_{q+r}}$ 的实虚部。三项最小置信度 $|D|^2/(|D|^2+10^{-12})\ge100/101$ 为高置信，仅作分层。C35、C55 高置信正例四阶不变且六阶稳定区分。三种子不稳定、不可辨识负例虚假响应、纯模长响应相位，或联合对称误差 FP32 达到 $10^{-6}$、FP64 达到 $10^{-12}$ 时拒绝相位辨识主张。分别披露解析与八位量化泄漏、覆盖率和相对 `r2` 的验证差异。新增 $45056$ 参数，只有同时入围才严格配对。`triples_22_mag_ctrl` 不进入本矩阵，若未来等预算配对纯模长平均 NMSE 不劣，否证独立相位收益；当前容量解释仍未排除。
- `smooth_gauge` 比较独立复相位容量、节点因子吸收和零点导数伪差。尺度 $\sqrt{|A|^2+\epsilon^2}$。共享几何与参数的 FP64 模式、物理输出、输入与参数 VJP 误差须不超过 $10^{-10}$。关闭全部 $\omega$ 并固定渲染频谱后不得单独响应相对相位。越界先排查分母、校正、复偏置、动态描述符与几何，再拒绝吸收实现或假设。等价初值的后续漂移先按数值动力学报告，复算近零分层后再解释，禁止测试后重选。
- `r5` 如果卷积感受野外仍响应，暗场与混批梯度未跨种子稳定下降，或弱信号显著损失，则不支持该强化。合成未训练头与真实样本分开报告。两项正式基线收益不等同于机制确证。单次验证筛查、参数不等、隐含工艺及有限家族限制外推。

## 8. 冻结记录

- 审核人与批准人均为 `project-lead`，冻结日期为 2026-12-21。
- 批准引用为 `Project lead explicit chat approval on 2026-12-21 authorizing EXP-0006 Plan freeze (stage1 + stage2), DATA-0001 pilot reuse, and Colab L4 execution`。
- 授权运行范围为 `stage1`、`stage2`，仅限在 Colab NVIDIA L4 上只读复用 `DATA-0001` 的既有 pilot。
- 冻结分支为 `feat/exp0006-p0-sota-ablation`。

提交后由项目负责人在仓库外独立确认完整 40 位 commit SHA、Plan 的 LF SHA-256 和独立授权 JSON 文件的字节 SHA-256。授权文件以 `git_sha` 和 `plan_sha256` 绑定提交与计划，通过 `--authorization` 传入文件路径，通过 `--authorization-sha256` 传入其独立确认的摘要。正式运行前复核代码来源、干净提交和环境。本文不自引用提交或 Plan 摘要，不以运行时自算值代替独立授权。冻结后偏离须追加记录。

两份 YAML 与三份 CSV 使用 UTF-8 LF 规范化后的 SHA-256。矩阵与 payload 分别采用调度器的矩阵摘要与 pilot 内容摘要。

| 冻结项 | SHA-256 |
|---|---|
| `configs/exp0006_track1_resist.yaml` | `d5e2ee882193242cb6826c40352f6f19969aef22e7eed9d6192160c481068986` |
| `configs/exp0006_track2_litho.yaml` | `0d5f7dd058e850c5d366b828238af82a0eb833958946b9c87734f663c25d5726` |
| `MATRIX_SHA256` | `2c946056f57bda5c673abe4e0a07b9b864d4fd21a0aef76f37b9b95108360321` |
| `PAYLOAD_SHA256` | `ef18dc21a54f17583ddfc6072fd5fabd3a15f27653719fc8aa1d4567ccf9110f` |
| `pilot_train.csv` | `bcb60efc17f38ebcbe7660d4b4281415387f62cdbdc4cec925de0cfdead04b76` |
| `pilot_val.csv` | `217944800f7313f53c0e2ca9ac196919242cc134cac0d5f1f5ab44db0d1b66cc` |
| `pilot_test.csv` | `c848820d585f5d08cede485945180e82dc0a2d696f1df4c087ebaaf92ba8fc02` |

## 9. 预注册检查

2026-12-21 已批准冻结，正式运行前逐项复核独立授权与干净提交。

- [x] 负责人核对方法局部关联、数据使用范围、机制否证与收益门槛。
- [x] 确认环境、预算、重试策略、工件留存和运行日志权限。
- [x] 负责人签署冻结协议，确认第 8 节的冻结摘要和允许阶段。
