---
schema_version: "1.0"
id: EXP-0005
type: experiment-plan
title: "METHOD-0003 双轨短程消融 — 非线性 resist 读出与全谱条件归因"
lifecycle_status: active
authority_class: working
authority_scope: preregistration-only
created_by: ai
content_origin: ai-assisted
created_at: 2026-12-18
updated_at: 2026-12-18
owner: project-lead
review_status: approved
reviewed_by: project-lead
approved_by: project-lead
approval_ref: "Project lead explicit chat approval on 2026-12-18 covering METHOD-0003 method-local ablation, DATA-0001 pilot reuse, and 7-run L4 execution"
approval_status: approved
core_alignment: pass
experiment_state: preregistered
plan_frozen_at: 2026-12-18
source_ids: []
data_ids: [DATA-0001]
evidence_ids: [EV-0007]
physics_constraint_ids: []
pc_ids: []
hypothesis_ids: []
method_ids: [METHOD-0003]
experiment_ids: [EXP-0004]
decision_ids: []
supersedes:
superseded_by:
exclude_from_synthesis: false
---

# EXP-0005 双轨短程消融计划（已冻结、已预注册）

**项目负责人于 2026-12-18 明确批准并冻结本计划（`preregistered`）。** 授权仅覆盖 METHOD-0003 方法内消融、DATA-0001 pilot 复用和七组 NVIDIA L4 运行。正式运行前仍须通过 §8 的全部校验。METHOD-0003 保持 `tested`、`draft`、候选状态，未被选定。本计划不作项目级决策。

## 1. 问题与研究边界

本实验对应 `00_Project_Core/Research_Requirement.md` §1、§2、§3、§5、§6、§7、§8。输入为单张 mask，输出为 `litho` 或 `resist` 灰度图。模型在一次前向传播内完成频域建模、光学渲染和可选的 resist 读出。无外部推理后处理。研究范围限于正向代理。

- **Track 1** 检查零锚定与标量优化器设置能否降低暗区残差，再检查圆周卷积能否降低点式读出仍留下的带外误差并保持轮廓质量。
- **Track 2** 固定 mode head 宽度和 LayerNorm，区分逐 mask 描述符收益与额外通道容量。用跨家族干预检验描述符对真实目标误差的影响，再检验多频带编码和多层 FiLM 的联合改动。
- **联合测试** 在 `resist` 上检验整套 FiLM 改动。七组设计不能单独识别每一处 FiLM 的边际贡献。
- §8 已确认本次消融限于 `05_Method_Design/METHOD-0003_Mask_Conditioned_Effective_Mode_FD_GNN.md` 的候选边界。未借用其他 HYP，也没有注册为输出校正的 PC。`hypothesis_ids` 与 `physics_constraint_ids` 均为空。任务单中的 A1-008、A1-013、A1-014、A2-003、L2-002、L3-009 仅作诊断标签。

## 2. 七组固定矩阵与控制变量

每组各取 $1$ 个种子 $42$，独立初始化。按表序执行，前 $3$ 组使用 `configs/exp0005_track2_g2.yaml`，后 $4$ 组使用 `configs/exp0005_track1_resist.yaml`。表中序号是拟分配的运行后缀，不表示已经运行。

| 序号 | case | 目标 | 模型 | `resist_head_type` | 训练参数量 | 比较用途 |
|---|---|---|---|---|---|---|
| 001 | `t2_c2_g0` | `litho` | `c2_g0` | `none` | $277720$ | 常量描述符容量对照 |
| 002 | `t2_c2_g2_v2` | `litho` | `c2_g2` | `none` | $347544$ | 原版 G2 编码器，统一新运行协议 |
| 003 | `t2_c2_g2_film` | `litho` | `c2_g2_film` | `none` | $419616$ | 多频带 G2 与图内 FiLM |
| 004 | `t1_c2_g2_anchored_sigmoid` | `resist` | `c2_g2` | `anchored_sigmoid` | $347546$ | T1-A 零锚定 |
| 005 | `t1_c2_g2_circular_cnn` | `resist` | `c2_g2` | `circular_cnn` | $363529$ | T1-B 局部非线性 |
| 006 | `t1_c2_g0_circular_cnn` | `resist` | `c2_g0` | `circular_cnn` | $293705$ | T1-B 常量条件对照 |
| 007 | `t1_c2_g2_film_circular_cnn_film` | `resist` | `c2_g2_film` | `circular_cnn_film` | $444961$ | T1-C 联合改动 |

所有组保持 $128\times128$、圆盘 $\mathcal K=\{k\in\mathbb Z^2:\|k\|_2\le16\}$、$K_{\mathrm{cut}}=16$、$R=12$、$T=2$、原有对称多尺度 Pair stencil、Alt 1 双流、Alt 4 SOCS-FFT 和 $2$ 倍频域补零。$(d_{\mathrm{inv}},d_{\mathrm{eq}},d_q,d_g)=(64,16,16,64)$。$g_M$ 为每图独立描述符。对照使用可学习常向量 $g_{\mathrm{const}}$，初始全零。所有七组 mode head 均对 $96+64=160$ 个输入通道做 LayerNorm，再以 $64$ 个隐藏通道和 SiLU 输出 $2R$ 个实通道。

### 2.1 读出

对非负 SOCS 强度 $I$，T1-A 使用 $a_0=15$、$c_0=-6$。令 $\sigma$ 为 sigmoid。

$$
f(I)=\frac{\sigma(aI+c)-\sigma(c)}{\max(1-\sigma(c),10^{-6})}
$$

减法在 FP64 计算，按输出精度截到 $[0,1)$ 内可表示的值。$f(0)=0$ 仅约束零输入，不能保证预测残差的 DC 消失。未锚定接口和旧布尔开关仅用于兼容和合成测试，不增加正式组数。

T1-B 的实值单通道输入先经 $24$ 通道 stem，再经 $3$ 个残差块。stem 和每个块均使用无偏置 $3\times3$ 圆周卷积、步长 $1$、填充 $1$、$8$ 组 GroupNorm 和 SiLU。每块将变换结果加回输入。末层 $1\times1$ 卷积的初始权重乘 $0.25$，偏置为 $-4$，随后为 sigmoid。初始零输入响应约 $0.017986$。无池化、上下采样、BatchNorm 或空间坐标。T1-C 在每个残差块的归一化与 SiLU 之间使用零初始化通道 FiLM。

### 2.2 频谱条件与对称性

原版 G2 保持五通道频谱 CNN 和 mean/max 聚合。多频带 G2 对居中傅里叶系数沿用 `safe_complex_abs` 的平滑幅值 $u=\max(\sqrt{|A|^2+10^{-24}}-10^{-12},0)$，取 $v=u/(\max_j u_j+10^{-8})$。五通道为 $u,\log(v+10^{-4}),u^2,\widetilde j_x,\widetilde j_y$。峰值只用于尺度归一化。频谱 CNN 输出汇聚 mean 与平滑 RMS。另对归一化功率 $v^2$ 汇聚同样两项。对任意非空区域 $S$，平滑 RMS 取 $\sqrt{|S|^{-1}\sum_{j\in S}x_j^2+10^{-16}}-10^{-8}$，空区域取零。

按半径 $r=\|j\|_2$ 统计 DC、$(0,8]$、$(8,14]$、$(14,16]$、$(16,32]$、$(32,\infty)$ 六个环区。五个非 DC 区还各自按方向模 $180^\circ$ 划分为以 $0^\circ,45^\circ,90^\circ,135^\circ$ 为中心、宽 $45^\circ$ 的扇区，左闭右开。共 $26$ 个区域、$52$ 个附加统计量。与 CNN 特征拼接后映射到 $g_M$。

每轮消息更新后，实流取 $(1+\gamma_{\mathrm{inv}})h+\beta_{\mathrm{inv}}$，复流只取 $(1+\gamma_{\mathrm{eq}})z$，其中 $\gamma_{\mathrm{eq}}$ 为不变实门。读出前将 $g_M$ 投影到每个通道的四组系数，与 $(1,\widetilde k_x,\widetilde k_y,\|\widetilde k\|_2)$ 收缩以调制局部特征。保留原有 $g_M$ 拼接通路。所有 FiLM 投影的权重和偏置初值为零，因此相对于同一编码器及共享权重，新增调制初始为恒等映射。整数圆周平移及全局相位对称性按 §4 检验，浮点阈值仍可能失败。

## 3. 数据与切分

使用 `02_Evidence/DATA-0001_MetalSet_PixelILT_Litho.md` 中登记的 DATA-0001。§8 已明确授权本实验只读复用 EXP-0004 的冻结 pilot 切分。每行使用 `mask_relpath` 和对应的 `litho_relpath` 或 `resist_relpath`。原图转单通道 FP32，除以 $255$，以 `area` 缩放到 $128\times128$，无随机平移增强。`printed` 只参加包完整性校验。

| 清单（只读） | 样本与独立家族数 | LF SHA-256 |
|---|---|---|
| `06_Experiments/EXP-0004/manifests/pilot_train.csv` | $1000$ | `bcb60efc17f38ebcbe7660d4b4281415387f62cdbdc4cec925de0cfdead04b76` |
| `06_Experiments/EXP-0004/manifests/pilot_val.csv` | $200$ | `217944800f7313f53c0e2ca9ac196919242cc134cac0d5f1f5ab44db0d1b66cc` |
| `06_Experiments/EXP-0004/manifests/pilot_test.csv` | $200$ | `c848820d585f5d08cede485945180e82dc0a2d696f1df4c087ebaaf92ba8fc02` |

由 `scripts/pack_metalset_pilot.py` 按清单复核 $5600$ 个 PNG，其 `payload_sha256` 必须为 `ef18dc21a54f17583ddfc6072fd5fabd3a15f27653719fc8aa1d4567ccf9110f`。每个家族仅一个 stem，跨切分 stem 与 $D_4$ 加平移规范化家族交集都须为空。只在验证集选择 checkpoint。测试集用于未见家族评价与固定干预，禁止按测试结果调参或延长训练。

数据仅为既有灰度代理。`02_Evidence/Evidence_Ledger.md` 的 EV-0007 仍为 `unverified`。未调用新模拟器，原始模拟器版本、物理单位、光学条件 $\alpha$ 和工艺角均未经验证或缺失。没有条件 OOD 切分，不外推真实工艺表现。

## 4. 指标、基线与判定规则

### 4.1 计量

实现入口为 `src/fd_gnn/metrics.py`、`src/fd_gnn/evaluate.py` 和 `src/fd_gnn/exp0005.py`。所有比较在同一目标、相同家族上进行。下标为 §2 的运行后缀。报告中 NMSE 和比例采用小数。下列阈值已随本计划冻结。

对每张测试图，令 $e=\hat I-I_{\mathrm{target}}$，$E=\operatorname{FFT2}(e)/(HW)$。以 FP64 独立计算空间能量和频谱能量。

$$
\mathrm{MSE}=\frac{1}{HW}\sum_x e(x)^2,\qquad
\mathrm{DC}=|E(0)|^2,\qquad \mathrm{AC}=\sum_{q\ne0}|E(q)|^2
$$

$$
\mathcal D=\{(k-l)\bmod(H,W):k,l\in\mathcal K\},\qquad
B=\sum_{q\in\mathcal D}|E(q)|^2,\qquad O=\sum_{q\notin\mathcal D}|E(q)|^2
$$

$\mathcal D$ 取所有离散瞳孔点对之差，含 DC，共 $3145$ 个格点。按图核对 $\mathrm{DC}+\mathrm{AC}=B+O=\mathrm{MSE}$，报告两种守恒绝对误差的全图最大值。各项等权平均。`dc_mse_fraction` 是平均 DC 除以平均 MSE，总误差为零时记零。

| 指标 | 实现与归约 | 作用 |
|---|---|---|
| $N$ | 每图 $\lVert e\rVert_2^2/(\lVert I_{\mathrm{target}}\rVert_2^2+10^{-12})$ 的算术均值，另报总体标准差及中位数 | 主要精度，越低越好 |
| $J$ 与边缘 | 每图以目标极差中点二值化预测及目标，比较大于等于阈值的像素集合，交集除以并集且分母至少 $1$，按图平均。另报二值 MAE 和两方向 Sobel 梯度幅值的平均绝对差 | IoU 越高越好 |
| SSIM 与频谱 | $11\times11$ 高斯窗，$\sigma=1.5$，动态范围 $1$，常数 $0.01^2$ 与 $0.03^2$。另报谱相对 $L_2$ 及四舍五入半径 $0$ 至 $32$ 的平均绝对误差 | 辅助行为诊断 |
| ShiftErr | 圆周位移 $(3,-5),(-7,4),(11,9)$，计算输出与对应平移预测的逐图相对 $L_2$ 最大值。另报输入和目标同时平移 $(5,-7)$ 的 NMSE | 要求 $1\Delta$ 等变 |
| PhaseErr | $A\mapsto e^{i\phi}A$，$\phi\in\{0.73,\pi\}$，另测 $M\mapsto-M$。取输出相对 $L_2$ 最大值 | 要求全局相位及极性不变 |
| 成本与有效性 | 记录训练及评估峰值显存、参数量、运行时间和每图延时。批量 $1,16$ 各预热一次后同步计时三次取中位数。另报负值率、Hermitian 残差、拓扑与读出前同 modes 的 W3 稀疏对照 | 禁止按单项成本或精度选定方法 |

相对 $L_2$ 分母为参考范数与 $10^{-12}$ 的较大者。`per_mask_metrics` 保留 `stem`、`family_id`、`mse`、`nmse`、`dc_mse`、`ac_mse`、`contour_iou`。内部比较以完全相同的家族和 stem 配对，并报告处理组减对照组的平均 NMSE 差与严格胜出数。单种子筛查不作多重检验显著性声明。

### 4.2 描述符干预

按 `family_id` 和 `stem` 排序全测试集，向前取相距最大家族样本数的循环供体。本 pilot 每家族一张，供体各使用一次，禁止同家族和批内自配。对每图单独编码与重放，不混合 mask、标签或接收者的 $A_{\mathrm{full}}$。多层 FiLM 重算全部依赖 $g_M$ 的消息层、mode head 和 resist head。记录完整 `donor_by_stem`。不可构造跨家族置换时终止。

- 比较输出的全像素平均绝对差、最大绝对差和逐图相对 $L_2$ 均值。用接收者的相同真实标签分别计算原始和干预后的 MSE、NMSE。令 $\delta=N_{\mathrm{shuffle}}-N$，$D=\delta/(N+10^{-12})$。正值表示打乱后误差增大。
- 设 $m=\operatorname{mean}_i\|g_i\|_2$，$s=\|\operatorname{std}_i(g_i)\|_2$，按通道使用总体标准差。报告 $m,s,C=s/(m+10^{-12})$。判定“有可测目标贡献”同时要求 $C\ge10^{-3}$、$D\ge0.01$，下表简记为条件 $G$。单独输出发生变化不足以证明有益。

### 4.3 冻结历史参照与预注册门槛

历史参照取自 `06_Experiments/EXP-0004/Result.md` §3.2–§3.3。`litho` 的 `b0`、`b2`、`c2_l0`、`c2_g2` 的 NMSE 分别为 $0.0154\%,0.0103\%,0.0168\%,0.0129\%$。`resist` 的纯 `c2_g2`、旧 sigmoid、`direct_cnn` 分别为 $6.5560\%,22.1315\%,0.4636\%$，对应 IoU 为 $86.32\%,90.59\%,94.88\%$。旧 sigmoid 的 DC 占比约 $86\%$ 属于该报告 §4 的事后估算。本实验重新逐图计量。历史值仅为单种子外部参照，尤其旧运行的随机数协议与缓存策略不同。

**共同有效性门** 要求七组全部完成且身份匹配，ShiftErr 与 PhaseErr 分别严格小于 $10^{-6}$，负像素率为零，最大 Parseval 误差不超过 $10^{-12}$。001 与 006 的 $C\le10^{-12}$，打乱后的最大绝对差不超过 $10^{-7}$。

| 检验 | 全部满足才通过 |
|---|---|
| T2 原版 G2 归因 | $N_{002}\le0.95N_{001}$ 且 002 满足 $G$ |
| T2 多频带与 FiLM | $N_{003}\le0.95\min(N_{001},N_{002})$、$N_{003}<0.000154$ 且 003 满足 $G$ |
| T1-A 低暗区残差 | $N_{004}\le0.9\times0.065560$、$J_{004}\ge0.9059$、DC 占比不超过 $0.20$，最佳轮零输入响应为零 |
| T1-B 非线性 | $N_{005}\le0.9\min(N_{004},0.065560)$、$J_{005}\ge0.9059$ 且 $O_{005}<O_{004}$ |
| T1-B 条件归因 | $N_{005}\le0.95N_{006}$ 且 005 满足 $G$ |
| T1-C 联合改动 | $N_{007}\le0.95N_{005}$、$J_{007}\ge J_{005}$ 且 007 满足 $G$ |

共同门通过后，逐项判定。任一行有条件未满足即拒绝该行的预期收益。Track 1 以 T1-B 非线性为主检验，Track 2 以原版 G2 归因为主检验，其他各行独立报告，不因某一行通过而替代另一行。对称性或常量对照失败时拒绝相应结构保证，其他收益只作描述性观察。缺失、数值异常、泄漏、身份不符或协议偏离未解决时标为无效或无法判定，禁止删去失败组后宣称通过。

## 5. 实现与复现

- 代码位于当前 Git 工作树的 `src/fd_gnn/`。审核入口为 `notebooks/exp0005_colab_runner.ipynb`，矩阵与校验在 `src/fd_gnn/exp0005.py`。使用包含已签署 Plan 的干净 Git 提交，运行前记录完整 SHA、Plan LF SHA-256、配置及清单的原始和 LF 哈希、模型名和实际生效配置哈希。每组及汇总前复核，禁止串用旧输出。
- Track 1 配置 LF SHA-256 为 `be75ac7e522cc7d121b99f25ed3ffb22812d8a6a93b243cb9cfa556695548fd2`。Track 2 为 `0b6268ca66f1ec8b9f7ad88ad2f46dc324bcf64c78802812953b4fdecc26d484`。
- 环境为 Google Colab Pro NVIDIA L4，依赖见 `requirements.txt`、`pyproject.toml`。记录 Python、PyTorch、CUDA、GPU 型号和显存。训练外层开启 AMP，验证和测试关闭。七组均以 FP64 输入 FFT 降低近零频率的舍入放大，进入网络时转 complex64。消息、频谱 CNN、渲染、圆周 CNN 均保护 FP32 路径。锚定减法及误差能量核验使用 FP64。
- `exp0004-v2` 使用独立随机流。Python、NumPy、PyTorch 模型初始化和 RandomSampler 各从种子 $42$ 开始，训练及验证 DataLoader 的生成器分别取 $43,44$。采样器跨 epoch 连续使用。记录各轮有序 stem 的 SHA-256，七组必须相同。各模型的初始化随机数消耗量可以不同。
- 训练集与验证集的缩放后输入和标签在 RAM 中各缓存一次，共 $150\,\mathrm{MiB}$，测试集另需 $25\,\mathrm{MiB}$。缓存上限 $1024\,\mathrm{MiB}$。`num_workers` 为 $0$。批量 $8$，只以最终预测 MSE 训练。AdamW 默认矩估计系数 $(0.9,0.999)$，稳定项 $10^{-8}$，初始学习率 $10^{-3}$，权重衰减 $10^{-4}$，全局梯度范数上限 $1$。标量头初始学习率为主干的 $10$ 倍且不衰减权重，CNN 头倍率为 $1$ 且沿用主干衰减。所有组按 epoch 共用 $50$ 轮余弦退火至零。每轮记录学习率、验证指标及适用的 `scale`、`bias`、`zero_response`。
- Gate 0 运行 `tests/test_fd_gnn_physics.py` 与 `tests/test_exp0005_modules.py`。不设置 `METALSET_ROOT`，旧套件的真实 PNG 优化步骤按原逻辑跳过。合成项目须无失败，检验零初始化、非零梯度、舍入稳定性、对称性、归因、能量守恒、旧接口和审批拦截。L2-002 单独以原生 FP32 FFT 的单频输入比较两版编码器参数梯度，取三个位移的最大相对 $L_2$，新版本须小于 $10^{-4}$ 且低于旧版的 $1\%$。该测试不使用前述 FP64 输入保护。

## 6. 预算、停止与产物

L4 缓存模式的 $30$ 至 $45\,\mathrm{min}$ 为总耗时估计，尚未实测。以七组各 $50$ 轮、共 $350$ 轮为固定上限，不早停，不加入额外种子或正式组。每轮验证，严格较小的验证 NMSE 替换最佳权重，同分取较早一轮。保存末轮权重并重载最佳权重评估。记录实际缓存构建、训练、评估和全过程时间。不得按观察结果延长预算。

签署缺失、Gate 0 失败、切分或身份异常时禁止启动。出现非有限损失或梯度、OOM、数据损坏、中断、无效 checkpoint 或报告不一致时停止，保留失败记录，禁止自动覆盖、重训或改变批量。审查偏差后才能另行分配运行 ID。

- 运行器从 Drive `MyDrive/litho_exp0004/metalset_pilot_1400.tar` 读取既有包，输出限于新目录 `MyDrive/litho_exp0005/outputs/`。每个 case 使用独立子目录。预留 `RUN-EXP-0005-001` 至 `RUN-EXP-0005-007`，正式启动时分配。
- 每组保存 `events.jsonl`、模型名前缀的 `_best.pt`、`_last.pt`、`_train_metrics.json` 和 `_test_eval.json`。事件记录追加 UTC 时间、命令、环境、身份、失败或完成状态、组内耗时及完成时四个产物的 SHA-256。重复执行只复用已完成且复核通过的目录。
- 七组复核后生成 `exp0005_colab_summary.json` 并显示 Markdown 比较表及配对差表。训练与评估各自的 `total_wall_sec` 不含建缓存的 `cache_build_sec`。汇总的 `case_wall_sec` 累加各组从启动训练到评估复核结束的用时，包含缓存和中间校验，不含首次环境准备、解包及 Gate 0。共同门失败时，六项收益判定均为 `null`。正式执行后须将运行、失败、偏差、哈希及实际预算追加至实验目录的 `Run_Log.md`，另在 `Result.md` 区分观察和解释。本稿不预建运行记录或结果。

## 7. 风险与解释限制

样本量、量化、分辨率、单种子和固定条件均限制外推。G0 对齐 mode head 容量，未匹配编码器总参数量。标量初值、优化器倍率和锚定同时变化。多频带、图内调制和读出调制也共同改变。GroupNorm 使用图内统计，像素响应可能依赖全图。跨家族置换衡量冻结权重在一次错配下的敏感度，无法独立证明物理机制。GPU scatter 可能存在数值非确定性。历史基线沿用旧实现，比较时须保留协议差异。

无论结果如何，本实验不验证物理单位、模拟器来源、跨工艺泛化或先进节点精度。失败时保留全部对照与旧实现，任何后续方向均待项目负责人审阅。

## 8. 审批与冻结（已签署）

- [x] 负责人已审阅 §1 的方法内关联和 DATA-0001 pilot 复用范围。
- [x] 负责人已核对七组、阈值、计算预算、环境、代码和合成 Gate 0 回执。
- [x] 项目负责人明确批准本实验的 L4 正式执行，并在此登记可追溯的批准依据。

| 签署字段 | 签署记录 |
|---|---|
| 审阅人及日期 | project-lead，2026-12-18 |
| 项目负责人 | project-lead |
| 明确批准依据 | Project lead explicit chat approval on 2026-12-18 covering METHOD-0003 method-local ablation, DATA-0001 pilot reuse, and 7-run L4 execution |
| 冻结日期 | 2026-12-18 |

1. 由项目负责人完成上述三项核对，勾选并填写签署表。明确批准依据须覆盖 METHOD-0003 方法内消融、DATA-0001 pilot 复用和七组 L4 执行。正式运行前同步实验登记和数据使用范围。
2. frontmatter 的 `reviewed_by` 填审阅人，`approved_by` 填 `project-lead`，`approval_ref` 填可追溯的批准引用，`plan_frozen_at` 填 `YYYY-MM-DD`。将 `review_status` 和 `approval_status` 改为 `approved`，`lifecycle_status` 改为 `active`，`experiment_state` 改为 `preregistered`。保留原作者与内容来源。
3. 确认 Colab 可读取包含已签署 Plan、代码、配置与测试的干净 Git 提交。用该版本的 Notebook 选择 NVIDIA L4，核对 `REPO_URL`、`BRANCH` 和 `PILOT_TAR`。本次获批版本的 `EXP0005_PLAN_APPROVED` 与 `CACHE_RESIZED_IN_RAM` 均已设为 `True`。选择 Run all 从第一格按序运行并核对提交与 Plan 哈希。
4. 合成 Gate 0 与签署检查都通过后，运行器才挂载 Drive、校验 pilot、逐组派发并汇总。开关不能代替签署。训练和评估入口均须核对已冻结的派发配置。`--smoke-test` 不授权访问本实验数据。首次运行后禁止改写本计划，所有偏差写入追加式运行日志。
