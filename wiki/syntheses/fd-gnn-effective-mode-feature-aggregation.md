---
title: "FD-GNN Effective Mode Feature Aggregation"
aliases: []
type: synthesis
lifecycle_status: draft
authority_class: derived
authority_scope: human-readable-wiki-only
created_by: ai
content_origin: ai-assisted
created_at: 2026-10-14
updated_at: 2026-12-17
review_status: unreviewed
core_alignment: pass
epistemic_boundary: "candidate-method-only; METHOD-0003 tested/draft (EXP-0004 single-seed pilot completed 2026-12-17, NOT selected); SRC-0016–SRC-0018 unaudited background; EV-0007 unverified; DATA-0001 lacks optical conditions alpha"
canonical_refs:
  - "08_Project_Status/FD_GNN_Effective_Mode_Progress_Review_2026-10-14.md"
  - "08_Project_Status/FD_GNN_Global_Context_Candidates_2026-10-14.md"
  - "05_Method_Design/METHOD-0003_Mask_Conditioned_Effective_Mode_FD_GNN.md"
  - "06_Experiments/EXP-0004/Plan.md"
  - "06_Experiments/EXP-0004/Run_Log.md"
  - "06_Experiments/EXP-0004/Result.md"
  - "02_Evidence/DATA-0001_MetalSet_PixelILT_Litho.md"
source_ids: [SRC-0014, SRC-0015, SRC-0016, SRC-0017, SRC-0018]
data_ids: [DATA-0001]
evidence_ids: [EV-0007]
method_ids: [METHOD-0003]
experiment_ids: [EXP-0004]
decision_ids: []
---

# `FD-GNN`: Mask-Conditioned Effective Mode 架构收敛与 `EXP-0004` 验证框架（`METHOD-0003`）

## 1. 研究状态与认知边界

> **派生说明与非权威边界：** 本页是面向人类阅读的 Wiki 综合笔记（`authority_class: derived`），不构成 Verified Evidence，亦不改变项目范围或方法选择状态。

2026-12-17 候选方法 `METHOD-0003`（Mask-conditioned Effective Mode `FD-GNN`）已在批准冻结后的 `EXP-0004` 中完成全部 Gate 0 物理单测与 10 组单种子（`seed=42`）真实数据 Pilot 实验（`method_state: tested`）。读者必须严格区分以下状态边界：

- **已实测但非选定候选方法：** `METHOD-0003` 当前状态已由 `specified` 推进至 `tested`，但仍保持 `lifecycle_status: draft`、`authority_class: working`、`authority_scope: candidate-method-only`（`decision_ids: []`），**不是**已选定（`selected`）的项目方法。依据 `ADR-0003`，单种子可行性实验不构成战略选型；独立候选 `METHOD-0001` 与 `METHOD-0002`（direct-pairwise FD-NIG）保持不变。
- **实验边界与未核验范围：** `EXP-0004` 当前处于 `experiment_state: completed`（尚未完成多种子独立复现核验，非 `verified`），仅覆盖 $128 \times 128$ 分辨率、`DATA-0001`（`MetalSet`）单一隐含固定光学条件（缺失 $\alpha$）下的 `1,000 / 200 / 200` 唯一家族划分。`EV-0007` 仍为 `unverified`；`SRC-0016`–`SRC-0018` 仍为未完成 Human Audit 的背景资料。
- **理论与文献边界：** `NA-0011` 与 `NA-0012` 关于 `W1`–`W6` 诊断、`Alt 1`–`Alt 4` 架构分析及 Encoder $\beta$ 的推导均属 `content_origin: ai-assisted` 理论分析，尚待 `EXP-0004` 实证检验。三篇基础图网络文献 `SRC-0016`–`SRC-0018`（及对应 `BG-0003`–`BG-0005`）仍为未完成全文 Human Audit 的背景资料，无本地 PDF 且未提升为 Verified Evidence。
- **数据与物理范围边界：** `EV-0007` 仍为 `unverified`。外部候选数据集 `DATA-0001`（`MetalSet`）虽已完成面向 `EXP-0004` 的零泄漏家族划分清单冻结（`split_state: exp0004-manifests-frozen`），但仍保持 `data_state: registered`、`review_status: unreviewed`——**不含显式光学与工艺参数 $\alpha$**，本地 PNG 的物理单位、剂量阈值及确切仿真器来源均未核验。因此 `METHOD-0003` 本阶段仅在单一隐含固定光学条件下检验单次前向代理可行性，严格位于 [[Forward Computational Lithography Simulation]] 边界之内，明确排除 `ILT`、mask optimization、mask generation 与 gradient trust certification。
- **与 Core 物理整合范式的关系：** 与 Core 中先做高维神经预测再行 [[Output-level Physical Correction]]、[[Physics-defined Solution Space Projection]] 与 [[Projection-based Knowledge Distillation]] 的候选路径不同，`METHOD-0003` 将部分相干双线性光学结构直接内嵌于可微前向渲染器（`physics_constraint_ids: []`）。两种 [[Physics Knowledge Integration]] 路线在保护 [[Neural Representation Learning]] 能力与有限数据泛化上的优劣仍是开放问题。

---

## 2. 架构收敛总览：严格三节点图与 `W1`–`W6` 系统性化解

2026-10-14 早期草案提出了两条未决思路：标量差频加权聚合 Candidate A（$s_k = \sum_{l \in \mathcal{N}(k)} w_\theta(k-l) A(k)A^*(l)$）以及直接在原始 $[\operatorname{Re}, \operatorname{Im}]$ 通道上做 softmax `attn` + 分量 `max` 的两轮消息传递，并假定渲染端直接沿稀疏 Pair 集合累加再做逆变换。经过 `NA-0011` 与 `NA-0012` 的系统审查，早期方案暴露出六个结构性缺陷（`W1`–`W6`）。

2026-12-15 的 `METHOD-0003` 收敛方案（主候选组合 `C2-G2`：`Alt 1` + Shift-Invariant `G2` + 解耦式 `Alt 4` `SOCS-FFT`）在**严格保持三节点拓扑 $(F_k, P_{k,l}, D_q)$ 与 $q = k - l$ 路由不变**的前提下（零 $F$–$F$ 边、零 $F$–$D$ 边、零 $D$–$D$ 边、零第 4 类节点、零实空间 $(x, y)$ 坐标），逐一化解了 `W1`–`W6`：

| 缺陷编号 | 早期方案根因与失效机理 | 2026-12-15 `METHOD-0003` 收敛解法 | `EXP-0004` 对应检验 |
|---|---|---|---|
| `W1` | 原始 $[\operatorname{Re}, \operatorname{Im}]$ 破坏平移对称性；让模式随 $e^{-i 2\pi k \cdot \Delta}$ 变换触发 $2\Delta$ 双倍平移陷阱；单靠归一化 $p_{k,l}$ 搬运诱发平坦联络全纯坍缩（Lemma 1）；三点双谱破坏全局相位/极性不变性且在 $A(q) = 0$ 处恒零（Lemma 2） | `Alt 1` Dual-Stream MPNN + 双向 $D_q$ 4-point trispectrum contraction $\tau_{k,l}^{(t)}$ + 无偏置 $W_{\mathbb{C}}$ + 末端 $u_k^{(T)}$ 精确 $0\Delta$ 收缩，实现严格 $0\Delta$ 模式不变性与 $1\Delta$ 光强平移等变性 | Gate 0 精确平移/全局相位/反全纯单元测试；Gate 1 对比对称性破缺基线 `B2` |
| `W2` | 朴素 `attn` + 分量 `max` 丧失邻居基数/能量分辨力；无向边混叠 $\pm q$；复数分量级 ReLU/max 破坏 $U(1)$ 相位（Chimera phasor）；硬 `modulus-argmax` 在共轭对称 $\lvert A(-l) \rvert = \lvert A(l) \rvert$ 处引发 $O(1)$ 旋转跳变 | 有向 $\pm q$ 边描述子 $e_{k \leftarrow l}^{\mathrm{inv},(t)}$ / $e_{l \leftarrow k}^{\mathrm{inv},(t)}$；实流采用 `Guarded PNA`（五路聚合 + 三路对数度数缩放）；复流采用光滑 `soft-modulus` 池化 | Gate 0 等模长光滑性与零度数边界测试；Gate 1 `C2-L0` 对比 `B2` |
| `W3` | 将内部稀疏 Pair 集合 $\mathcal{P}$ 直接用于渲染端等价于施加二值 Hadamard 掩码 $M_{\mathcal{P}} \odot K_{\mathrm{eff}}$，破坏半正定（PSD）非负性（$N = 4$ 秩 $1$ 反例给出 $I_{\mathcal{P}}(2) = -0.25 < 0$）并产生截断偏差 | **解耦**内部稀疏 GNN 消息传递（$\mathcal{P}$）与外部全配对 `Alt 4` `SOCS-FFT` 物理渲染；`SparsePairRenderer` 仅保留作诊断对照 | Gate 0 复现 $N = 4$ 负光强反例与 `Alt 4` 非负校验；Gate 1 同模式对比稀疏渲染偏差 |
| `W4` | 依据掩码频谱幅值排序选边使大量高频连向直流枢纽 $F_0$，引发星型枢纽过挤压（star-hub over-squashing）与掩码依赖拓扑 | 采用平移不变、转置对称的固定多尺度差频模板 $\mathcal{P}$，并激活 $D_q$ 执行 $O(\lvert \mathcal{P} \rvert d_q)$ 双向汇聚与分发，绕开 $F_0$ 瓶颈 | 强制汇报 $C_2^{\mathrm{full}}$、$C_2^{\setminus\{0\}}$、$C_2^{\mathrm{energy}}$ 与 $D_q$ 重数分布 |
| `W5` | 固定光学条件的薄掩码 Hopkins 成像中，物理 `TCC` 本身与掩码 $M$ 无关；若不设静态基准，难以判断 mask-conditioned $b_r(k; M)$ 是否真有物理与统计收益（且单通道 $b_r$ 存在 $U(R)$ 酉规范不可辨识性） | 强制设立 mask-independent 静态基线 `B0`（`StaticSOCSBaseline`）；所有模型以图像/轮廓/差频误差 $E(q)$ 评估，并设计条件 `resist` 非线性探针 | Gate 1 `C2-G2` 须相对 `B0` 实现 $\ge 10\%$ `NMSE` 下降；Gate 2 条件 `resist` 双头探针 |
| `W6` | 双线性干涉差频 $q = k - l$ 使光强频谱带宽加倍（$q_{\max} = 2 K_{\mathrm{cut}}$），未补零的循环离散网格产生频谱卷绕混叠（wrap-around aliasing） | `Alt 4` `SOCS-FFT` 采用 $2\times$ 中心频率零填充（$2H \times 2W$）与分辨率无关傅里叶级数约定，彻底消除二次带宽混叠 | Gate 0 `pad_factor=2` vs. `pad_factor=1` 幅值一致性与混叠检验 |

> **说明（关于早期 Candidate A / `B1`）：** 早期标量聚合 $s_k = \sum_{l \in \mathcal{N}(k)} w_\theta(k - l) p_{k,l} = A(k)(w_\theta * A^*)(k)$ 已在理论层面归类为线性因式分解特例（被 `Alt 1` 覆盖），在 `EXP-0004` 中不再排在 `B0`/`B2` 之前测试。

---

## 3. 核心机制一：`Alt 1` Dual-Stream 等变 MPNN 与双向 $D_q$ 4-Point Trispectrum（`W1` / `W2` / `W4`）

### 3.1 为什么有效模式必须严格满足 $0\Delta$ 平移不变性（避免 $2\Delta$ 陷阱）

给定归一化到 $[0, 1]$ 的二维实掩码 $M \in \mathbb{R}^{B \times H \times W}$，采用分辨率无关的傅里叶级数约定 $A(k) = \frac{1}{HW}\operatorname{fftshift}\!\big(\mathcal{F}[M]\!(k)\big)$。活跃频率节点 $F_k$ 严格限定在 Nyquist 开盒内部的圆形瞳孔盘：

$$
\mathcal{K}_{\mathrm{pupil}} = \left\{k = (k_y, k_x) \in \mathbb{Z}^2 : \lVert k \rVert_2 = \sqrt{k_y^2 + k_x^2} \le K_{\mathrm{cut}}\right\}
$$

默认在 $128 \times 128$ 分辨率取 $K_{\mathrm{cut}} = 16$，在 $256 \times 256$ 分辨率取 $K_{\mathrm{cut}} = 24$，确保活跃频率永不触碰 Nyquist 边界。每个节点仅使用归一化绝对频率坐标 $\widetilde{k} = (k_x / K_{\mathrm{cut}},\, k_y / K_{\mathrm{cut}}) \in [-1, 1]^2$。

当掩码发生空间平移 $M'(x) = M(x - \Delta)$ 时，频谱与确定性 Known Pair Product $p_{k,l} = A(k)A^*(l)$ 按如下规律变换：

$$
A'(k) = e^{-i 2\pi k \cdot \Delta} A(k), \qquad p'_{k,l} = e^{-i 2\pi q \cdot \Delta} p_{k,l} \quad (q = k - l)
$$

关键洞察在于：**确定性乘积 $p_{k,l}$ 已经携带了空间光强平移所需的 $100\%$ 相位斜坡（$1\Delta$）。** 因此，只要边集合平移不变（$\mathcal{P}(M') = \mathcal{P}(M)$）且预测出的有效模式严格满足 **$0\Delta$ 平移不变性** $\mathbf{b}(k; M') = \mathbf{b}(k; M)$（允许相差一个与 $k$ 无关的全局酉矩阵 $U(\Delta) \in U(R)$），渲染出的空间光强就精确满足 **$1\Delta$ 平移等变性** $I'(x) = I(x - \Delta)$。反之，若误将有效模式做成 $e^{-i 2\pi k \cdot \Delta}$ 等变，渲染光强将叠加两次相位斜坡而掉入 **$2\Delta$ 双倍平移陷阱**（$I'(x) = I(x - 2\Delta)$）。

与此同时，`NA-0011` 指出了两类隐蔽的相位表达失效：
- **平坦联络全纯坍缩（Flat-Connection Holonomy Collapse，Lemma 1）：** 若仅用归一化 $p_{k,l} / (\lvert p_{k,l} \rvert + \epsilon)$ 去搬运 $z_l^{\mathrm{eq},(0)} \propto A(l)$，每一跳都会恒等消去 $\arg A(l)$（$A^*(l)A(l) = \lvert A(l) \rvert^2 \in \mathbb{R}_{\ge 0}$），导致环路全纯退化，网络对逐频相对相位打乱完全失明。
- **三点双谱失效（3-Point Bispectrum Failure，Lemma 2）：** 三点双谱 $B_{k,l} = A(k)A^*(l)A^*(q)$ 在全局相位旋转 $A \mapsto e^{i\phi_0}A$ 下不保持不变（在实极性反转 $M \mapsto -M$ 下翻转符号，而物理光强对此严格不变），并且只要 $A(q) = 0$（如奇次谐波掩码）即恒等于零。

### 3.2 固定对称多尺度稀疏模板 $\mathcal{P}$（化解 `W4`）

为消除掩码依赖的选边拓扑及直流枢纽 $F_0$ 过挤压，$\mathcal{P}$ 由固定、平移不变、转置对称的多尺度差频偏移集合 $\mathcal{Q}_{\mathrm{stencil}}$（满足 $q \in \mathcal{Q}_{\mathrm{stencil}} \iff -q \in \mathcal{Q}_{\mathrm{stencil}}$，默认涵盖 $(\pm 1, 0), (0, \pm 1), (\pm 1, \pm 1), (\pm 2, 0), (0, \pm 2), (\pm 2, \pm 2), (\pm 4, 0), (0, \pm 4), (\pm 4, \pm 4), (\pm 8, 0), (0, \pm 8)$）生成：

$$
\mathcal{P} = \left\{(k, l) \in \mathcal{K}_{\mathrm{pupil}} \times \mathcal{K}_{\mathrm{pupil}} : k \neq l,\; q = k - l \in \mathcal{Q}_{\mathrm{stencil}}\right\}
$$

该模板同时保证 $\mathcal{P}(M') = \mathcal{P}(M)$、精确转置对称 $(k,l) \in \mathcal{P} \iff (l,k) \in \mathcal{P}$、较高的单 $D_q$ 重数（支撑 4-point trispectrum 相位闭合）以及均匀的多尺度连通性，并通过 $C_2^{\mathrm{full}}$、去直流可达率 $C_2^{\setminus\{0\}}$ 与频谱能量加权覆盖率 $C_2^{\mathrm{energy}}$ 进行拓扑诊断。

### 3.3 两轮（$T = 2$）五步 `Alt 1` Dual-Stream 消息传递

每个频率节点 $F_k$ 并行维护两路表示：严格 $0\Delta$ 平移与全局相位不变的实流 $h_k^{\mathrm{inv},(t)} \in \mathbb{R}^{d_{\mathrm{inv}}}$，以及 $e^{-i 2\pi k \cdot \Delta}$ 等变复流 $z_k^{\mathrm{eq},(t)} \in \mathbb{C}^{d_{\mathrm{eq}}}$；每个差频节点 $D_q$ 维护活跃的 $e^{-i 2\pi q \cdot \Delta}$ 等变复状态 $d_q^{\mathrm{eq},(t)} \in \mathbb{C}^{d_q}$。全程引入数值稳定项 $\epsilon = 10^{-8}$：

1. **双流初始化（$t = 0$）：** 实流由 $(\lvert A(k) \rvert,\, \log(\lvert A(k) \rvert + \epsilon),\, \widetilde{k}_x,\, \widetilde{k}_y)$ 经 MLP 映射得到；等变复流初始化为 $z_k^{\mathrm{eq},(0)} = A(k)\,\mathbf{u}_\theta(\widetilde{k}_x, \widetilde{k}_y)$。
2. **双向 $P_{k',l'} \to D_q \to P_{k,l}$ 4-point trispectrum contraction：** 每个差频节点 $D_q$ 用严格不变权重 $\omega_{k',l'}^{\mathrm{inv},(t)}$ 汇聚所有满足 $k' - l' = q$ 的入射对 $P_{k',l'}$，再分发回共享同一 $q = k - l$ 的配对节点 $P_{k,l}$ 并与共轭归一化配对积收缩：

$$
d_q^{\mathrm{eq},(t)} = \sum_{P_{k',l'} \to D_q} \omega_{k',l'}^{\mathrm{inv},(t)}\,p_{k',l'}, \qquad \tau_{k,l}^{(t)} = \frac{p_{k,l}^*}{\lvert p_{k,l} \rvert + \epsilon}\,d_q^{\mathrm{eq},(t)} = \sum_{P_{k',l'} \to D_q} \omega_{k',l'}^{\mathrm{inv},(t)}\,\frac{p_{k,l}^*\,p_{k',l'}}{\lvert p_{k,l} \rvert + \epsilon}
$$

这一收缩一步同时满足四项关键性质：
- **精确 $0\Delta$ 平移不变：** $p_{k,l}^{\prime\,*} d_q^{\prime\,\mathrm{eq},(t)}$ 中 $e^{+i 2\pi q \cdot \Delta}$ 与 $e^{-i 2\pi q \cdot \Delta}$ 精确抵消；
- **精确全局相位与极性不变：** 每一项 $p_{k,l}^* p_{k',l'} = A^*(k)A(l)A(k')A^*(l')$ 含两个 $A$ 与两个 $A^*$，在 $A \mapsto e^{i\phi_0}A$ 与 $M \mapsto -M$ 下严格不变；
- **在 $A(q) = 0$ 时仍保持非零相对相位灵敏度：** 仅依赖共享差频 $q$ 的不同配对 $(k,l)$ 与 $(k',l')$，不直接依赖 $A(q)$；
- **绕开 $F_0$ 星型瓶颈的 $O(\lvert\mathcal{P}\rvert d_q)$ 快捷路径（`W4`）：** 在不增加任何图边类型的情况下把原本被动的 $D_q$ 节点转化为跨频全局相位闭合枢纽。

3. **有向 $\pm q$ 边描述子（`W2` 方向修正）：** 针对成对存在的有向边 $(k, l)$ 与 $(l, k)$，分别构造指向目标节点的不变边描述子 $e_{k \leftarrow l}^{\mathrm{inv},(t)}$（含 $\tau_{k,l}^{(t)}$ 与 $+\widetilde{q}$）和 $e_{l \leftarrow k}^{\mathrm{inv},(t)}$（含 $\tau_{l,k}^{(t)} = \frac{p_{k,l}}{\lvert p_{k,l} \rvert + \epsilon} d_{-q}^{\mathrm{eq},(t)}$ 与 $-\widetilde{q}$），显式区分 $+q$ 与 $-q$ 方向。
4. **并行不变/等变聚合与残差更新：**
   - **不变实流（`Guarded PNA`）：** 在 `sum`、`mean`、带保护项的 `std`（$\sqrt{\max(\operatorname{Var}, 10^{-12})}$）、零度数掩蔽 `max` 与平移不变动态 GATv2 风格 `attn` 五路聚合之上，施加三路受保护对数度数缩放器 $s(d_k) \in \{1,\, \log(d_k+1)/\delta,\, \delta/(\log(d_k+1)+\epsilon)\}$ 并拼接归一化度数 $d_k / N$，消除 `W2` 邻居基数与能量盲区。
   - **等变复流（相位搬运 + 光滑 `soft-modulus` + 无偏置 $W_{\mathbb{C}}$）：** 先计算搬运与不变复权重调制 $v_{k \leftarrow l}^{(t)} = \frac{p_{k,l}}{\lvert p_{k,l} \rvert + \epsilon} z_l^{\mathrm{eq},(t)}$、$w_{k \leftarrow l}^{(t)} = \psi_{k \leftarrow l}^{\mathrm{inv},(t)} \odot v_{k \leftarrow l}^{(t)}$，随后通过严格 $U(1)$ 等变三分支（未归一化复 `sum`、平移不变动态 `attn` 与光滑 `soft-modulus` 池化）聚合为 $m_k^{\mathrm{eq}} \in \mathbb{C}^{3 d_{\mathrm{eq}}}$，其中 `soft-modulus` 按通道定义权重：

$$
\beta_{k \leftarrow l, c} = \frac{\exp\!\big(\lvert v_{k \leftarrow l, c}^{(t)} \rvert / \tau\big)}{\sum_{l' \in \mathcal{N}(k)} \exp\!\big(\lvert v_{k \leftarrow l', c}^{(t)} \rvert / \tau\big)}, \qquad m_{k, c}^{\mathrm{softmod}} = \sum_{l \in \mathcal{N}(k)} \beta_{k \leftarrow l, c}\,w_{k \leftarrow l, c}^{(t)}
$$

   显式弃用硬 `modulus-argmax`，因为实掩码共轭对称（$\lvert A(-l) \rvert = \lvert A(l) \rvert$）必然制造模长平局，1-ULP 浮点舍入在旋转下会诱发 $O(1)$ 不连续跳变。残差更新使用**严格无偏置（`bias=False`）的复线性变换 $W_{\mathbb{C}}$** 与不变幅值门控：

$$
z_k^{\mathrm{eq},(t+1)} = z_k^{\mathrm{eq},(t)} + g_\theta\!\big(h_k^{\mathrm{inv},(t+1)},\; \lvert m_k^{\mathrm{eq}} \rvert\big) \odot \big(W_{\mathbb{C}}\,m_k^{\mathrm{eq}}\big)
$$

   复流中**严禁**添加复偏置 $+b_{\mathbb{C}}$ 或对原始 $[\operatorname{Re}, \operatorname{Im}]$ 施加 ReLU/逐分量 max，否则会立即破坏 $e^{-i 2\pi k \cdot \Delta}$ 等变性、全局相位等变性与 $U(1)$ 相位一致性。

5. **末端 $0\Delta$ 收缩与共享 Mode Head $G_\theta$（$t = T = 2$）：**

$$
u_k^{(T)} = \frac{A^*(k)}{\lvert A(k) \rvert + \epsilon}\,z_k^{\mathrm{eq},(T)} \in \mathbb{C}^{d_{\mathrm{eq}}}, \qquad \mathbf{b}(k; M) = G_\theta\!\left(h_k^{\mathrm{inv},(T)},\; \operatorname{Re}u_k^{(T)},\; \operatorname{Im}u_k^{(T)},\; g_M^{\mathrm{inv}}\right) \in \mathbb{C}^{R}
$$

在 $u_k^{(T)}$ 收缩中，空间平移相位 $e^{+i 2\pi k \cdot \Delta} e^{-i 2\pi k \cdot \Delta} = 1$ 与全局相位 $e^{-i\phi_0} e^{+i\phi_0} = 1$ 均精确抵消（依赖 $z_k^{\mathrm{eq},(0)} \propto A(k)$ 且 $W_{\mathbb{C}}$ 无偏置）。共享 Mode Head $G_\theta$ 仅接收严格 $0\Delta$ 且全局相位不变的特征，输出 $R$ 个复有效模式 $b_r(k; M)$（瞳孔盘外恒为 $0$）。

---

## 4. 核心机制二：解耦式 `Alt 4` `SOCS-FFT` 物理渲染器（`W3` / `W6`）

有效模式 $\mathbf{b}(k; M) \in \mathbb{C}^R$（`EXP-0004` 默认 $R = 12$）诱导的秩-$R$ Hermitian 半正定双线性核为 $K_{\mathrm{eff}}(k, l; M) = \sum_{r=1}^{R} b_r(k; M)\,b_r^*(l; M)$。

- **为什么不能在渲染端按稀疏集合 $\mathcal{P}$ 求和（`W3`）：** 截断渲染求和等价于对有效核施加二值 Hadamard 掩码 $M_{\mathcal{P}} \odot K_{\mathrm{eff}}$，它不再保证半正定（1D $N = 4$ 秩-$1$ 核反例即可产生负光强 $I_{\mathcal{P}}(2) = -0.25 < 0$），并引入 $O(\lvert\mathcal{P}\rvert R)$ 截断偏差。
- **为什么必须做 $2\times$ 频率零填充（`W6`）：** 干涉差频 $q = k - l$ 使光强谱支持半径翻倍至 $q_{\max} = 2 K_{\mathrm{cut}}$，不补零的循环离散网格会产生频谱卷绕混叠。

`METHOD-0003` 因此将**稀疏图消息传递（$\mathcal{P}$）与精确全配对 `Alt 4` `SOCS-FFT` 渲染完全解耦**，严格执行四步光学顺序：

1. **频域逐点调制：** 在 $\mathcal{K}_{\mathrm{pupil}}$ 上计算 $\psi_r(k) = b_r(k; M)\,A(k)$（$r = 1, \dots, R$）；
2. **$2\times$ 中心频率零填充：** 将 $\psi_r(k)$ 散布至中心对齐的 $2H \times 2W$ 零填充频谱网格 $\psi_{r,\mathrm{pad}}$；
3. **2D `IFFT` 得空间复光场：** 按 `norm="forward"` 执行 `ifft2(ifftshift(psi_pad))`（匹配前向 $\frac{1}{HW}$ 傅里叶级数约定，确保 `pad_factor=2` 与 `pad_factor=1` 振幅严格一致）；
4. **空间模方求和与回采：** 计算非负光强并按 `[::2, ::2]` 抽样回原始 $H \times W$ 网格：

$$
E_r(x) = \mathcal{F}_{\mathrm{fwd}}^{-1}\!\left[\operatorname{ifftshift}\!\big(\psi_{r,\mathrm{pad}}\big)\right]\!(x), \qquad I_{\mathrm{pad}}(x) = \sum_{r=1}^{R} \lvert E_r(x) \rvert^2 \ge 0, \qquad I(x) = I_{\mathrm{pad}}[::2,\,::2]
$$

**硬性光学运算顺序：** 必须严格遵循“频域乘法 $\psi_r = b_r \odot A$ $\to$ 2D `IFFT` 到空间复场 $E_r(x)$ $\to$ 空间 $\lvert \cdot \rvert^2$ 并对 $r = 1, \dots, R$ 求和”。**绝不可**在 `IFFT` 之前取 $\lvert \cdot \rvert^2$（由 Wiener–Khinchin 定理，那样算的是空间自相关，会彻底抹除光学干涉相位）。

该渲染器以 $O(R\,HW \log(HW))$ 时间与 $O(R\,HW)$ 显存代数保证输出严格实值、Hermitian 一致、全局非负 $I(x) \ge 0$ 且无 $2\times$ 带宽卷绕混叠；训练仅用最终图像损失经 `float32`/`complex64` Wirtinger 微分端到端反向传播（禁用复数 `fp16` AMP），推理为单次前向无外部后处理。

---

## 5. 核心机制三：平移不变 `G2`（Encoder $\beta$）全频谱旁路与 `L0` / `G1` / `G2` 对照（`NA-0012`）

针对 2026-10-14 遗留的全频谱全局编码问题（`NA-0012`），`METHOD-0003` 确定全局上下文**严格按单张掩码独立计算**（绝不跨 mini-batch 混合）且仅作为拼接进 $G_\theta$ 的**旁路输入（side-channel）**，不修改 $(F_k, P_{k,l}, D_q)$ 拓扑：

- **显式否决平移变体的 Encoder $\alpha$：** 若将原始复频谱 $[\operatorname{Re}A(j), \operatorname{Im}A(j), \widetilde{j}_x, \widetilde{j}_y]$ 直接送入实数 2D CNN 或全局池化，空间平移 $M(x - \Delta)$ 使各频率按不同斜坡 $e^{-i 2\pi j \cdot \Delta}$ 旋转，导致实数卷积与池化输出随平移任意漂移，直接破坏有效模式的 $0\Delta$ 不变性。
- **采纳平移不变 `G2`（Encoder $\beta$）：** 在完整 $H \times W$ 频谱网格上提取 5 通道严格 $0\Delta$ 平移且全局相位不变特征：

$$
X_{\mathrm{spec}}^{\mathrm{inv}}(j) = \left[\lvert A(j) \rvert,\; \log(\lvert A(j) \rvert + \epsilon),\; \lvert A(j) \rvert^2,\; \widetilde{j}_x,\; \widetilde{j}_y\right] \in \mathbb{R}^{5}
$$

经轻量步长 2D 频谱 CNN（GroupNorm + SiLU）、全局空间 `mean`/`max` 池化与 MLP 生成 $g_M^{\mathrm{spectrum,inv}} \in \mathbb{R}^{d_g}$。

| 旁路方案 | 输入范围与构造 | 平移/全局相位不变性 | 在 `EXP-0004` 中的对照作用 |
|---|---|---|---|
| `L0`（`C2-L0`） | 无全局旁路，仅使用局部 $h_k^{\mathrm{inv},(T)}$ 与 $u_k^{(T)}$ | 严格 $0\Delta$ 与全局相位不变 | 检验纯两轮 `Alt 1` + $D_q$ 相对 `B2` 的增益，并作为全局上下文基准 |
| `G1`（`C2-G1`） | 对活跃瞳孔节点的不变汇总 $(h_j^{\mathrm{inv},(T)}, \operatorname{Re}u_j^{(T)}, \operatorname{Im}u_j^{(T)})$ 做度数加权 `mean`/`max`/`sum` 读出 | 严格 $0\Delta$ 与全局相位不变 | 区分“瞳孔内图级全局池化”与“全频谱编码”的差异 |
| `G2`（`C2-G2`，Encoder $\beta$） | 完整 $H \times W$ 频谱 5 通道不变特征 $X_{\mathrm{spec}}^{\mathrm{inv}}(j)$ + 轻量 2D 频谱 CNN | 严格 $0\Delta$ 与全局相位不变 | **主候选组合**；捕获瞳孔外高阶衍射分布与全局频谱密度 |

哪一层上下文在真实数据上最具性价比，仍须由 `EXP-0004` 实证裁定，当前并无性能胜出结论。

---

## 6. `W5` 固定光学检验（强制 `B0` 基线）与条件 `resist` 非线性探针

在固定光学条件的薄掩码 Hopkins 成像中，物理 `TCC` 与掩码 $M$ 无关（`W5`）。Mask-conditioned 有效模式 $b_r(k; M)$ 只有在存在掩码相关非线性（如厚掩码 `M3D` 效应、光刻胶/晶圆非线性或可变光学参数 $\alpha$）时，才在物理机理上必要。此外，由于 $\mathbf{b}(k; M) \mapsto U(M)\mathbf{b}(k; M)$（任意酉矩阵 $U(M) \in U(R)$）不改变 $K_{\mathrm{eff}}(k, l; M)$，单个有效模式通道不可辨识，禁止按通道比对真值模式，而必须评估渲染图像（`MSE`、`NMSE`、`SSIM`）、边缘/轮廓误差及差频谱误差 $E(q)$。

为此，`METHOD-0003` 与 `EXP-0004` 强制建立受控模型对照阶梯：

- **`B0`（`StaticSOCSBaseline`，强制 `W5` 基线）：** 可学习的 mask-independent 静态有效模式 $b_r(k) \in \mathbb{C}^{N \times R}$ + `Alt 4` `SOCS-FFT`。只有当 `C2-G2` 在留出家族测试集上显著优于 `B0`（预设相对 test `NMSE` 下降 $\ge 10\%$），掩码条件化才获得实证支持。
- **`B2`（`NaiveAttnMaxFDGNN`）：** 故意保留原始 $[\operatorname{Re}, \operatorname{Im}]$ + softmax `attn` + 分量 `max` 的受控 `W1`/`W2` 消融基线。
- **`C2-L0` / `C2-G1` / `C2-G2`：** 依次隔离 `Alt 1`、`G1` 与 `G2` 的贡献。
- **`DirectCNN`（`DirectCNNBaseline`）：** 参数量可比的紧凑 4-block 残差空间 CNN/UNet-lite 纯数据驱动代理对照。
- **`W3` `SparsePairRenderer` 诊断：** 在完全相同的学得 $b_r(k; M)$ 上量化稀疏渲染相对 `Alt 4` `SOCS-FFT` 的截断误差与负光强发生率。

**条件 `W5` `resist` 非线性探针（`EXP-0004` Gate 2）：** 如果在单一隐含光学条件的 `litho` 通道上 `B0` 已接近上限（如 `B0` test `NMSE` $< 1\%$ 或 `C2-G2` 相对收益 $< 5\%$），则启动 Gate 2 检验非线性更强的 `resist` 通道，并**同时对比**：
1. 纯 `SOCS-FFT`（`resist_sigmoid_head=False`）；
2. `SOCS-FFT` + 严格平移等变的 2-标量点态 sigmoid 校准 $\hat{I}_{\mathrm{resist}}(x) = \sigma(a\,I_{\mathrm{SOCS}}(x) + c)$（`resist_sigmoid_head=True`）。

该双头设计用于区分 mask-conditioned `C2-G2` 相对 `B0` 的优势究竟来自捕获非局部掩码相关非线性，还是仅仅弥补单调点态阈值映射。

---

## 7. `DATA-0001`（`MetalSet`）几何族审计与 `EXP-0004` 真实数据验证计划（Draft）

### 7.1 `DATA-0001` 几何感知 $D_4$ + 平移规范家族审计

2026-12-15 对外部 `MetalSet` 目录的只读审计（`scripts/audit_metalset.py`）确立了 `EXP-0004` 的数据防泄漏边界：

- **精确四通道匹配交集：** 目录含 `pixelILT` $16{,}472$、`litho` $16{,}423$、`resist` $16{,}422$、`printed` $16{,}422$ 张 PNG，四通道精确交集为 **$16{,}422$** 组（剔除 $50$ 个不完整样本：$49$ 个仅含 `pixelILT` 与 $1$ 个缺失 `resist`/`printed` 的 `cell10448`）。
- **规避 $22.35\%$ 重复与对称性泄漏陷阱：** 全部 $16{,}422$ 个样本文件名均为无家族分隔符的扁平序号 `cell<integer>`（`cell0`–`cell16753`），且 `.glp` 头部均为占位信息（`CNAME Temp_Top`、`LEVEL M1`），因此**按文件名随机划分会造成严重数据泄漏**。对全部 `.glp` 多边形几何实施 $D_4$ 二面体群（$8$ 种旋转/镜像）+ 2D 平移规范化哈希审计后发现：仅 $14{,}293$ 个精确唯一 `.glp` 布局（$1{,}185$ 组精确重复覆盖 $3{,}314$ 样本，占 $20.18\%$），再合并 $222$ 组纯平移/$D_4$ 对称副本（$1{,}015$ 样本，例如 `cell46` 与 `cell51` 仅差 $\Delta x = -100$）后，收敛为 **$13{,}983$ 个规范版图家族**（$1{,}232$ 个多成员家族覆盖 $3{,}671$ 个样本，占 **$22.35\%$**，最大族含 $63$ 个样本）。
- **零跨集家族泄漏清单冻结：** 按 `family_id` 整体不可分割地以 $80\% / 10\% / 10\%$（`seed=42`）划分全量集（`full_train` $13{,}138$ / `full_val` $1{,}642$ / `full_test` $1{,}642$），再从各全量分区中每族至多抽取 $1$ 个代表构建 Pilot 子集（`pilot_train` $1{,}000$ / `pilot_val` $200$ / `pilot_test` $200$），全部以可移植正斜杠相对路径与 SHA-256 哈希冻结于 `06_Experiments/EXP-0004/manifests/`，并经自动断言确认 `cross_split_family_overlap == 0`、`cross_split_stem_overlap == 0`。
- **抽样通道特征与 `EV-0007` 认知限制：** $100$ 组抽样（$400$ 张 $2048 \times 2048$ 单通道 `uint8` PNG，零损坏）确认 `pixelILT` 与 `printed` 严格二值（$\{0, 255\}$）；`litho` 呈连续灰度（抽样 $[0, 130]$，历史全量审计 $[0, 149]$，$45.69\%$ 中间灰度）；`resist` 覆盖全部 $256$ 灰阶（$12.61\%$ 中间灰度）并在 $100 / 100$ 样本上与二值 `printed` 显著区分（平均绝对差 $1.7848$ 灰阶）。但依据仍处 `unverified` 状态的 `EV-0007`，`DATA-0001` **缺失光学与工艺条件参数 $\alpha$**，且本地 PNG 的物理单位与确切仿真器版本未核验，故 `litho` 与 `resist` 仅按“未核验连续灰度代理目标”使用，不得外推至跨 $\alpha$ 泛化或 $2\text{–}3\,\mathrm{nm}$ 物理校准结论。

### 7.2 `EXP-0004` 三道有序验证门与三层算力策略（Draft，待审批）

1. **Gate 0（Phase B — 物理、对称性与软件管线验证，非正式训练）：** 校验 `C2-G2` 的 $0\Delta$ 模式不变与 $1\Delta$ 光强平移等变（误差 $< 10^{-5}$，同时确认 `B2` 违背 $> 10^{-2}$）、全局相位与极性反转不变（$< 10^{-5}$）、奇次谐波与等幅值相位打乱反全纯灵敏度（$> 10^{-4}$）、`Alt 4` 实值非负与 `W3` $N = 4$ 负光强反例、边界保护与非零有限 Wirtinger 梯度，以及 $2$ 样本真实 `MetalSet` dry run。
2. **Gate 1（Phase C — 主 `litho` 验证，需计划审批）：** 在 $128 \times 128$ Pilot 清单（$K_{\mathrm{cut}} = 16, R = 12, T = 2$）上对比 `B0`、`B2`、`C2-L0`、`C2-G2`、`DirectCNN`（及可选 `C2-G1` 与 `W3` 稀疏渲染诊断），含平移测试与审阅后的条件 $256 \times 256$（$K_{\mathrm{cut}} = 24$）扩展。
3. **Gate 2（Phase C — 条件 `W5` `resist` 非线性探针，需计划审批）：** 在 `resist` 通道上对比 `B0`、`C2-G2` 与 `DirectCNN` 的纯 `SOCS-FFT` 及 2-标量平移等变 sigmoid 校准两种配置。
4. **三层算力升级策略：** Tier 1 本地 RTX 4060（$8\,\mathrm{GB}$ VRAM，目标峰值 $\le 6.5\,\mathrm{GB}$，单模型上限 $45\,\mathrm{min}$ / $50$ epochs）$\to$ Tier 2 Google Colab GPU（全量 Gate 1/2 扫参及 $256 \times 256$ Pilot）$\to$ Tier 3 导师 Linux GPU 服务器（多种子复现与全量划分）。若 `C2-G2` 在 `litho` 与 `resist` 均无法以预设幅度战胜 `B0`，将如实记录阴性结果并回退至 `B0`、`DirectCNN`、其他候选方法或规划获取 `M3D`/可变 $\alpha$ 数据，绝不事后调参改写阈值。

### 7.3 `EXP-0004` 实证结果摘要（2026-12-17，Tier 2 Colab Pro `NVIDIA L4`，`seed=42`）

**客观观测（摘自 `06_Experiments/EXP-0004/Result.md`，严格区分于解释）：**

- **Gate 0（物理/对称性与管线校验）：** $13/13$ 单元测试在本机与 Colab L4 CUDA 上全量通过（退出码 $0$）。
- **Gate 1（`litho` 空间像代理，$128 \times 128$，$200$ 组未见规范家族）：**
  - 主候选 **`c2_g2`**（$347.5\mathrm{K}$ 参数）：测试 `NMSE` $= 0.0129\% \pm 0.0034\%$、`SSIM` $= 0.99890$、`Contour IoU` $= 99.17\%$、频谱误差 $0.01128$、推理延迟 $3.77\,\mathrm{ms/img}$、训练峰值显存 $2{,}083\,\mathrm{MiB}$。相对静态基线 **`b0`**（$0.0154\%$）降低 **$-16.17\%$**（跨过预注册 $\ge 10\%$ 阈值）；相对无全局旁路的 **`c2_l0`**（$0.0168\%$）降低 **$-23.03\%$**（方差降低 $-40.0\%$，实证 `G2` 价值）；相对同参数量纯空间基线 **`direct_cnn`**（$362.3\mathrm{K}$ 参数，$0.2321\%$ `NMSE`、$94.88\%$ IoU）**`NMSE` 低 $18.0\times$、`MSE` 低 $19.0\times$**。
  - 对称性与物理约束实测：`c2_g2` 保持 $1.41 \times 10^{-7}$ 平移等变误差（`(5,-7)` 平移测试集 $0.000\%$ 退化）、$1.22 \times 10^{-7}$ 全局相位误差与 $0.00\%$ 负光强；同一批学得模态输入 `SparsePairRenderer` 产生 **$31.12\%$ 非法负光强**（`W3` 实证）。对称性破缺基线 **`b2`** 未平移 `NMSE` 略低（$0.0103\%$），但平移后恶化 $+15.6\%$（$0.0119\%$，`ShiftErr` $= 5.99 \times 10^{-3}$，`PhaseErr` $= 10.24\%$）。
- **Gate 2（条件 `W5` `resist` 非线性探针，$128 \times 128$，$200$ 组未见家族）：**
  - 纯 `SOCS-FFT` 下，静态 **`b0`** 退化至 $25.22\%$ `NMSE` / $0.4279$ `SSIM` / $72.80\%$ IoU，而 **`c2_g2`** 将 `NMSE` 压低 **$-74.01\%$** 至 **$6.56\%$**、`SSIM` 提升至 **$0.7992$**、`Contour IoU` 提升至 **$86.32\%$**，同时维持 $2.26 \times 10^{-7}$ 平移等变与 $0.00\%$ 负光强（对比稀疏渲染器 $36.98\%$ 负像素 / $73.89\%$ `NMSE` 失真）。
  - 加入 2-标量 `ResistSigmoidHead` 后，`c2_g2` 轮廓精度进一步升至 **$90.59\%$ IoU**（`Sobel L1` $0.0303$，较 `b0_sigmoid` 降 $-42.63\%$ `NMSE`），但 2-标量偏置在 $50$ 轮 `lr=1e-3` 下收敛过慢，留下 $0.0547$ 暗背景底噪，推高了全局 `NMSE`（$22.13\%$）。
  - 纯空间基线 **`direct_cnn`** 在 `resist` 像素精度上明显领先（$0.4636\%$ `NMSE`、$0.9915$ `SSIM`、$94.88\%$ IoU），代价是 $3.95\%$ 平移误差（平移后 `NMSE` 退化 $+9.1\%$）与 $100\%$ 极性翻转误差。

**解释与阶段分化结论（非事实本身，待多种子核验）：** `EXP-0004` 清晰揭示了前向光刻代理的**物理阶段分化**：在双线性部分相干主导的**空间像（`litho`）阶段**，`Alt 1 + G2 + Alt 4 SOCS-FFT` 兼具绝对精度优势（较 `DirectCNN` 低 $18\times$ 误差）与机器精度对称/非负保证；而在强阈值非线性的**光刻胶（`resist`）阶段**，尽管掩膜条件化较静态 `B0` 带来 $-74\%$ 降幅，受限于 $2 K_{\mathrm{cut}}$ 二次带限以及缓慢收敛的 2-标量 sigmoid 偏置，纯二次 `SOCS-FFT` 尚不足以单靠自身追平空间 CNN 的阶跃锐边。这为后续在 `FD-GNN` 空间像输出后接入严格平移等变的非线性光刻胶读出层、或转向厚掩膜 `M3D` / 可变 $\alpha$ 光学数据提供了明确实验依据。

---

## 8. 相关文献与 Wiki 概念导航

- **基础图网络背景（均未完成全文 Human Audit，无本地 PDF，无 Verified Evidence）：**
  - [[neural-message-passing-for-quantum-chemistry|Neural Message Passing for Quantum Chemistry]]（`SRC-0016`）：Message Passing 通用框架背景，不直接构成光刻实证结论。
  - [[how-powerful-are-graph-neural-networks|How Powerful are Graph Neural Networks?]]（`SRC-0017`）：聚合表达力与多集合区分能力背景，为 `W2` 诊断与 `Guarded PNA` 提供理论语境。
  - [[deep-sets|Deep Sets]]（`SRC-0018`）：置换不变集合聚合理论背景，对照分析节点邻居与全局只读聚合。
- **项目核心概念对照：**
  - 任务边界与总体合成：[[overview|Overview]]、[[Forward Computational Lithography Simulation]]；
  - 物理知识嵌入 vs. 输出端物理校正对比：[[Physics Knowledge Integration]]、[[Neural Representation Learning]]、[[Output-level Physical Correction]]、[[Physics-defined Solution Space Projection]]、[[Projection-based Knowledge Distillation]]。

---

## 9. 治理溯源（非可点击引用）

本笔记由以下规范记录派生，所有权威状态与实验授权以规范层为准（不通过 Wiki 链接或突出度提升任何科学断言的权威）：

- 方法设计规范：`05_Method_Design/METHOD-0003_Mask_Conditioned_Effective_Mode_FD_GNN.md`（`METHOD-0003`，`method_state: tested`，`draft` / `candidate-method-only`）
- 实验计划、日志与结果：`06_Experiments/EXP-0004/Plan.md`（frozen `2026-12-16`）、`06_Experiments/EXP-0004/Run_Log.md`（`RUN-EXP-0004-000`–`010`）、`06_Experiments/EXP-0004/Result.md`（`EXP-0004`，`experiment_state: completed`）
- 数据集与家族审计：`02_Evidence/DATA-0001_MetalSet_PixelILT_Litho.md`（`DATA-0001`，`data_state: registered`，`split_state: exp0004-manifests-frozen`，`EV-0007` `unverified`）与 `06_Experiments/EXP-0004/manifests/manifest_audit.json`
- 项目状态与历史构想记录：`08_Project_Status/Current_State.md`、`08_Project_Status/FD_GNN_Effective_Mode_Progress_Review_2026-10-14.md`、`08_Project_Status/FD_GNN_Global_Context_Candidates_2026-10-14.md`
- 归档中文架构图（只读 PDF）：`docs/architecture_diagrams/fig1_end_to_end_pipeline_zh.pdf`、`docs/architecture_diagrams/fig2_dual_stream_mpnn_core_zh.pdf`、`docs/architecture_diagrams/fig3_gnn_topology_25nodes_zh.pdf`
