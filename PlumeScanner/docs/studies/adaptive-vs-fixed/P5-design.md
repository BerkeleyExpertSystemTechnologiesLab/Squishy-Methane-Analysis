# P5 每秒预期有用信息增益

`full_fov_info_gain_v1_candidate` 在共同的首次完整全扫之后，按每秒预期有用信息增益比较完整路径。P3 用已交付读数触发或维持聚焦，再用预测信号的上分位数选区域。P4 在 P3 选定聚焦路径后检查恢复预留。P5 在给路径排名前逐条检查预留，再用随观测更新的规划 belief 决定扫哪里，以及何时复扫。

P5 沿用 S0 的仪器、真值、带噪读数生成方式、首次全扫、60 s 时窗和 `J/T` 评价。P5 的 OU belief 专用于选路，在决策时只使用实际已交付的读数。共同的衰减高斯滤波器继续输出在线重建和 `J/T`。评价真值只进入模拟器和评价器。 [S0 声明](DECLARATION.md) · [S1 恢复预留](../../recovery-reserve.md)

## A. 让旧观测的影响衰减

规划状态沿用既有高斯 belief 的格点、初始均值 $\mu_0$ 与空间协方差 $P_0$，以及相同的束足迹观测模型。它以平稳 OU 动力学描述证据过时。设 $a=\exp(-\Delta t/\tau)$，则两次观测之间

$$\mu(t+\Delta t)=\mu_0+a\,[\mu(t)-\mu_0],\qquad P(t+\Delta t)=a^2P(t)+(1-a^2)P_0.$$

对观测后方差低于先验的格点，缺少新读数时，其方差单调恢复到先验。$\Delta t=0$ 保持均值和协方差。该动力学只描述规划 belief 的时间相关性，共同评分滤波器承担风致输运、扩散和源注入。默认 $\tau=6/\ln 2\approx8.656$ s，对应 S0 声明中的 6 s 均值衰减半衰期。

## B. 将观测分配给边界或高信号区域

给定当前规划后验第 $j$ 格的均值 $\mu_j$、标准差 $\sigma_j$ 和阈值 $\tau_c$，默认使用 `level_set`。$p_j$ 接近 $1/2$ 时，读数对判别超标边界最有价值。

$$p_j=\Pr(x_j>\tau_c\mid D_t)=\Phi(z_j),\qquad z_j=(\mu_j-\tau_c)/\sigma_j,\qquad w_j=p_j(1-p_j).$$

可选的 `signal_relevant` 权重沿用推导文档的期望正超额。等面积格点下，公共面积因子不影响排序。

$$w_j=\mathbb E[(x_j-\tau_c)_+\mid D_t]=(\mu_j-\tau_c)\Phi(z_j)+\sigma_j\phi(z_j).$$

在均匀边际先验下，所有格点权重相同，选路由覆盖、协方差和机械代价决定。读数若使一片区域的超标概率趋近 0 或 1，默认权重随之下降，阈值附近的未决区域权重相对提高。 [扫描推导，An interpretable measurement-value calculation](../../research/adaptive-beam-plume-formulation.md#an-interpretable-measurement-value-calculation)

### 完整候选路径与得分

参考扫描格点按列均分为八个连续条带，每条带的全高、上半和下半构成候选。候选还包括回原位后完整全扫。每条路径从实际收据所给的位置和最后曝光时钟开始，由 `compile_physical_scan` 编译。候选用完整的扫掠时长和移位时长计费，收据延迟 $L$ 另计入耗时。局部路径还受 12 s 上限及最少读数约束。

把第 $i$ 次编译曝光的足迹写成 $h_i$，校正后独立传感器噪声方差写成 $r$。每次曝光前按 OU 时间推进，然后顺序使用高斯条件更新。第 $i$ 步的预期协方差更新为

$$P_i^+=P_i^- - \frac{(P_i^-h_i)(P_i^-h_i)^\top}{h_i^\top P_i^- h_i+r}.$$

以路径 $a$ 的预计收据时间 $t_a$ 为目标，分别计算同一时刻有、无这条路径观测时的协方差 $P_a^+$ 与 $P_a^0$。使用同一目标时刻作差，可以把观测带来的下降和 OU 方差恢复区分开。序贯条件更新同时计入读数之间的冗余。路径权重按决策时的 belief 固定，下一次决策再更新。

$$G(a)=\sum_j w_j(t)\,[(P_a^0)_{jj}-(P_a^+)_{jj}],\qquad S(a)=\frac{G(a)}{t_a-t}.$$

### 恢复可行性

每个参与排名的候选都按 S1 的规则检查恢复余量。用候选终点、预计收据时刻及最后曝光的中点和积分时长编译从原位开始的完整恢复全扫。设候选和恢复的编译时长分别为 $d_a$ 和 $d_R$，剩余预算为 $B$，则排名要求

$$d_a+L+d_R+L+\texttt{reserve\_seconds}\le B.$$

没有可选路径时，可在剩余预算内执行带原因的终末 FULL，不再为它接续预留第二次 FULL。如果连这次全扫也无法完成，回退返回 NONE，剩余时窗仍进入 `J/T`。共同首次全扫和部分全扫的补扫使用原有状态机。 [S1 恢复预留](../../recovery-reserve.md#rule)

## C. 有限前瞻

`lookahead_depth=1` 直接最大化 $S(a)$。深度 2 或 3 先按 $S(a)$ 取前 $K$ 条合法路径，再用预测均值代替待观测值模拟执行，推进到预计收据时间。后续路径从该路径的终点、预计剩余预算及更新后的规划后验出发，继续按一步得分贪心选择。根路径按 $\sum_i G(a_i)/\sum_i (t_{a_i}-t_i)$ 排名。前 $K$ 条包含一步贪心路径，测试按相同 rollout 深度比较贪心续接序列。每次实际决策的墙钟耗时单独记录。

## 与文献的关系

- **信息价值。** P5 的固定权重方差下降是加权后验协方差迹的下降，接近 A-optimal design。Attia 等区分了目标后验的 A-optimal 迹准则和基于对数行列式的 D-optimal 期望信息增益。P5 的信息增益按方差下降定义。 [Attia、Alexanderian 与 Saibaba（2018），§§2.2、3.1](https://arxiv.org/html/1802.06517#S3.SS1)
- **Informative path planning。** Singh 等把观测价值与完整路径成本放在同一预算约束下，使用高斯过程和互信息。P5 比较同一扫描器可执行的列扫路径，以目标相关的方差下降排名。 [Singh、Krause、Guestrin 与 Kaiser（2009），§2](https://s.aaai.org/Papers/JAIR/Vol34/JAIR-3420.pdf#page=3)
- **Level-set 采集。** Gotovos 等按高斯过程置信区间对阈值上下进行分类，并把采样优先级分给分类模糊的点。P5 用超标指示量的后验方差 $p_j(1-p_j)$ 表示模糊度，再为完整扫描路径算价值。 [Gotovos、Casati、Hitz 与 Krause（2013），§§2–3](https://people.csail.mit.edu/alkisg/files/gotovos13active.pdf#page=2)
- **OU 时间衰减。** 规划动力学采用线性 OU 转移的指数衰减和向平稳协方差回归。空间先验协方差借用现有扫描模型。 [Särkkä 与 Solin（2019），第 6 章，例 6.2 和 6.9](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf#page=89)

## 局限

- 条带、半高区域和 FULL 是有界路径族。其他可执行几何可能有更高分。固定均值 rollout 也会忽略异常读数引起的下一步改道。
- 纯 OU 规划模型对所有区域使用同一时间尺度，没有显式建模风致羽流平移。默认阈值有合成模型单位，现场阈值和真实仪器耗时需要独立校准。
- 在各自的收据时刻比较方差下降速率会偏好较早交付的路径。路径价值是用于选路的代理目标，优劣仍由共同全 FoV 时窗的 `J/T` 比较。
- 密集协方差计算随规划格点、读数数目、候选数和前瞻深度增加。决策墙钟开销需要单独测量，部署前还要验证处理时间在实际扫描周期中的占比。
- P5 使用完整事件回放重现规划状态。旧版 READY 快照接口没有 P5 的 OU 状态适配。P5 阈值以哈希配置中的 `info_gain.concentration_threshold` 为准。

## 后续写入 DECLARATION 的内容

| 项目 | 当前候选默认值或绑定 |
| --- | --- |
| 策略 ID | `full_fov_info_gain_v1_candidate` |
| OU 时间尺度 $\tau$ | $6/\ln 2$ s，均值半衰期 6 s |
| 超标阈值 $\tau_c$ | 0.15 `synthetic_concentration_path` |
| 权重 | `level_set`，备选 `signal_relevant` |
| `lookahead_depth` | 1，可选 2 或 3 |
| 前 K 个根路径 | 5 |
| `reserve_seconds` | 5 s，沿用 S1 的完整恢复编译 |
| 路径族与局部上限 | 八个条带的全高及两半高，外加回原位 FULL。局部上限 12 s |
| 规划和评分 | 仅选路使用 OU，原估计器计算 `J/T`。运行配置序列化以上参数并记录哈希 |

## 组会英文表述

P5 ranks whole, executable scans by expected reduction in useful uncertainty per second of instrument time.

An Ornstein–Uhlenbeck planning belief lets old information expire, while threshold uncertainty directs scans toward ambiguous plume boundaries.

We keep the reconstruction filter, instrument, and evaluation horizon fixed so the paired comparison measures the effect of choosing different scans.
