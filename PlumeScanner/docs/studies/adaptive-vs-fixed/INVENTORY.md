# 自适应与固定扫描策略盘点

盘点基于 `shulun/source-activity-evidence-refresh` 的 `acd8d60161d4e53cc7a358b80daac151e9e93770`。下表记录代码接口及本轮适配决定。比较框架以 coarse-demo 的扫描格点、孔径和合成真值入口为参考，使用共同的列扫编译器和因果在线 `J/T`。各档速度及新的合成采集参数见 [实验声明](DECLARATION.md)。

| 仓库里的策略 | 原有 session / 运行入口 | 接入本轮的方式与决定 |
| --- | --- | --- |
| `full_fov_threshold_loop_v1_candidate` | `FullFovSession` / `run_full_fov`，`GaussianSignalBelief` | 直接支持仪器、真值和损失接口。原配方没有校准衰减。保留作架构参照，主比较使用 coarse-demo 的单高斯衰减配方。 |
| `full_fov_margin_loop_v2_candidate` | `CalibrationSession` / `CalibrationRunConfig`，`DecayGaussianBelief` | 直接支持。已有 `full_scan_only` 设置。P0 在 coarse-demo 的 `EvidenceGateSettings` 上显式开启它，沿用 P3 的估计器、FULL 几何和回原位成本。 |
| `evidence_gated_focus_loop_v3_candidate` | `EvidenceGatedSession` / `EvidenceGatedRunConfig` | 直接支持，作为 P3。完整启动后，依据实际抵达的读数开关 FOCUS，信号不足时回原位做完整 FULL。 |
| `static_corridor_segment_v2` | `SensingSessionV2`，`plan_scan_v2` / `run_sensing_v1(SensingRunConfigV2)` | P1。物理编译器兼容，原生会话的 belief、启动及计划消息与 `run_full_fov` 不同。只借用原规划函数，在共同启动和估计器之后执行预定走廊，保留定期监视及物理不可行时的回退。 |
| `mass90_segment_v2` | `SensingSessionV2`，`plan_scan_v2` / `run_sensing_v1(SensingRunConfigV2)` | P2。同样只适配规划入口和计划消息。保留在预算内寻找覆盖 90% 期望正信号质量的完整路径，以及未满足条件时的监视回退。 |
| `age_rescan_v1` | `SensingSessionV1`，`plan_scan_v1` / `run_sensing_v1` | S0 核验时的历史适配角色，按实际采样时刻排序并编译整列。 |
| `full_fov_recovery_reserve_v1_candidate` | `RecoveryReserveSession` / `RecoveryReserveRunConfig` | S1 起的 P4。在 P3 聚焦之外校验完整恢复路径所需时间。 |
| `mass90_column_v1`、`static_corridor_with_reacquisition_v1` | `SensingSessionV1` / `plan_scan_v1` | 物理路径可适配。保留历史基准，当前五组已覆盖质量目标和固定走廊，避免为相同作用加入另一套过期列回退规则。 |
| `threshold90_segment_v2`、`age_segment_v2` | `SensingSessionV2` / `plan_scan_v2` | 物理路径可适配。分别增加报告阈值与两轴分段监视，暂作已有备选。 |
| v2 策略配 persistent wind、`reconstruction_risk_segment_v4_candidate`、`upper_signal_threshold_segment_v5_candidate`、`mean_signal_threshold_segment_v5_ablation` | `SensingSessionV3`、`SensingSessionV4` / `SensingMotionSessionV4`、`SensingSessionV5` / `SensingMotionSessionV5` | 仪器和采样真值可共用。引入风混合或额外未来风险积分会改变估计器、规划预算或两者。独立做配方消融后再纳入。 |
| `full_fov_source_activity_loop_v1_candidate`、`full_fov_source_activity_loop_v2_forgetting_candidate` | `SourceActivitySession`、`SourceActivityForgettingSession` / `run_full_fov` | 运行接口兼容，内部是双模型 belief。保持可复用，主比较先固定单高斯衰减估计器以衡量路径分配。双模型的地图损失不能拿单分量积分替代。 |
| Fresh evidence / source activity refresh 适配器 | `EvidenceRefreshScanner`、`SourceActivityRefreshScanner` 及显式候选构造器 | 接受调用方给定的坐标、截止期及新鲜度。现有运行器没有对等的调用方与请求重放协议。先保留 API，待定义双方共享的请求过程再比较。 |
| `adaptive-predictive`、`static-source-corridor`、`last-observed-likelihood`、`zero-motion-posterior`、`constant-velocity` | `scan_policies.py` 的旧 `ScanPolicy` / `ScanBudget` 接口 | 工作于旧光栅预算和观测/预测消息，不直接返回记账后的顺序物理路径。需重新声明预算、时间戳与 acquisition 适配器，当前用已有物理版基线。 |

P0–P4 使用同一到达时间更新、全 FoV 启动、实际收据及共同评估终点。P1 和 P2 的原生算法在共享衰减 belief 上执行，历史报告继续对应各自的原生会话。P1 的走廊几何为预定规则。P2 和 P3 根据估计或读数决定聚焦，P4 进一步检查聚焦后的恢复预算。几何编译走 [`compile_physical_scan`](../../../src/plume_focus/physical_scan.py)，`compile_profile_scan` 包装它的结果。各次运行的策略角色、规则参数和会话身份都进入配置或可重放记录。

### 核对依据

- `git log -1 --format='%H %s'` 与 `git --no-optional-locks status --porcelain=v1 --branch` 核对固定基础与隔离状态。
- `rg -n` 和 `Get-Content` 核对 `full_fov_loop.py`、`full_fov_execution.py`、`calibrated_scanner.py`、`evidence_gated_loop.py`、`sensing_policy_v1.py`、`sensing_policy_v2.py` 与 `sensing_session*.py` 的构造器和兼容边界。
- `git show e407276f7ee406f214d70e978c86283c834b0037:PlumeScanner/src/plume_focus/mismatch_control.py` 核对 Xilin 分支的单因素失配。该实现保持规划器接收的风不变，只放大真值风向量，保留方向。
- 本步使用代码和配置盘点，无策略运行或 seed 消耗。
