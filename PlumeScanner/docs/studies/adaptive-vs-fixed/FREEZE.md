# 自适应与固定扫描研究：冻结记录

冻结时间 2026-12-06T09:48:28.113284+00:00（UTC），提交 `b06ee7e9622d5ec5f83397af913d5156ceab8a51`，分支 `shulun/adaptive-vs-fixed`。本地 tag `adaptive-vs-fixed-freeze-20261206` 指向加入本文件的提交。冻结由作者批准（2026-12-06）。本文件不含任何封存分数。

机器记录 `outputs/adaptive-vs-fixed/freeze/FREEZE.json` 只保存在本地（`outputs/` 不入库），SHA-256 为 `6e1caefaa02b4829593f3150aedf1e38a6cb55ea9453396ba5fa3f95b34572b4`。封存运行器在每个 shard 开始前要求当前研究、输入、代码和运行环境与这份记录完全一致，并把它的 SHA-256 写进封存 manifest。

## 冻结前检查

在 `2d1e5df`（改动运行器之前）：

- `report-adaptive-vs-fixed-development.py --output outputs/adaptive-vs-fixed` 重新生成开发汇总，与已提交的 `summary.csv`、`dev_regime_map.png`、`observations.md` 逐字节一致；脚本同时核对了开发 manifest 的输入和代码哈希，以及 768 个案例的配置哈希。
- 全量测试 679 passed（`--basetemp` 指向系统临时目录外的普通目录，单线程 BLAS）。

在冻结提交 `b06ee7e` 上，`freeze` 命令自身检查并记录：

- 已跟踪文件无未提交改动。
- 开发阶段 768/768 完成，因果回放 156/156；开发 manifest SHA-256 `99ccc2babc40cd84067922c44d990385257aa458c6f3fe6d913db5cdc8cba12a`，产生提交 `d18a42a72b43ef69213153e552c9d66101a8edc5`。
- 全量测试：681 passed in 59.56s。
- 用冻结后的代码重跑开发参考对 `r100 / medium / continuous / seed 0`（P0, P3），并做因果回放。以下字段与开发记录完全相等：`configuration_sha256`, `startup_sha256`, `duration_seconds`, `j_over_t`, `j`, `scan_modes`, `delivered_readings`, `completed_full_scans`, `last_receipt_seconds`, `termination`, `recovery_reserve_rejections`。
- 开发到冻结之间改动的代码文件：`scripts/adaptive_vs_fixed_experiment.py`, `scripts/run-adaptive-vs-fixed.py`。改动只增加冻结记录和封存阶段的准入检查；仿真、估计和评分代码（`src/plume_focus/`）未变，上一条重跑确认分数不变。

## 冻结的身份

- 研究配置摘要 `study_sha256`：`dd42b53bc4ba1b609477a593c22bc7d878d0ec64df315a2d6322999c15876b81`
- `configs/adaptive-vs-fixed/SHA256SUMS`：`ffbb7649946ad766361c46feba1dcee25cf4f37fb879ce9ce6b9836f2c66d6ae`
- `configs/adaptive-vs-fixed/study.json`：`2171f0f49105d13296e45c6c345a7c8b208281f5e80c0e11414e69ba18d73837`
- `configs/evidence-gated-focus/coarse-demo.json`：`e6bcf97b1f5f16837290ff96f00fee52e60a049cd88d41fc88faa7a5ac081e08`
- `configs/sensing-v2/coarse-full-startup.json`：`b5cb22e32b9dbd7747a456eabaf9249f009d9d0ebc25ec0e26218e487bc36ead`
- `docs/studies/adaptive-vs-fixed/DECLARATION.md`：`153e131fa2f6c2892ed9d888ea1487a64b9b0f4170c20f251e71e220fb28adae`
- 代码文件 111 个，逐文件 SHA-256 见 FREEZE.json；其规范 JSON 摘要 `4cab7e54d564132d32e5b863b408d212420568c45ac4179842a1b48f5994b08a`
- Python 3.13.5，Windows-11-10.0.26300-SP0；matplotlib 3.11.2，numpy 2.5.5，opencv-python-headless 5.1.0.95，plume-focus 0.1.0，pytest 9.2.0，scipy 1.18.1
- 线程环境：MKL_NUM_THREADS=1, OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1

## 封存计划

- 策略 P0, P3, P4；seed 1000–1019；1818 个单组运行，609 个配对世界（空白诊断为 P0/P3、seed 1000–1002）。
- 因果回放：每格最小 seed（1000），共 96 个案例；回放失败的案例不能登记为完成。
- 分析按 study.json 已声明的规则：候选 P3, P4，固定参考 P0；每格配对 `J/T` 差，10,000 次配对百分位 bootstrap，NumPy RNG seed 271828，95% 区间，实质阈值为固定组平均损失的 1%；判定规则见 DECLARATION「评分和判定」。
- 执行：32 个 shard，由 `scripts/run-adaptive-vs-fixed-heldout-pool.py` 以有上限的并发逐个启动（初始 4 个并发，低于正常优先级，可在运行中调整并发数）。分片只决定计算顺序；回放计划和每个案例的结果与分片和并发无关。

## 决定和偏离

1. **P5 不在封存 seed 上运行。** 作者 2026-12-02 决定；导师确认待定。study.json 中 `heldout_added_after_s3: ["P5"]` 保持为声明中的投影，本次不执行；DECLARATION、study.json 和 SHA256SUMS 均未改动。
2. **墙钟预算超出。** DECLARATION 写封存墙钟预算约 12 小时；按开发阶段每例墙钟估算，4 并发需要约 19–30 小时。作者接受更长的运行，矩阵不缩减。
3. **封存分析代码在读取任何封存分数之前提交。** 开发汇总脚本只处理开发阶段（含开发水印和 P0/P1 双参考）。封存报告将只实现上面已声明的规则，并在 1,818 个案例全部完成、全部回放通过之后、读取任何分数之前提交；提交号和 SHA-256 记在下方附录。
4. **是否加入 P1 作为次要参考**，在看到任何封存分数之前和导师商定，结果记在附录。若加入，是冻结之后另行标注的追加运行，不改变以 P0 为固定参考的主要比较。
5. 冻结时 DECLARATION 中「`freeze` 与 `heldout` 目前禁用」一句已过时；以本文件为准。

## 冻结时未跟踪的文件

- `docs/studies/adaptive-vs-fixed/exploratory/figures/fast_vs_slow.gif`：`84982dde91edb705d2ed67aef6d99838415196ae8116ffef9112cb49ae943c5b`
- `docs/studies/adaptive-vs-fixed/exploratory/figures/fast_vs_slow.mp4`：`7aa94161cb238736ad3720c0a7532936e24dac88265970624c896ed3e6886cd6`
- `docs/studies/adaptive-vs-fixed/exploratory/figures/regime_map_build.gif`：`ef582a7b8dbfc3d736bb7f6589547febb94d26fd4012cbed1154db0f2e6473c7`
- `docs/studies/adaptive-vs-fixed/exploratory/figures/regime_map_build.mp4`：`dc624b231ff502f72bdb434f21738fcd7dd5a38aa639426c229f68a485987e23`
- `docs/studies/adaptive-vs-fixed/exploratory/figures/side_by_side.gif`：`2be5c221e4f0a973a18288cbc054a9ae246322786bd9e21a4de3a48dc607bf97`
- `docs/studies/adaptive-vs-fixed/exploratory/figures/side_by_side.mp4`：`116b1a2e534cd07126a5d365d0d1e449201a8993949430e4e130866127d26023`

这些是探索阶段的本地媒体，不进入研究代码或输入。

## 命令

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.venv/Scripts/python.exe scripts/run-adaptive-vs-fixed.py freeze --output outputs/adaptive-vs-fixed --pytest-basetemp C:\tmp\pstest\freeze
.venv/Scripts/python.exe scripts/run-adaptive-vs-fixed-heldout-pool.py --output outputs/adaptive-vs-fixed --shards 32 --workers 4
.venv/Scripts/python.exe scripts/run-adaptive-vs-fixed.py report --output outputs/adaptive-vs-fixed
```

并发数写在 `outputs/adaptive-vs-fixed/heldout-pool/workers.txt`；进度见同目录 `status.json`，只计案例文件数。

## 附录（读取封存分数之前补充）

- 封存运行结束：池日志 2026-12-07T12:45:28Z `pool end finished=32 failed=[]`；`report` 计数为 1,818/1,818 个案例、96/96 个因果回放。以上只读计数，未读分数。
- 封存报告代码：提交 `b2547b7`，`scripts/report-adaptive-vs-fixed-heldout.py` SHA-256 `ab04e882e923acb758d409cb57eea4f189d971fbdc4be76d0ebe283105cb00cd`，测试 `tests/test_adaptive_vs_fixed_heldout_report.py`。只实现 study.json `analysis.heldout`（P3、P4 对 P0）和声明的空白诊断；不含 P4 对 P3。脚本在未提交或工作树不干净时拒绝读取分数。
- P1 次要参考：未加入。导师确认未在读取封存分数前取得，按默认不加。
- P5：未在封存 seed 上运行（见上文决定 1），导师确认待定。
- 本附录提交后才运行封存报告。
