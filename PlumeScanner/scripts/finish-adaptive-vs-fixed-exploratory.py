"""Wait on exploratory worker receipts, then render and validate the saved results."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import adaptive_exploratory_analysis as analysis
from adaptive_exploratory_media import lower_priority


ROOT = analysis.ROOT
RELATED = [
    "scripts/test_adaptive_exploratory_drift.py",
    "scripts/test_adaptive_exploratory_resume.py",
    "tests/test_adaptive_vs_fixed_policy.py",
    "tests/test_adaptive_vs_fixed_truth_cache.py",
    "tests/test_adaptive_vs_fixed_development_report.py",
    "tests/test_recovery_reserve.py",
    "tests/test_full_fov_loop.py",
]
TERMINAL = {"complete", "budget_reached", "memory_fallback"}


def shard_receipts(run):
    if (run / "elastic-launch.json").is_file():
        receipts = {r["worker"]: r for path in run.glob("elastic-worker-*-status.json")
                    if (r := analysis.read(path))}
        fallback = (run / "elastic-memory-fallback.json").is_file()
        slots = set(range(2 if fallback else 4)) | set(receipts)
        return [receipts.get(slot, {"state": "starting"}) for slot in sorted(slots)]
    return [analysis.read(path) if (path := run / f"shard-{slot}-status.json").is_file()
            else {"state": "starting"} for slot in (0, 1)]


def check_grid():
    manifest = analysis.read(analysis.GRID / "manifest.json")
    cases = sum(1 for _ in (analysis.GRID / "cases").glob("*.json"))
    return dict(cases=cases, expected=manifest["planned_cases"], complete=cases == manifest["planned_cases"])


def execute(run, name, args):
    command = [sys.executable, "-B", *args]
    start = perf_counter()
    log = run / f"{name}.log"
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    return dict(command=command, rc=completed.returncode, seconds=perf_counter() - start, log=str(log))


def publish_status(run, result):
    path = run / "closeout.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / "outputs/adaptive-vs-fixed-exploratory"):
        parser.error("Use an independent exploratory run directory.")
    lower_priority()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONUTF8"] = "1"
    launch = analysis.read(run / "launch.json")
    deadline = datetime.fromisoformat(launch["simulation_deadline"])
    publish_status(run, {"state": "waiting", "deadline": deadline.isoformat()})
    while True:
        rows = shard_receipts(run)
        if all(row["state"] in TERMINAL for row in rows):
            break
        if any(row["state"] == "failed" for row in rows):
            publish_status(run, {"state": "worker_error", "workers": rows})
            return 2
        if datetime.now(deadline.tzinfo) >= deadline:
            if any(row["state"] not in TERMINAL for row in rows):
                publish_status(run, {"state": "waiting_for_worker_shutdown", "workers": rows})
                sleep(10)
                rows = shard_receipts(run)
            if any(row["state"] not in TERMINAL for row in rows):
                publish_status(run, {"state": "blocked_on_worker_shutdown", "workers": rows})
                return 2
            break
        sleep(20)

    result = dict(state="rendering", workers=rows, dev_grid=check_grid())
    publish_status(run, result)
    result["media"] = execute(run, "media", ["scripts/adaptive_exploratory_media.py", "--run", str(run)])
    result["state"] = "testing"
    publish_status(run, result)
    if result["dev_grid"]["complete"]:
        # Exclude checks that call the locked CLI stages or enumerate their seeds.
        selection = ["scripts/test_adaptive_exploratory_drift.py", "scripts/test_adaptive_exploratory_resume.py", "tests"]
        runner = "tests/test_adaptive_vs_fixed_runner.py"
        locked_tests = (
            "test_declare_compiles_mechanics_without_running_cases",
            "test_p4_uses_declared_reserve_and_common_p3_world",
            "test_sealed_cli_stages_fail_before_importing_execution",
            "test_engine_rejects_non_development_seed_before_building_case",
            "test_reduced_matrix_keeps_blank_pairs_and_limits_mismatch",
            "test_replay_selection_uses_lowest_eligible_seed_by_cell_and_phase",
        )
        selection.extend(f"--deselect={runner}::{name}" for name in locked_tests)
        note = "测试覆盖现有测试目录和两份新增测试。排除了会调用锁定 CLI 或枚举封存 seeds 的测试。"
    else:
        selection = RELATED
        note = "开发网格仍未完成，执行新增及相关现有测试。"
    with TemporaryDirectory(prefix="avf-") as temporary:
        # Keep nested Windows test fixtures below the legacy path limit.
        result["pytest"] = execute(run, "pytest-exploratory", ["-m", "pytest", "-q", "--tb=short",
                                   "--basetemp", str(Path(temporary) / "tests"), *selection])
    if (run / "pytest-exploratory-long-path.log").is_file():
        note += " 首轮四项临时文件创建失败，改用较短的 Windows 临时目录后重跑。"
    stdout = Path(result["pytest"]["log"]).read_text(encoding="utf-8", errors="replace")
    pytest_tail = next((line for line in reversed(stdout.splitlines()) if line.strip()), "无退出摘要")
    note += f" 退出码 {result['pytest']['rc']}。实测摘要 {pytest_tail}。"
    if result["media"]["rc"]:
        note += f" 媒体渲染退出码 {result['media']['rc']}，已完成文件以核验收据为准。"
    note_path = run / "test-note.md"
    note_path.write_text(note + "\n", encoding="utf-8")
    result["report"] = execute(run, "report", [
        "scripts/report-adaptive-vs-fixed-exploratory.py", "--run", str(run), "--test-note", str(note_path),
    ])
    result["state"] = "validated" if all(result[k]["rc"] == 0 for k in ("media", "pytest", "report")) else "review"
    result["ended"] = datetime.now(deadline.tzinfo).isoformat()
    publish_status(run, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["state"] == "validated" else 1


if __name__ == "__main__":
    sys.exit(main())
