"""Write the exploratory report and figures from saved results."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from adaptive_exploratory_analysis import EXPLORATORY_DOCS, GRID, ROOT, SCOPE, read, snapshot, write_csv
from adaptive_exploratory_figures import headline_title, render_headline, render_speed, speed_title


def ratio_text(value, lower=None, upper=None):
    if value is None:
        return "—"
    number = lambda x: f"{x:.2g}" if 0 < abs(x) < .00005 else f"{x:.4f}"
    interval = f" [{number(lower)}, {number(upper)}]" if lower is not None else " [—]"
    return f"{number(value)}{interval}"


def score_text(row):
    return ratio_text(row["estimate"], row["lower"], row["upper"])


def table(headers, rows):
    bars = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    return bars + ["| " + " | ".join(map(str, row)) + " |" for row in rows]


def speed_verdict(rows, near):
    high = [row for row in rows if row["target_ratio"] >= 8 and len(row["seeds"]) == row["expected_pairs"]]
    if len(high) != 4:
        return "r=8 和 16 的四格尚未齐全。", "The exploratory slow-scan comparison is still incomplete."
    lo, hi = near
    parity = sum(row["lower"] >= lo and row["upper"] <= hi for row in high)
    advantage = sum(row["upper"] < lo for row in high)
    disadvantage = sum(row["lower"] > hi for row in high)
    counts = f"四格中，{parity} 格的 95% 区间完全落在 [{lo:.2f}, {hi:.2f}]，"
    counts += f"{advantage} 格的区间完全低于下限，{disadvantage} 格完全高于上限。"
    if parity == 4:
        return counts + "这支持两种场景中优势基本消失。", (
            "At r = 8 and 16, P3 and fixed raster scored within 1% in both simulated emission scenarios.")
    if advantage == 4:
        return counts + "四格均保留超过 1% 的优势，预测未获支持。", (
            "P3 retained a greater-than-1% advantage in all four slow-scan conditions.")
    if advantage:
        return counts + "至少一格保留了超过 1% 的自适应优势。", (
            "P3 retained an advantage larger than 1% in at least one slow-scan simulation.")
    if disadvantage:
        return counts + "至少一格转为固定策略占优。", (
            "At least one slow-scan condition favored fixed raster by more than 1%.")
    return counts + "其余区间未确定是否持平。", (
        "The slow-scan intervals did not establish near parity within 1% across both emission scenarios.")


def drift_statement(rows):
    p3 = [row for row in rows if row["candidate"] == "P3" and row["reference"] == "P0"
          and row.get("ratio_change") and row["ratio_change"][1] is not None]
    if not p3:
        return "还没有足够的同种子漂移／无漂移对照来估计方向。"
    higher = "、".join(f"{row['target_ratio']:g}" for row in p3 if row["ratio_change"][1] > 0) or "无"
    lower = "、".join(f"{row['target_ratio']:g}" for row in p3 if row["ratio_change"][2] < 0) or "无"
    if len(p3) == 3 and all(row["ratio_change"][1] > 0 for row in p3):
        return "三档的 P3/P0 均在漂移后上升，且配对变化区间均高于零。"
    return f"P3/P0 漂移后上升且区间排除零的 r 为 {higher}，下降且区间排除零的 r 为 {lower}。"


def media_line(name, receipt):
    return (f"[MP4](figures/{name}.mp4) · [GIF](figures/{name}.gif) · "
            f"{receipt['files']['mp4']['duration_seconds']:.0f} s，"
            f"GIF {receipt['files']['gif']['bytes'] / 1e6:.2f} MB。")


def make_report(result, hardware, images, media, tests):
    speed, drift, near = (result[k] for k in ("speed_axis", "drift_axis", "near_unity_range"))
    speed_summary, meeting_sentence = speed_verdict(speed, near)
    nominal = hardware["nominal"]
    ratios = nominal["r_by_half_life_seconds"]
    dense = hardware["circular_pitch_sensitivity"]
    compiled = result["speeds"]
    hi8, hi16 = compiled["r800"], compiled["r1600"]
    blocks = [
        "# 自适应与固定扫描的探索性比较", "", f"<small>{SCOPE}</small>", "",
        "## E1　仪器代理位置", "",
        "用用户提供的 340°×90° 视场和约 8° 足迹建立角度网格。仓库历史 May 模拟的整列 1 s、"
        "相邻列 0.05 s 用作机械时间假设。仓库未给出实测驻留、加速或延迟曲线。"
        "假设连续扫掠、零稳定时间和角落启动，整帧从原位编译，后续回位另计。", "",
        f"标称编译为 {nominal['sample_count']} 个采样点和 {nominal['compiled_frame_seconds']:.3f} s，"
        f"其中扫掠 {nominal['seconds_by_segment_kind']['sweep']:.3f} s，转列 {nominal['seconds_by_segment_kind']['move']:.3f} s。"
        f"每点槽长 {1000 * nominal['slot_seconds']:.2f} ms，假设积分 {1000 * nominal['integration_seconds']:.2f} ms。"
        f"τ=6、60、300 s 时，r 为 **{ratios['6']:.4f}、{ratios['60']:.4f}、{ratios['300']:.4f}**。"
        f"较密的理想圆形覆盖栅格需 {dense['compiled_frame_seconds']:.3f} s，"
        f"τ=6 s 时 r={dense['r_by_half_life_seconds']['6']:.4f}。"
        "实物位置仍取决于待测时间参数。 [参数与编译记录](hardware.json)"
        " · [仪器规范的历史映射](../../../specs/instrument-profile-v1.md#historical-mapping)", "",
        "The assumed 45.1-second instrument frame lies beyond the development grid at a six-second half-life.", "",
        "[硬件标注图](hardware_position.png) 已保留原始开发图像区域。" if images.get("hardware")
        else "原开发图尚不可用。硬件标注待原图完成。", "",
        "## E2　慢扫和自适应优势", "",
        "比较中等羽流下的 P3 与 P0，以配对 seed 上两组平均 J/T 的比值为估计量，低于 1 表示 P3 损失较低。"
        "95% bootstrap 区间采用 10,000 次配对重抽样，随机种子 271828。单个配对只报告点估计。"
        "把区间完全落在 0.99–1.01 作为预先选定的探索性持平门槛。开发档 0.25、1、4 沿用 60 s。"
        "r=8、16 保持 6 s 模型半衰期，采用共同 210 s 窗以容纳固定扫描的第一轮回扫。"
        f"两档编译后实际 r 为 {hi8['compiled_ratio']:.3f} 和 {hi16['compiled_ratio']:.3f}。"
        "停止排放时间保持 30 s，两档慢扫在停止前都尚未完成共同启动。"
        "r=4 的长窗小样本用于观察时窗敏感性，两组速度之间的变化仍混有评分窗差异。", "",
    ]
    blocks += table(
        ["场景", "目标 r", "T (s)", "配对数", "P3/P0 [95% 区间]", "P3 有 FOCUS"],
        [(row["scenario"], f"{row['target_ratio']:g}", f"{row['duration_seconds']:g}",
          f"{len(row['seeds'])}/{row['expected_pairs']}", score_text(row), f"{row['focus_runs']}/{len(row['seeds'])}")
         for row in speed],
    )
    blocks += ["", speed_summary, ""]
    checks = result["window_checks"]
    if checks:
        descriptions = [f"{row['scenario']} {row['short']:.4f} → {row['long']:.4f}"
                        for row in checks]
        blocks.extend(["r=4 的同种子时窗检查（60 s → 210 s）为 " + "，".join(descriptions) +
                       "。两种场景的变化方向可能不同，速度图跨时窗的连接只用于显示。", ""])
        common = [f"{row['scenario']} " + " → ".join(f"{number:.4f}" for number in row["matched_long_ratios"].values())
                  for row in checks if len(row["matched_long_ratios"]) == 3]
        if common:
            blocks.extend(["限制到共同 210 s 窗和相同 seed 后，r=4、8、16 的比值为 " + "，".join(common)
                           + "。停排相对于共同启动的时点仍随扫速变化。", ""])
    blocks += [speed_title(speed, near) + ".", "",
               "[速度轴结果图](advantage_vs_r.png)" if images.get("speed") else "速度轴结果图待有效配对。", "",
               "## E3　未追踪的分钟级风向漂移", "",
               "在连续排放的现有合成羽流上绕源点施加正弦风向偏移。幅度 ±22.5°、周期 180 s、"
               "相位 0°，取用户范围中部。角度平面使用 90°×340° 坐标，漂移场同时用于传感器和评分。"
               "控制器继续使用固定名义风。原合成羽流最长记忆 5.5 s，远短于漂移周期，适用准稳态旋转近似。"
               "r=1、4 的 60 s 窗覆盖三分之一周期，r=16 的 210 s 窗覆盖约 1.17 周期。"
               "不同速度之间还存在观测相位和时窗差异。同速无漂移比较在相同时窗内按 seed 配对。", ""]
    blocks += table(
        ["r", "策略比", "漂移配对数", "漂移比值 [95% 区间]", "同种子数",
         "同种子漂移", "同种子无漂移", "配对比值变化"],
        [(f"{row['target_ratio']:g}", f"{row['candidate']}/{row['reference']}",
          f"{len(row['seeds'])}/{row['expected_pairs']}", score_text(row), len(row["matched_seeds"]),
          ratio_text(*row.get("drift_matched", [None])), ratio_text(*row.get("control_matched", [None])),
          ratio_text(*row.get("ratio_change", [None]))) for row in drift],
    )
    slow_p4 = next((row for row in drift if row["target_ratio"] == 16 and row["candidate"] == "P4"
                    and row["reference"] == "P0" and len(row["matched_seeds"]) == row["expected_pairs"]), None)
    if slow_p4 and slow_p4["estimate"] == slow_p4["control_matched"][0] == 1.0 and slow_p4["focus_runs"] == 0:
        blocks += ["", "r=16 的 P4 在两种风场与 P0 的 J/T 完全一致。漂移场景中没有 P4 案例进入 FOCUS，"
                   f"共记录 {slow_p4['reserve_rejections']} 次恢复预留拒绝。"]
    blocks += ["", drift_statement(drift),
               "区间反映这些合成 seed 的变化。漂移相位、强度、初始风和真实风场尚待独立验证。", "",
               "## E4　组会图和回放", "",
               "全景把模拟坐标投影到仪器视场，8° 圆圈表示代理足迹。色标采用合成浓度路径任意单位。"
               "重建来自评分时推进的因果估计，回放只在保存帧间作显示插值。底部误差来自实际评分的瞬时 MSE。MP4 和 GIF 为本地交付文件，可用 scripts/adaptive_exploratory_media.py 从录制重建。", ""]
    blocks += [f"- [主结论图](figures/headline.png) — {headline_title(speed, drift)}." if images.get("headline")
               else "- 主结论图待两种场景均有配对。"]
    if side := media.get("side_by_side"):
        ratio = side["ratios"][0]
        outcome = "tracks fixed closely" if .99 <= ratio <= 1.01 else ("has lower loss" if ratio < 1 else "has higher loss")
        blocks += [
            f"- **Drift replay** — At r=4, the illustrated adaptive scan {outcome} (P3/P0={ratio:.4f}). "
            + media_line("side_by_side", side),
            f"  seed {side['seed']} 的组内比值最接近各候选 seed 自身比值的算术平均，"
            f"候选数 {len(side['seed_selection']['all_seed_ratios'])}，平手取较小 seed。r=4 在对数轴上"
            "是最接近标称硬件 r=7.52 的 E3 档，较密足迹假设会改变最近档。",
        ]
    else:
        blocks += ["- 漂移并排回放待配对快照及渲染核验。"]
    if fast := media.get("fast_vs_slow"):
        first, last = fast["ratios"]
        change = "raises" if last > first else ("lowers" if last < first else "leaves unchanged")
        blocks += [
            f"- **Fast versus slow** — In the shared seed, slower scanning {change} the relative adaptive loss"
            f" ({first:.4f} to {last:.4f}). " + media_line("fast_vs_slow", fast),
            f"  两档采用预先指定的 seed {fast['seed']}。快档在其 60 s 评分窗终点停留，慢档继续至 210 s。"
            "该回放展示单个 seed，含评分窗口差异。",
        ]
    else:
        blocks += ["- 快扫对慢扫回放待配对快照及渲染核验。"]
    if regime := media.get("regime_map_build"):
        blocks += ["- **Development grid** — The staged reveal shows the evaluated grid before marking the instrument proxy. "
                   + media_line("regime_map_build", regime)]
    else:
        blocks += ["- 热力图逐格动画待正式开发网格汇总。"]
    blocks += ["", "## 组会可用的两句话", "",
               f"1. {meeting_sentence}", f"2. {headline_title(speed, drift)} in this synthetic benchmark.",
               "", "## 运行和核对", ""]
    start = datetime.fromisoformat(result["initial_launch"]["start"])
    states = result["status"]
    if all(state.get("end") for state in states):
        elapsed = (max(datetime.fromisoformat(s["end"]) for s in states) - start).total_seconds()
        time_note = f"首次启动至最后一个模拟 shard 结束 {elapsed / 60:.1f} min。"
    else:
        time_note = "仍在采集模拟墙钟。"
    blocks += [
        f"探索输出 {result['run']} 已写 {result['found']}/{result['expected']} 条计划记录。{time_note}"
        "BelowNormal 分片优先录制回放，随后运行 E3、E2 和末尾的窗口检查。"
        "E2 使用 seed 0–4，E3 使用 seed 0–7，窗口检查最多取 0–2。"
        "快扫两条重新记录因果状态，原开发记录只保存总分和模式摘要。", "",
        "运行命令 pwsh -File scripts/start-adaptive-vs-fixed-exploratory.ps1 "
        f"-Output outputs/adaptive-vs-fixed-exploratory/{result['run']}。"
        "统计入口 python -B scripts/report-adaptive-vs-fixed-exploratory.py --run <run>。"
        "BLAS 和 OpenMP 每个进程各限一线程。输入哈希、软件版本、成对指标及进程记录见数据清单。"
        " [逐次配对数据](case_scores.csv) · [统计与输入清单](results.json)",
    ]
    if scheduling := result.get("scheduling"):
        blocks += ["", f"续跑由两条扩为最多 {scheduling['worker_limit']} 条，保留已有 "
                   f"{len(scheduling['preserved_cases'])} 条案例及其录像哈希。"
                   "整机物理内存超过 80% 时，额外两条分片释放未完成配对，由其余分片续跑。"
                   "使用 pwsh -File scripts/switch-adaptive-exploratory-workers.ps1 -Output <run> -ResumeOnly 续跑。切换前后的实测 CPU 和内存记录见统计清单。"]
    if fallback := result.get("memory_fallback"):
        blocks += ["", f"监测到整机物理内存 {fallback['memory_percent']:.2f}% 后，额外两条分片按规则退出。"
                   "由其余两条接续同一共享队列。"]
    if tests:
        blocks += ["", tests]
    return "\n".join(blocks) + "\n"


def portable_paths(value):
    """Keep full paths in the local receipts, with portable paths in the report data."""
    if isinstance(value, dict):
        return {key: portable_paths(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_paths(item) for item in value]
    if isinstance(value, str) and value.casefold().startswith(str(ROOT).casefold()):
        path = Path(value)
        if path.is_relative_to(ROOT):
            return path.relative_to(ROOT).as_posix()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--grid", type=Path, default=GRID)
    parser.add_argument("--output", type=Path, default=EXPLORATORY_DOCS)
    parser.add_argument("--test-note", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    records, result = snapshot(args.run, args.grid)
    hardware = read(EXPLORATORY_DOCS / "hardware.json")
    images = {"hardware": (out / "hardware_position.png").is_file()}
    images["speed"] = render_speed(result["speed_axis"], result["near_unity_range"], out / "advantage_vs_r.png")
    images["headline"] = render_headline(result["speed_axis"], result["drift_axis"], hardware, figures / "headline.png")
    media = {}
    for name in ("replay_render.json", "side_render.json", "fast_render.json", "regime_render.json"):
        if (path := args.run / name).is_file():
            media.update(read(path))
    if (path := args.run / "media_receipt.json").is_file():
        media.update({name: receipt for name, receipt in read(path)["assets"].items()
                      if receipt["state"] == "complete"})
    result["media"] = media
    if (path := args.run / "scale-forecast.json").is_file():
        result["concurrency_measurement"] = read(path)
    if (path := args.run / "progress-forecast.json").is_file():
        result["midrun_forecast"] = read(path)
    if (path := args.run / "elastic-memory-fallback.json").is_file():
        result["memory_fallback"] = read(path)
    if (path := args.run / "fallback-forecast.json").is_file():
        result["fallback_measurement"] = read(path)
    write_csv(out / "case_scores.csv", records)
    (out / "results.json").write_text(json.dumps(portable_paths(result), sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                     encoding="utf-8")
    note = args.test_note.read_text(encoding="utf-8").strip() if args.test_note else None
    (out / "REPORT.md").write_text(make_report(result, hardware, images, media, note), encoding="utf-8")
    print(f"Exploratory cases {result['found']}/{result['expected']}. Report written to {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
