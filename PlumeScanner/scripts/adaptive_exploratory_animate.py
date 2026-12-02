"""Render saved, development-seed exploratory records without running a simulation."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import matplotlib as mpl
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from adaptive_exploratory_style import (
    AGE_CMAP, BAND_LABEL, COLORS, EXPLORATORY, FONT, PLUME_CMAP, REVERSE_BAND_LABEL,
)


SIZE = (1600, 900)
FPS = 18
VIDEO_SECONDS = 24
FRAME_COUNT = FPS * VIDEO_SECONDS
GIF_LIMIT_BYTES = 10_000_000
SCENES = {
    "continuous": "Continuous",
    "cessation": "Cessation",
    "moving": "Constant rotated wind",
    "wind_mismatch": "Wind mismatch",
    "blank": "Blank",
    "drift": "Slow wind-direction drift",
}
REGIME_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "paired_error_change", [COLORS["advantage"], COLORS["panel"], COLORS["disadvantage"]],
)


def rgb(value):
    return ImageColor.getrgb(COLORS.get(value, value))


def blend(first, second, fraction):
    return tuple(round(a + (b - a) * fraction) for a, b in zip(first, second))


@lru_cache
def font(size, bold=False):
    prop = FontProperties(family=FONT, weight="bold" if bold else "normal")
    return ImageFont.truetype(findfont(prop), size)


def draw_text(draw, xy, content, size=19, color="light", *, bold=False, anchor="lt"):
    draw.text(xy, str(content), font=font(size, bold), fill=rgb(color), anchor=anchor)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def frame_base(title, subtitle, corner):
    image = Image.new("RGB", SIZE, rgb("dark"))
    draw = ImageDraw.Draw(image)
    draw_text(draw, (50, 25), title, 43, bold=True)
    draw_text(draw, (52, 83), subtitle, 21, "soft")
    draw_text(draw, (1548, 83), corner, 20, "soft", anchor="rt")
    draw_text(draw, (1548, 880), EXPLORATORY, 13, "soft", anchor="rt")
    return image, draw


def colorbar(image, box, cmap, low, high, title):
    x, y, w, h = box
    colors = cmap(np.linspace(0, 1, w), bytes=True)[None, :, :3]
    image.paste(Image.fromarray(np.repeat(colors, h, axis=0)), (x, y))
    draw = ImageDraw.Draw(image)
    draw_text(draw, (x, y - 18), title, 15, "soft")
    draw_text(draw, (x, y + h + 4), low, 13, "soft")
    draw_text(draw, (x + w, y + h + 4), high, 13, "soft", anchor="rt")


def heat(image, box, grid, cmap, limit, *, transparent, mark_unvisited=False):
    x, y, w, h = box
    grid = np.asarray(grid, dtype=np.float32)
    if mark_unvisited:
        visited = np.isfinite(grid)
        support = cv2.resize(visited.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        values = cv2.resize(np.where(visited, grid, 0), (w, h), interpolation=cv2.INTER_LINEAR)
        values /= np.maximum(1e-8, support)
    else:
        values = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    fractions = np.clip(values / limit, 0.0, 1.0)
    colors = cmap(fractions, bytes=True)[..., :3]
    if transparent:
        opacity = np.clip(np.sqrt(fractions) * 1.1, 0, 0.86)[..., None]
        colors = (colors * opacity + np.asarray(rgb("panel")) * (1 - opacity)).astype(np.uint8)
    if mark_unvisited:
        colors[support < .5] = rgb("grid")
    image.paste(Image.fromarray(colors), (x, y))


def curve_points(x, y):
    return list(zip(x.tolist(), y.tolist()))


def scene_name(key):
    return SCENES.get(key, key.replace("_", " ").capitalize())


class SavedArm:
    def __init__(self, metadata_path):
        self.path = metadata_path
        self.archive = metadata_path.with_suffix(".npz")
        self.metadata = read_json(metadata_path)
        if self.metadata["seed"] not in range(8) or self.metadata["policy"] not in ("P0", "P3"):
            raise ValueError(f"Unsupported illustrative case: {metadata_path}")
        with np.load(self.archive, allow_pickle=False) as arrays:
            fields = {"times", "truth", "mean", "error_times", "error_values"}
            if not fields.issubset(arrays.files):
                raise ValueError(f"Missing recording arrays: {metadata_path}")
            self.times, self.truth, self.mean = (arrays[key] for key in ("times", "truth", "mean"))
            self.error_times, self.error_values = (arrays[key] for key in ("error_times", "error_values"))
            self.age = arrays["age"] if "age" in arrays.files else None
            self.uncertainty = arrays["stddev"] if "stddev" in arrays.files else None
        self.duration = float(self.metadata["duration_seconds"])
        valid = (
            self.times.ndim == self.error_times.ndim == 1
            and np.all(np.diff(self.times) > 0)
            and np.all(np.diff(self.error_times) > 0)
            and self.truth.ndim == self.mean.ndim == 3
            and len(self.times) == len(self.truth) == len(self.mean)
            and len(self.times) >= 2 and len(self.error_times) >= 2
            and self.error_values.shape == self.error_times.shape
            and all(np.all(np.isfinite(a)) for a in
                    (self.times, self.truth, self.mean, self.error_times, self.error_values))
            and np.all(self.error_values >= 0)
            and np.isfinite(self.duration) and self.duration > 0
            and 0 <= self.times[0] <= self.times[-1] <= self.duration + 1e-7
        )
        if not valid:
            raise ValueError(f"Malformed recording: {metadata_path}")
        if self.age is not None and (self.age.ndim != 3 or len(self.age) != len(self.times)):
            raise ValueError(f"Sampling age does not match recording timestamps: {metadata_path}")
        if self.uncertainty is not None and (
            self.uncertainty.ndim != 3 or len(self.uncertainty) != len(self.times)
            or not np.all(np.isfinite(self.uncertainty))
        ):
            raise ValueError(f"Uncertainty does not match recording timestamps: {metadata_path}")
        scans = self.metadata["scans"]
        self.plans = [scan["plan"] for scan in scans]
        self.scan_starts = np.array([plan["started_at_seconds"] for plan in self.plans])
        segments = [segment for plan in self.plans for segment in plan["segments"]]
        self.segment_ends = np.array([segment["completed_at_seconds"] for segment in segments])
        self.segment_starts = np.array([segment["started_at_seconds"] for segment in segments])
        self.from_yx = np.array([segment["start_yx"] for segment in segments])
        self.to_yx = np.array([segment["end_yx"] for segment in segments])
        if not len(segments) or np.any(np.diff(self.segment_ends) < -1e-9):
            raise ValueError(f"Missing ordered scanner motion: {metadata_path}")
        self.last_receipt_at = float(scans[-1]["receipt"]["received_at_seconds"])
        self.tail = min(6.0, max(0.45, 0.35 * self.segment_ends[-1] / len(scans)))
        self.terminal = self.metadata.get("terminal") or {}
        self.transitions = [0]
        for index, (prior, plan) in enumerate(zip(self.plans, self.plans[1:]), start=1):
            if plan["mode"] != prior["mode"] or plan["reason"] != prior["reason"]:
                self.transitions.append(index)

    def positions(self, times):
        indices = np.minimum(np.searchsorted(self.segment_ends, times), len(self.segment_ends) - 1)
        fraction = (times - self.segment_starts[indices]) / np.maximum(
            self.segment_ends[indices] - self.segment_starts[indices], 1e-12,
        )
        fractions = np.clip(fraction, 0, 1)[:, None]
        return self.from_yx[indices] * (1 - fractions) + self.to_yx[indices] * fractions

    def fields(self, at):
        before = max(0, int(np.searchsorted(self.times, at, side="right")) - 1)
        end = min(before + 1, len(self.times) - 1)
        span = max(self.times[end] - self.times[before], 1e-12)
        fraction = np.clip((at - self.times[before]) / span, 0, 1)
        truth = self.truth[before] * (1 - fraction) + self.truth[end] * fraction
        reconstruction = self.mean[before] * (1 - fraction) + self.mean[end] * fraction
        optional = None
        if self.age is not None:
            start_age = self.age[before]
            age = np.where(np.isfinite(start_age) & (start_age >= 0),
                           start_age + max(0, at - self.times[before]), np.nan)
            optional = ("Age · completed visits", age, 60.0, "0 s", "60+ s")
        elif self.uncertainty is not None:
            limit = max(1e-9, float(np.max(self.uncertainty)))
            optional = ("Posterior SD", self.uncertainty[before], limit, "0", f"{limit:.2g} a.u.")
        return truth, reconstruction, optional

    def mode(self, at):
        index = max(0, int(np.searchsorted(self.scan_starts, at, side="right")) - 1)
        plan = self.plans[index]
        if at > self.last_receipt_at + 1e-9:
            reason = self.terminal.get("plan", {}).get("reason", "complete")
            return "IDLE", reason.replace("_", " ")
        transition = self.transitions[np.searchsorted(self.transitions, index, side="right") - 1]
        changed_at = self.scan_starts[transition]
        show_reason = at - changed_at <= max(2.5, .09 * self.duration)
        reason = plan["reason"] if show_reason else ""
        readable = {
            "startup": "Mandatory full-field startup",
            "signal_supported": "Evidence passes gate → FOCUS",
            "reading_supported_entry": "Evidence passes entry gate → FOCUS",
            "reading_supported_renewal": "Evidence passes retention gate → FOCUS",
            "signal_not_supported": "Evidence below gate → FULL",
            "recovery_reserve_insufficient": "Insufficient recovery reserve → FULL",
        }
        if reason and reason != "startup" and self.metadata["policy"] == "P0":
            return plan["mode"], "Fixed raster schedule"
        return plan["mode"], readable.get(reason, reason.replace("_", " "))

    def input_hashes(self):
        return {self.path.name: digest(self.path), self.archive.name: digest(self.archive)}


def load_pair(fixed_path, adaptive_path):
    fixed, adaptive = SavedArm(fixed_path), SavedArm(adaptive_path)
    fields = ("seed", "scenario", "size", "target_ratio", "duration_seconds")
    valid = (
        fixed.metadata["policy"] == "P0" and adaptive.metadata["policy"] == "P3"
        and all(fixed.metadata.get(key) == adaptive.metadata.get(key) for key in fields)
        and np.array_equal(fixed.times, adaptive.times)
        and np.array_equal(fixed.truth, adaptive.truth)
        and np.array_equal(fixed.error_times, adaptive.error_times)
    )
    if not valid:
        raise ValueError("The fixed and adaptive recordings must be paired on the same world and time grid.")
    return fixed, adaptive


def panorama(image, box, arm, at, geom, limit, palette):
    x, y, w, h = box
    truth, reconstruction, optional = arm.fields(at)
    draw = ImageDraw.Draw(image)
    if w > 400:
        draw_text(draw, (x, y - 26), "Simulated plume and scanner", 17, "soft")
    heat(image, box, truth, palette, limit, transparent=True)
    for grid_x in np.linspace(x, x + w - 1, 5):
        draw.line((grid_x, y, grid_x, y + h), fill=rgb("grid"), width=1)
    for grid_y in np.linspace(y, y + h - 1, 3):
        draw.line((x, grid_y, x + w, grid_y), fill=rgb("grid"), width=1)
    track_times = np.linspace(max(0.0, at - arm.tail), min(at, arm.segment_ends[-1]), 48)
    track_times = np.maximum.accumulate(track_times)
    yx = arm.positions(track_times)
    points = np.column_stack((x + yx[:, 1] * (w - 1), y + yx[:, 0] * (h - 1)))
    mode, reason = arm.mode(at)
    key = "adaptive_light" if mode == "FOCUS" else "fixed_light"
    footprint = rgb(key if mode != "IDLE" else "soft")
    clipped = image.crop((x, y, x + w, y + h))
    overlay = Image.new("RGBA", clipped.size)
    glow = ImageDraw.Draw(overlay)
    local = points - (x, y)
    if mode != "IDLE":
        for i in range(len(local) - 1):
            glow.line([tuple(local[i]), tuple(local[i + 1])],
                      fill=(*footprint, round(132 * ((i + 1) / len(local)) ** 1.5)), width=3)
    px, py = local[-1]
    radius = w * geom["footprint_diameter_degrees"] / geom["fov_width_degrees"] / 2
    if mode == "FOCUS":
        radius *= 1.15
    for extra, alpha, stroke in ((5, 30, 4), (2, 65, 3), (0, 235, 2)):
        span = radius + extra
        glow.ellipse((px - span, py - span, px + span, py + span), outline=(*footprint, alpha), width=stroke)
    image.paste(Image.alpha_composite(clipped.convert("RGBA"), overlay).convert("RGB"), (x, y))
    draw.rectangle((x, y, x + w - 1, y + h - 1), outline=rgb("grid"))
    span = geom["fov_width_degrees"] / 2
    for tick, label, anchor in ((x, f"−{span:g}°", "lt"), (x + w / 2, "0° azimuth", "mt"),
                                (x + w, f"+{span:g}°", "rt")):
        draw_text(draw, (tick, y + h + 6), label, 13, "soft", anchor=anchor)
    draw_text(draw, (x + w - 8, y + 7), f"±{geom['fov_height_degrees'] / 2:g}° elevation",
              12, "soft", anchor="rt")
    shown = reason if "→" in reason else (f"{mode}  ·  {reason}" if reason else mode)
    text_size = 16 if w > 400 else 14
    draw_text(draw, (x + w, y - 26), shown, text_size, key if mode != "IDLE" else "soft",
              bold=True, anchor="rt")
    margin = 18 if optional else 0
    recon_w = int(w * 0.69) if optional else w
    recon_h = round(recon_w * geom["fov_height_degrees"] / geom["fov_width_degrees"])
    recon_y = y + h + 49
    panel_font = 17 if w > 400 else 14
    draw_text(draw, (x, recon_y - 24), "Causal reconstruction", panel_font, "soft")
    heat(image, (x, recon_y, recon_w, recon_h), reconstruction, palette, limit, transparent=True)
    if optional:
        label, field, upper, low_label, upper_label = optional
        age_x = x + recon_w + margin
        age_w = w - recon_w - margin
        age_h = round(age_w * geom["fov_height_degrees"] / geom["fov_width_degrees"])
        age_palette = mpl.colormaps[AGE_CMAP]
        is_age = label.startswith("Age ")
        if w <= 400 and is_age:
            label = "Visit age"
        draw_text(draw, (age_x, recon_y - 24), label, panel_font, "soft")
        heat(image, (age_x, recon_y, age_w, age_h), field, age_palette, upper,
             transparent=False, mark_unvisited=is_age)
        colorbar(image, (age_x, recon_y + age_h + 29, age_w, 8), age_palette, low_label, upper_label, "")
        if is_age:
            tag_y = recon_y + age_h + 58
            draw.rectangle((age_x, tag_y, age_x + 11, tag_y + 9), fill=rgb("grid"))
            draw_text(draw, (age_x + 16, tag_y - 1), "Unvisited", 11 if w <= 400 else 13, "soft")


def error_curve(image, box, pair, at, max_duration, error_limit):
    draw = ImageDraw.Draw(image)
    x, y, w, h = box
    fixed, adaptive = pair
    draw.rectangle((x, y, x + w, y + h), fill=rgb("panel"), outline=rgb("grid"))
    for tick in np.linspace(0, error_limit, 3):
        yp = y + h - h * tick / error_limit
        draw.line((x, yp, x + w, yp), fill=rgb("grid"))
        draw_text(draw, (x - 8, yp), f"{tick:.2g}", 13, "soft", anchor="rm")
    for elapsed in np.linspace(0, max_duration, 5):
        xp = x + w * elapsed / max_duration
        draw.line((xp, y, xp, y + h), fill=rgb("grid"))
        draw_text(draw, (xp, y + h + 8), f"{elapsed:.0f}", 13, "soft", anchor="mt")
    times = np.linspace(0, max(0.0, min(at, fixed.error_times[-1])), w + 1)
    each = [np.interp(times, arm.error_times, arm.error_values) for arm in pair]
    xpos = x + w * times / max_duration
    ypos = [y + h - h * values / error_limit for values in each]
    preferred = each[1] <= each[0]
    for ids in np.split(np.arange(len(times)), np.flatnonzero(np.diff(preferred)) + 1):
        if len(ids) < 2:
            continue
        ids = np.r_[max(0, ids[0] - 1), ids]
        shade = rgb("advantage" if preferred[ids[-1]] else "disadvantage")
        poly = curve_points(xpos[ids], ypos[0][ids]) + curve_points(xpos[ids][::-1], ypos[1][ids][::-1])
        draw.polygon(poly, fill=blend(rgb("panel"), shade, .62))
    for values, key in zip(ypos, ("fixed_light", "adaptive_light")):
        draw.line(curve_points(xpos, values), fill=rgb(key), width=3, joint="curve")
    now = min(max_duration, at)
    draw.line((x + w * now / max_duration, y, x + w * now / max_duration, y + h),
              fill=rgb("soft"), width=1)


def curve_legend(draw, *, top=852):
    entries = [(120, "fixed_light", "Fixed raster"), (310, "adaptive_light", "Adaptive"),
               (481, "advantage", BAND_LABEL), (742, "disadvantage", REVERSE_BAND_LABEL)]
    for start, color, label in entries:
        draw.rounded_rectangle((start, top + 2, start + 23, top + 12), radius=3, fill=rgb(color))
        draw_text(draw, (start + 33, top), label, 16, "soft")
    draw_text(draw, (1478, top), "Physical time [s]", 16, "soft", anchor="rt")


def limits(pairs):
    maps, errors = [], []
    for pair in pairs:
        for arm in pair:
            maps.extend((float(np.max(arm.truth)), float(np.max(arm.mean))))
            errors.append(float(np.max(arm.error_values)))
    return max(1e-9, *maps), 1.05 * max(1e-9, *errors)


def replay_frames(pairs, hardware, *, signal_limit, error_limit):
    geom = hardware["geometry"]
    aspect = geom["fov_width_degrees"] / geom["fov_height_degrees"]
    palette = mpl.colormaps[PLUME_CMAP]
    horizon = max(arm.duration for pair in pairs for arm in pair)
    is_speed_comparison = len(pairs) == 2
    for at in np.linspace(0.0, horizon, FRAME_COUNT):
        arms = pairs[0]
        if is_speed_comparison:
            title = "Fast and slow scans"
            subtitle = (f"{scene_name(arms[0].metadata['scenario'])} · matched development seed "
                        f"{arms[0].metadata['seed']} · common physical clock")
        else:
            title = "Fixed raster and adaptive scanning under wind drift"
            hardware_r = hardware["nominal"]["r_by_half_life_seconds"]["6"]
            subtitle = (f"Development seed {arms[0].metadata['seed']} · nearest sampled speed"
                        f" to modeled hardware r = {hardware_r:.2f} (τ = 6 s)")
        scene = scene_name(arms[0].metadata["scenario"])
        image, draw = frame_base(title, subtitle, f"{at:.1f} s  ·  {scene}")
        if is_speed_comparison:
            for index, pair in enumerate(pairs):
                left = (50, 822)[index]
                side = 341
                label = f"r = {pair[0].metadata['target_ratio']:g}"
                if at > pair[0].duration:
                    label += f" · run ended at {pair[0].duration:g} s"
                draw_text(draw, (left, 125), label, 27, bold=True)
                for i, arm in enumerate(pair):
                    panel_x = left + i * 366
                    draw_text(draw, (panel_x, 187), ("Fixed raster (P0)", "Adaptive (P3)")[i], 22,
                              ("fixed_light", "adaptive_light")[i], bold=True)
                    panorama(image, (panel_x, 251, side, round(side / aspect)), arm,
                             min(at, arm.duration), geom, signal_limit, palette)
                ratio = pair[1].metadata["j_over_t"] / pair[0].metadata["j_over_t"]
                draw_text(draw, (left, 511), f"Full-run P3 / P0 J/T = {ratio:.3f}", 19, "soft")
                error_curve(image, (left + 35, 606, 664, 208), pair, at, horizon, error_limit)
            draw_text(draw, (85, 564), "Instantaneous reconstruction MSE [(a.u.)²]", 20, bold=True)
            colorbar(image, (1110, 528, 290, 10), palette, "0", f"{signal_limit:.3g} a.u.",
                     "Synthetic methane enhancement")
        else:
            width = 711
            for index, arm in enumerate(arms):
                x = (51, 838)[index]
                title = ("Fixed raster (P0)", "Adaptive (P3)")[index]
                draw_text(draw, (x, 129), title, 28, ("fixed_light", "adaptive_light")[index], bold=True)
                panorama(image, (x, 213, width, round(width / aspect)), arm, at, geom, signal_limit, palette)
            draw_text(draw, (86, 609), "Instantaneous reconstruction MSE [(a.u.)²]", 20, bold=True)
            context = f"r = {arms[0].metadata['target_ratio']:g}  ·  P3 / P0 J/T = {ratio_of(arms):.3f}"
            draw_text(draw, (1548, 134), context, 22, "soft", anchor="rt")
            colorbar(image, (1126, 622, 310, 10), palette, "0", f"{signal_limit:.3g} a.u.",
                     "Synthetic methane enhancement")
            error_curve(image, (86, 665, 1430, 149), arms, at, horizon, error_limit)
        curve_legend(draw)
        yield image


def regime_data(dev_dir):
    source = dev_dir / "summary.csv"
    published_map = dev_dir / "dev_regime_map.png"
    manifest = read_json(dev_dir / "manifest.json")
    if manifest.get("stage") != "development" or not published_map.is_file():
        raise ValueError("Regime animation requires the published development summary and map.")
    with source.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["candidate"] == "P3" and row["reference"] == "P0"]
    if not rows or any(row["study_signature"] != manifest["study_signature"] for row in rows):
        raise ValueError("Development summary has missing cells or a different study signature.")
    cells = defaultdict(dict)
    expected = set(("continuous", "cessation", "moving", "wind_mismatch", "blank"))
    for row in rows:
        scene = row["scenario"]
        key = (float(row["target_time_ratio"]), row["size"])
        if key in cells[scene] or scene not in expected or row["scope"] != "development_only":
            raise ValueError("The development comparison contains unexpected or duplicate cells.")
        percent = float(row["relative_mean_paired_delta_percent"])
        if not np.isfinite(percent) or set(row["paired_seeds"].split()) - set(map(str, range(5))):
            raise ValueError("The development summary has invalid comparison rows.")
        cells[scene][key] = (percent, int(row["pairs"]))
    n = int(manifest["planned_cases"])
    speeds = sorted({r for group in cells.values() for r, _ in group})
    sizes = ("large", "medium", "small")
    order = [(scene, r, size) for r in speeds for size in sizes for scene in SCENES
             if (r, size) in cells.get(scene, {})]
    if set(cells) != expected or len(order) != len(rows) or len(order) != 33:
        raise ValueError("Incomplete development comparison.")
    source_hashes = {p.name: digest(p) for p in (source, published_map, dev_dir / "manifest.json")}
    return cells, order, speeds, sizes, n, source_hashes


def regime_frames(cells, order, speeds, sizes, case_count, hardware):
    values = [abs(percent) for group in cells.values() for percent, _ in group.values()]
    limit = max(1, int(np.ceil(np.quantile(values, .90))))
    ratio = hardware["nominal"]["r_by_half_life_seconds"]
    r6 = float(ratio["6"])
    tile_w, tile_h = 119, 53
    origins = ((48, 148), (561, 148), (1074, 148), (48, 478), (561, 478))
    scene_order = [scene for scene in SCENES if scene in cells]
    for index in range(FRAME_COUNT):
        shown = min(len(order), int((index / FRAME_COUNT) * len(order) / .77) + 1)
        showing = set(order[:shown])
        reveal_hardware = shown == len(order) and index >= round(FRAME_COUNT * .80)
        image, draw = frame_base(
            "Development regime map",
            "Paired P3 versus P0 reconstruction error across speed, plume width and scenario",
            f"{case_count} development runs  ·  {shown} / {len(order)} cells",
        )
        for scene, (x0, y0) in zip(scene_order, origins):
            draw_text(draw, (x0, y0), scene_name(scene), 25, bold=True)
            x_cells, y_cells = x0 + 86, y0 + 49
            for pos, size in enumerate(sizes):
                y = y_cells + tile_h * pos
                draw_text(draw, (x_cells - 12, y + tile_h / 2), size.capitalize(),
                          17, "soft", anchor="rm")
                for column, speed in enumerate(speeds):
                    x = x_cells + tile_w * column
                    key = (speed, size)
                    known = (scene, *key) in showing
                    cell = cells[scene].get(key)
                    color, label = rgb("panel"), ""
                    if known:
                        percent, _ = cell
                        color = tuple(REGIME_CMAP(np.clip(.50 + .50 * percent / limit, 0, 1), bytes=True)[:3])
                        label = f"{percent:+.1f}%"
                    elif cell is None:
                        label = "—"
                    draw.rounded_rectangle((x + 2, y + 2, x + tile_w - 4, y + tile_h - 4),
                                           radius=5, fill=color, outline=rgb("grid"))
                    if label:
                        draw_text(draw, (x + tile_w / 2, y + tile_h / 2), label, 20,
                                  "light" if known else "soft", bold=known, anchor="mm")
            for column, speed in enumerate(speeds):
                x = x_cells + tile_w * (column + .5)
                draw_text(draw, (x, y_cells + len(sizes) * tile_h + 10), f"{speed:g}",
                          16, "soft", anchor="mt")
            draw_text(draw, (x_cells + len(speeds) * tile_w / 2, y_cells + len(sizes) * tile_h + 38),
                      "Full-sweep time ratio, r", 16, "soft", anchor="mt")
            if reveal_hardware:
                log_step = float(np.log(speeds[1] / speeds[0]))
                raw = .5 + float(np.log(r6 / speeds[0])) / log_step
                marker = x_cells + tile_w * np.clip(raw, .02, len(speeds) - .02)
                gold = rgb("adaptive_light")
                draw.line((marker, y_cells - 8, marker, y_cells + len(sizes) * tile_h + 2),
                          fill=gold, width=2)
                draw.polygon([(marker - 5, y_cells - 10), (marker + 5, y_cells - 10),
                              (marker, y_cells - 3)], fill=gold)
        info = (1081, 506)
        draw_text(draw, info, "P3 relative to P0", 24, bold=True)
        colorbar(image, (1084, 575, 385, 16), REGIME_CMAP, f"≤ −{limit}%", f"≥ +{limit}%",
                 "Change in mean J/T")
        draw_text(draw, (1084, 620), "Negative values favor adaptive scanning.", 18, "soft")
        draw_text(draw, (1084, 651), "— indicates an undeclared cell.", 17, "soft")
        if reveal_hardware:
            draw_text(draw, (1084, 698), f"Instrument timing proxy   r = {r6:.2f} at τ = 6 s",
                      19, "adaptive_light", bold=True)
            draw_text(draw, (1084, 733), f"τ = 60 s  ·  r = {ratio['60']:.3f}"
                      f"       τ = 300 s  ·  r = {ratio['300']:.3f}", 17, "soft")
            draw_text(draw, (1084, 761), "The gold line lies beyond the largest tested r.", 15, "soft")
        draw.line((49, 842, 1547, 842), fill=rgb("grid"), width=4)
        draw.line((49, 842, 49 + (1547 - 49) * index / (FRAME_COUNT - 1), 842),
                  fill=rgb("fixed_light"), width=4)
        yield image


def gif_palette():
    entries = list(dict.fromkeys(rgb(value) for value in COLORS))
    for name, count in ((PLUME_CMAP, 86), (AGE_CMAP, 36)):
        samples = mpl.colormaps[name](np.linspace(0, 1, count), bytes=True)[:, :3]
        for i, value in enumerate(samples):
            color = tuple(value.tolist())
            if name == PLUME_CMAP:
                color = blend(rgb("panel"), color, min(.86, np.sqrt(i / (count - 1)) * 1.1))
            entries.append(color)
    entries.extend(tuple(color.tolist()) for color in REGIME_CMAP(np.linspace(0, 1, 40), bytes=True)[:, :3])
    entries.extend(blend(rgb("dark"), rgb("light"), frac) for frac in np.linspace(0, 1, 46))
    palette = Image.new("P", (1, 1))
    padded = entries + [(0, 0, 0)] * (256 - len(entries))
    palette.putpalette([component for color in padded for component in color])
    return palette


def video_frames(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not decode {path.name}.")
    size = tuple(round(capture.get(field)) for field in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = 0
    while capture.grab():
        frames += 1
    capture.release()
    if frames != FRAME_COUNT or size != SIZE or not np.isclose(fps, FPS, atol=.02):
        raise ValueError(f"MP4 verification failed: {frames} frames, {size}, {fps:g} fps.")
    return {"dimensions": size, "decoded_frames": frames, "fps": fps}


def write_gif(frames, path, palette):
    ticks = (100 * np.arange(FRAME_COUNT + 1) / FPS).round().astype(int)
    durations = (10 * np.diff(ticks)).tolist()
    for width in (700, 620, 540, 460, 380):
        size = (width, round(SIZE[1] * width / SIZE[0]))
        target = frames if width == 700 else [
            frame.convert("RGB").resize(size, Image.Resampling.LANCZOS).quantize(
                palette=palette, dither=Image.Dither.NONE,
            ) for frame in frames
        ]
        target[0].save(path, save_all=True, append_images=target[1:], duration=durations,
                       optimize=False, loop=0)
        length = path.stat().st_size
        if length <= GIF_LIMIT_BYTES:
            break
    else:
        raise ValueError(f"GIF exceeds the {GIF_LIMIT_BYTES} B limit.")
    with Image.open(path) as image:
        duration_ms = 0
        n = image.n_frames
        for index in range(n):
            image.seek(index)
            duration_ms += image.info.get("duration", 0)
        if duration_ms != VIDEO_SECONDS * 1000 or image.size != size:
            raise ValueError("GIF duration or size verification failed.")
    return {"dimensions": size, "bytes": length, "decoded_frames": n, "duration_seconds": duration_ms / 1000}


def emit(frames, output, name, source_hashes, details):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{name}-", dir=output) as temporary:
        mp4 = Path(temporary) / f"{name}.mp4"
        gif = Path(temporary) / f"{name}.gif"
        ffmpeg = shutil.which("ffmpeg")
        process, writer = None, None
        if ffmpeg:
            process = subprocess.Popen(
                [ffmpeg, "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "pipe:0",
                 "-an", "-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                 "-movflags", "faststart", str(mp4)],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
            if not writer.isOpened():
                raise ValueError("MP4 encoding is unavailable.")
        palette, gif_frames = gif_palette(), []
        try:
            for frame in frames:
                if process:
                    process.stdin.write(frame.tobytes())
                else:
                    writer.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
                gif_frames.append(frame.resize((700, 394), Image.Resampling.LANCZOS).quantize(
                    palette=palette, dither=Image.Dither.NONE,
                ))
        finally:
            if writer is not None:
                writer.release()
            if process is not None:
                try:
                    process.stdin.close()
                finally:
                    result = process.wait()
                if result != 0:
                    raise ValueError(f"FFmpeg encoding failed: {process.stderr.read().decode(errors='replace')}.")
        if len(gif_frames) != FRAME_COUNT:
            raise ValueError("Renderer returned an incomplete frame sequence.")
        mp4_record = video_frames(mp4)
        mp4_record["codec"] = "H.264" if ffmpeg else "MPEG-4 Part 2"
        mp4_record["duration_seconds"] = VIDEO_SECONDS
        gif_record = write_gif(gif_frames, gif, palette)
        files = {}
        for path, verification in ((mp4, mp4_record), (gif, gif_record)):
            destination = output / path.name
            verification.update({"sha256": digest(path), "path": str(destination.resolve()),
                                 "bytes": path.stat().st_size})
            files[path.suffix[1:]] = verification
            path.replace(destination)
    return {
        "files": files, "source_sha256": source_hashes,
        "renderer_sha256": digest(Path(__file__)), "render_seconds": perf_counter() - started,
        **details,
    }


def replay_path(root, speed, scenario, seed, policy):
    return root / f"{policy}--{speed}--medium--{scenario}--seed-{seed}.json"


def replay_pair(root, speed, scenario, seed):
    return load_pair(*(replay_path(root, speed, scenario, seed, policy) for policy in ("P0", "P3")))


def ratio_of(pair):
    return pair[1].metadata["j_over_t"] / pair[0].metadata["j_over_t"]


def representative(root, speed, scenario, seeds):
    scores = {}
    for seed in sorted(set(seeds)):
        fixed, adaptive = (read_json(replay_path(root, speed, scenario, seed, policy))
                           for policy in ("P0", "P3"))
        scores[seed] = adaptive["j_over_t"] / fixed["j_over_t"]
    center = float(np.mean(list(scores.values())))
    chosen = min(scores, key=lambda seed: (abs(scores[seed] - center), seed))
    return chosen, {"mean_seed_ratio": center, "all_seed_ratios": scores}


def replay_jobs(pair_groups, hardware, hardware_path, selection):
    """Prepare render jobs on the same signal and error scales."""
    if not pair_groups:
        return
    signal_limit, error_limit = limits([pair for pairs in pair_groups.values() for pair in pairs])
    for name, pairs in pair_groups.items():
        sources = {path: sha for pair in pairs for arm in pair for path, sha in arm.input_hashes().items()}
        sources[hardware_path.name] = digest(hardware_path)
        details = {
            "ratios": [ratio_of(pair) for pair in pairs],
            "target_ratios": [pair[0].metadata["target_ratio"] for pair in pairs],
            "scenario": pairs[0][0].metadata["scenario"],
            "seed": pairs[0][0].metadata["seed"],
            "signal_limit": signal_limit,
            "error_limit": error_limit,
            "fixed_limits_across_clips": len(pair_groups) == 2,
            "horizons_seconds": [pair[0].duration for pair in pairs],
        }
        if name == "side_by_side":
            details["seed_selection"] = selection
        frames = replay_frames(pairs, hardware, signal_limit=signal_limit, error_limit=error_limit)
        yield name, frames, sources, details


def replay_render(args, hardware):
    pair_groups, selection = {}, None
    try:
        reference_seed, selection = representative(
            args.recordings, args.drift_speed, args.drift_scenario, args.drift_seeds,
        )
        pair_groups["side_by_side"] = [
            replay_pair(args.recordings, args.drift_speed, args.drift_scenario, reference_seed),
        ]
    except FileNotFoundError:
        if args.only != "fast_vs_slow":
            raise
    try:
        pair_groups["fast_vs_slow"] = [
            replay_pair(args.recordings, speed, "continuous", args.fast_seed) for speed in ("r025", "r1600")
        ]
    except FileNotFoundError:
        if args.only != "side_by_side":
            raise
    return {
        name: emit(frames, args.output, name, sources, details)
        for name, frames, sources, details in replay_jobs(pair_groups, hardware, args.hardware, selection)
        if args.only in ("all", name)
    }


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replays")
    replay.add_argument("--recordings", type=Path, required=True)
    replay.add_argument("--drift-speed", default="r400")
    replay.add_argument("--drift-scenario", default="drift")
    replay.add_argument("--drift-seeds", type=int, choices=range(8), nargs="+", default=list(range(8)))
    replay.add_argument("--fast-seed", type=int, choices=range(5), default=0)
    replay.add_argument("--only", choices=("all", "side_by_side", "fast_vs_slow"), default="all")
    regime = commands.add_parser("regime")
    regime.add_argument("--development", type=Path, required=True)
    args = parser.parse_args()
    hardware = read_json(args.hardware)
    if args.command == "replays":
        result = replay_render(args, hardware)
    else:
        cells, ordered_cells, speeds, sizes, count, sources = regime_data(args.development)
        sources[args.hardware.name] = digest(args.hardware)
        frames = regime_frames(cells, ordered_cells, speeds, sizes, count, hardware)
        record = emit(frames, args.output, "regime_map_build", sources,
                      {"cells": len(ordered_cells), "development_runs": count})
        result = {"regime_map_build": record}
    formatted = json.dumps(result, indent=2)
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)


if __name__ == "__main__":
    main()
