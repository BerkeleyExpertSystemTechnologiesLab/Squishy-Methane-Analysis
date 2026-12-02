"""Record compact visualization knots during an opt-in run."""

from pathlib import Path

import numpy as np

import plume_focus.full_fov_execution as execution
from plume_focus.signal_belief import grid_positions
from plume_focus.sensing_counterfactual import OnlineLoss, predicted_mean


def observed_run(config, truth, deadline, capture):
    """Guard the scoring clock and optionally save causal display states."""
    snapshots = {name: [] for name in ("times", "truth", "mean", "age")}
    if capture:
        source = config.build_source()
        shape = (60, 120)
        points = grid_positions(shape)
        stride = max(1, round(len(truth.times) / 72))

    class ObservedLoss(OnlineLoss):
        def before(self, controller, available_at):
            deadline()
            first = self.index
            super().before(controller, available_at)
            if not capture:
                return
            for index in range(first, self.index):
                if index % stride and index != len(truth.times) - 1:
                    continue
                t = float(truth.times[index])
                visits = controller.visit_times
                snapshots["times"].append(t)
                snapshots["truth"].append(source.signal_at(np.full(len(points), t), points).reshape(shape))
                snapshots["mean"].append(predicted_mean(controller, t).reshape(config.model.grid_shape))
                snapshots["age"].append(np.where(visits >= 0, np.maximum(0, t - visits), np.nan))

    original = execution.OnlineLoss
    try:
        execution.OnlineLoss = ObservedLoss
        record = execution.run_full_fov(config, truth=truth, reuse_clean_readings=True)
    finally:
        execution.OnlineLoss = original

    if not capture:
        return record, None
    knots = {name: np.asarray(values, dtype=np.float32) for name, values in snapshots.items()}
    knots["error_times"] = truth.times
    knots["error_values"] = np.array([row["map_mse"] for row in record["quadrature_samples"]])
    return record, knots


def write_knots(path: Path, values):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def scanner_trace(record):
    scans = []
    for scan in record["scans"]:
        plan = dict(scan["plan"])
        if (samples := plan.pop("samples")):
            plan["footprint"] = samples[0]["footprint"]
        scans.append({"plan": plan, "receipt": scan["receipt"]})
    terminal = record["events"][-1]
    return {
        "scans": scans,
        "terminal": terminal if terminal["operation"] == "plan_next" else None,
        "signal_units": record["configuration"]["session"]["model"]["signal_units"],
    }
