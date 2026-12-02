# Recovery reserve for evidence-gated scanning

The opt-in `full_fov_recovery_reserve_v1_candidate` is P4 in the
[adaptive versus fixed study](studies/adaptive-vs-fixed/DECLARATION.md).
It shares P3's evidence gate, calibrated estimator, startup, physical
instrument, and causal acquisition. The additional decision concerns the
time available for recovery after the proposed focused scan.

## Historical failure

The October half-speed cessation experiment used a 150 s session and ended
the signal at 75 s. The archived `cessation_0.5x_adaptive.json` records one
FULL followed by three FOCUS actions. At the last public planning call, the
time was 83.95 s, the remaining budget was **66.05 s**, and returning home
and completing a FULL scan required **68.50 s**. The planner returned NONE
with reason `incomplete_full_scan_budget`. The archive's role name was P1.

The trace was found in the local October study bundle
`outputs/urap_ml_2026-10-07/study_001/runs/cessation_0.5x_adaptive.json`.
Its SHA-256 is
`4701eeb0f1f352ef96e2467867ca19aed8ae3d384b3d3456af29a0e6eff4b180`.
The figures above are from the last planning event in that trace.
Recompilation from its final pose and exposure clock yields the same
68.50 s, with 640 planned readings and a 2.45 s shortfall against the
session deadline.

## Rule

After P3 selects a feasible FOCUS path, compile one complete FULL from the
planned focus endpoint using `compile_physical_scan`. The compilation starts
at the expected focus receipt time, uses its last scheduled sample's detector
clock, and includes the required return to the declared home position. Let
`L` be the configured delivery delay plus completion overrun. Accept the
FOCUS when

```text
focus duration + L + compiled recovery duration + L + reserve_seconds <= remaining
```

Equality is admissible with the loop's physical budget tolerance. If the
inequality fails, use the existing FULL fallback with reason
`recovery_reserve_insufficient`. A recovery fallback that cannot itself fit
returns an explicit NONE with the same reason and the required duration.
The comparison uses the predicted pose and declared latencies. Operational
deviations from the planned scan are outside this guarantee.

The reserve is a property of the versioned policy session. The study
declares **5 s** for development. A comparison of 0, 5 and 10 s is deferred
until the scheduled development matrix completes. The existing P3 session,
settings schema and default policy identity retain their previous contract.
