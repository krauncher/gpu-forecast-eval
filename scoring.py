"""How a forecast field is compared with its expected value — shared by
run.py (one task) and report.py (all tasks)."""

PARAMS_TOL = 0.25                              # params_billions within +/-25 %
_NORM = {"precision": lambda v: v or "fp32"}   # no precision in the code is fp32

# The reference card of the ladder (compute_ratio 1.0 by definition).
REFERENCE_GPU = "rtx_6000_blackwell"

# Measured values and the ladder: scored by their error, not pass / fail.
MEASURED = ("reference_sec", "min_vram_gb", "compute_ratio", "anchor_compute_sec")


FIELD_NEAR = 0.10                              # a numeric field off by less than 10 %: warning
FIELDS_GOOD, FIELDS_WARN = 0.95, 0.85          # share of matching fields: good / warning, below: critical


def field_status(field: str, want, got) -> str:
    """good when it matches; warning when a numeric value is off by less than
    FIELD_NEAR of the expected one; critical otherwise. Only good counts as a match."""
    if matches(field, want, got):
        return "good"
    num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (want, got))
    if num and want and abs(got - want) < FIELD_NEAR * abs(want):
        return "warning"
    return "critical"


def matches(field: str, want, got) -> bool:
    """Pass / fail of a classification / assay field."""
    if field == "params_billions":
        return got is not None and abs(got - want) <= PARAMS_TOL * want
    n = _NORM.get(field, lambda v: v)
    return n(want) == n(got)


def ladder_pairs(meas: dict, got: dict | None) -> dict[str, tuple[float, float | None]]:
    """gpu_id -> (measured ratio, forecast ratio) for a measurement set.

    A set's compute_ratio is relative to the reference card unless it names an
    `anchor_gpu` (a published benchmark seldom ran on the reference card): then
    the measured values are relative to that GPU, and the forecast is put on
    the same footing (forecast[g] / forecast[anchor]). Without the anchor in
    the forecast nothing is comparable.
    """
    exp, got = meas.get("compute_ratio") or {}, got or {}
    anchor = meas.get("anchor_gpu")
    if anchor:
        if not got.get(anchor):
            return {g: (r, None) for g, r in exp.items()}
        return {g: (r, got[g] / got[anchor] if g in got else None) for g, r in exp.items()}
    return {g: (r, got.get(g)) for g, r in exp.items()}


def anchor_time(meas: dict, got: dict) -> tuple[float, float] | None:
    """(measured, forecast) compute time on the set's anchor GPU, seconds.

    Measured: `anchor_compute_sec` of the set (a published benchmark gives it
    as work / throughput). Forecast: the service's compute time on the
    reference card times its own ratio for the anchor GPU. None when either
    side is missing. A set whose time is the whole task run (`anchor_time_kind`
    "compute_phase": host work such as preprocessing included) is compared with
    the service's whole compute phase, not with the GPU's own time.
    """
    m, anchor = meas.get("anchor_compute_sec"), meas.get("anchor_gpu") or REFERENCE_GPU
    if meas.get("anchor_time_kind") == "compute_phase":
        ref, ratio = got.get("compute_phase_sec"), (got.get("compute_phase_ratio") or {}).get(anchor)
    else:
        ref, ratio = got.get("compute_sec"), (got.get("compute_ratio") or {}).get(anchor)
    if not m or not ref or not ratio:
        return None
    return m, ref * ratio


def host_parts(meas: dict, got: dict) -> list[tuple[str, float, float, float]]:
    """(gpu_id, measured host part, forecast low, forecast high) of the cards whose
    whole call is published (`call_sec`) beside the GPU's own time: host part =
    call_sec[g] - anchor_compute_sec x compute_ratio[g]. The forecast range is the
    same on every card. Empty when the set has no such pair or the service no range."""
    rng, gpu = got.get("host_sec"), meas.get("anchor_compute_sec")
    if not rng or not gpu:
        return []
    return [(g, t - gpu * meas["compute_ratio"][g], rng[0], rng[1])
            for g, t in (meas.get("call_sec") or {}).items()]


# Status of a forecast value against what was measured: "good" (accurate),
# "warning" (a noticeable miss), "critical" (a problem). Thresholds on
# |log(forecast / measured)|; the report states them.
TIME_GOOD, TIME_WARN = 1.10, 1.25      # reference_sec
RATIO_GOOD, RATIO_WARN = 1.15, 1.50    # compute_ratio per GPU
VRAM_OVER_WARN = 1.25                  # forecast / measured peak above this: over-provisioning
VRAM_BOUND_FAR = 0.50                  # forecast below this share of an upper bound: warning
VRAM_CLOSE = (0.90, 1.20)              # forecast / measured peak inside this range: a close hit
VRAM_BELOW = 0.95                      # forecast / measured peak below this: under the peak (OOM risk);
                                       # within 5 % below it is a hit (user, 2026-11-14)


def time_status(forecast: float, measured: float) -> str:
    """By the deviation alone. Whether the measurement falls inside the spread
    the service issued is reported beside it: that is the honesty of the
    interval, not the accuracy of the forecast."""
    r = forecast / measured
    e = max(r, 1 / r)
    return "good" if e <= TIME_GOOD else "warning" if e <= TIME_WARN else "critical"


def ratio_status(forecast: float, measured: float) -> str:
    r = forecast / measured
    e = max(r, 1 / r)
    return "good" if e <= RATIO_GOOD else "warning" if e <= RATIO_WARN else "critical"


def vram_status(forecast: float, measured: float) -> str:
    """Below the measured peak (by more than VRAM_BELOW) is an OOM risk; far
    above it, over-provisioning."""
    if forecast < measured * VRAM_BELOW:
        return "critical"
    return "good" if forecast / measured <= VRAM_OVER_WARN else "warning"
