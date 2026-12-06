"""Roblox breakout radar: rank games under 25k visits most likely to pass 100k
in the next 30 days. Python 3.13, standard library only, deterministic.

Model (fitted on the 12 public practice snapshots):
  1. Platform drift: median log-slope of established games (>=25k visits)
     classifies the week (viral / normal / quiet / no-breakout) and sets the
     list length (10 / 6 / 4 / empty). A week with no breakout scores 1 only
     for an empty list, and any pick scores 0, so the empty call matters.
  2. Duration projection: each game grows at its robust (Theil-Sen) log-slope
     for D days, where D (staying power) grows with favorites share and
     session length, then flattens. A spike (last day far above the recent
     median) is penalised: spikes fade, trends persist.
  3. Logistic P(breakout) on level, early slope, staying power and youth.
  4. Ensemble: average of the two rank percentiles.
"""
import json
import math
import os
import statistics
import sys

# --- fitted logistic weights (fit on the 12 practice snapshots) ---
LG_W = [0.70684, 0.43993, 0.24642, 0.51937, -0.12704, 0.52110,
        0.07500, 0.19647, -0.08844, 0.04838, 0.00481, -0.08031]
LG_B = -4.39809
LG_MU = [4.69669, 4.68177, 0.01629, 0.00635, 0.01559, -3.11345,
         0.69494, -0.71455, 0.68454, 1.61079, 0.80594, 0.05634]
LG_SD = [1.61479, 1.58916, 0.10113, 0.10487, 0.15212, 0.59820,
         0.38741, 0.31635, 1.72494, 1.21435, 0.13163, 0.23058]

# --- projection parameters ---
DECAY = 0.97
BASE_DUR = 12.0
FAV_K = 120.0
SESS_K = 1.5
SPIKE_THR = 1.5


def log_slope(vals):
    """OLS slope of log(max(1, v)) over consecutive days."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(max(1.0, float(v))) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n)) or 1.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def theil_sen(pairs):
    """Median pairwise log-slope over (day_index, value) pairs."""
    if len(pairs) < 2:
        return 0.0
    sl = []
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            dx = pairs[b][0] - pairs[a][0]
            if dx:
                sl.append((math.log(pairs[b][1]) - math.log(pairs[a][1])) / dx)
    sl.sort()
    return sl[len(sl) // 2]


def fit_level(pairs, last_day):
    """Trend-fitted daily level at last_day from log-linear fit on nonzero days."""
    if not pairs:
        return 1.0
    if len(pairs) == 1:
        return float(pairs[0][1])
    xs = [p[0] for p in pairs]
    ys = [math.log(p[1]) for p in pairs]
    m = len(pairs)
    mx = sum(xs) / m
    my = sum(ys) / m
    den = sum((x - mx) ** 2 for x in xs) or 1.0
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ic = my - sl * mx
    return math.exp(ic + sl * last_day)


def game_features(g):
    d = g["daily_visits"]
    n = len(d)
    visits = g["visits"]
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    nz_vals = [v for _, v in nz]
    last = d[-1] if n else 0
    last3 = sum(d[-3:]) / 3.0 if n else 0.0
    prev = (sum(d[-10:-3]) / 7.0 if n >= 10
            else sum(d[:-3]) / max(1, n - 3))
    fav = g["favorites"] / max(1, visits)
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    med7 = statistics.median(d[-7:]) if n >= 7 else statistics.median(d) if n else 1.0
    spike = last / max(1.0, med7)
    ts = theil_sen(nz)
    lvl = fit_level(nz, n - 1)
    lg_x = [
        math.log(max(1.0, float(last))),
        math.log(max(1.0, last3)),
        log_slope(nz_vals),
        log_slope(nz_vals[:7]) if len(nz_vals) >= 2 else 0.0,
        log_slope(nz_vals[-7:]),
        math.log(max(0.005, fav)),
        sess / 20.0,
        -math.log(max(1, age)) / 5.0,
        math.log(max(1.0, last3)) - math.log(max(1.0, prev)),
        max(d[-3:]) / max(1.0, sum(d[-7:]) / 7.0),
        math.log(max(1.0, float(visits))) / 10.0,
        1.0 if len(nz) <= 2 else 0.0,
    ]
    return {
        "age": age, "fav": fav, "sess": sess, "visits": visits,
        "lvl": lvl, "ts": ts, "spike": spike, "lg_x": lg_x,
    }


def logreg_p(x):
    z = LG_B + sum(w * (xi - mu) / sd
                   for w, xi, mu, sd in zip(LG_W, x, LG_MU, LG_SD))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def projection(f):
    """Projected total visits after 30 days: growth at Theil-Sen slope for
    D days (staying power from favorites share and session length), then flat."""
    r = min(0.45, max(0.0, f["ts"]))
    dur = BASE_DUR + FAV_K * max(0.0, f["fav"] - 0.05) \
        + SESS_K * max(0.0, f["sess"] - 14.0)
    dur = min(30.0, max(5.0, dur))
    base = f["lvl"]
    total = f["visits"]
    for t in range(1, 31):
        if t <= dur:
            daily = base * ((1.0 + r) ** t) * (DECAY ** t)
        else:
            daily = base * ((1.0 + r) ** dur) * (DECAY ** dur) \
                * (0.995 ** (t - dur))
        if daily > base * 15.0:
            daily = base * 15.0
        total += daily
    if f["spike"] > SPIKE_THR:
        total /= math.sqrt(f["spike"] - 0.5)
    return total


def platform_drift(games):
    """Median log-slope of established games (>=25k visits); falls back to
    all games, then 0. Positive = platform drifting up (viral week)."""
    def slope_of(g):
        return log_slope([v for v in g["daily_visits"] if v > 0])
    est = sorted(slope_of(g) for g in games if g["visits"] >= 25000)
    if not est:
        est = sorted(slope_of(g) for g in games)
    if not est:
        return 0.0
    return est[len(est) // 2]


def list_length(drift):
    if drift < -0.018:
        return 0
    if drift < -0.005:
        return 4
    if drift < 0.015:
        return 6
    return 10


def rank_percentile(vals):
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    pct = [0.0] * len(vals)
    for rank, i in enumerate(order):
        pct[i] = 1.0 - rank / max(1, len(vals) - 1)
    return pct


def solve(snapshot):
    games = snapshot["games"]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    k = list_length(platform_drift(games))
    if k == 0:
        return []
    feats = [game_features(g) for g in elig]
    proj = [projection(f) for f in feats]
    prob = [logreg_p(f["lg_x"]) for f in feats]
    comb = [0.5 * a + 0.5 * b
            for a, b in zip(rank_percentile(proj), rank_percentile(prob))]
    order = sorted(range(len(elig)), key=lambda i: (-comb[i], elig[i]["id"]))
    return [elig[i]["id"] for i in order[:k]]


def main():
    # Input: argv[1] (else the single *.in under /input). Output: argv[2]
    # (else /output/<same id>.out).
    if len(sys.argv) >= 2:
        in_path = sys.argv[1]
    else:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        in_path = os.path.join("/input", ins[0]) if ins else "/input/input.in"
    if len(sys.argv) >= 3:
        out_path = sys.argv[2]
    else:
        base = os.path.basename(in_path)
        cid = base[:-3] if base.endswith(".in") else base
        out_path = os.path.join("/output", cid + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = solve(snapshot)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
