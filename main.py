#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in and writes a ranked list of at most
10 eligible game ids (visits < 25,000) to /output/<id>.out.

Model
-----
A logistic regression fitted on the 12 public practice snapshots (3 quiet,
3 normal, 3 viral, 3 no-breakout weeks).  Each game is reduced to a robust
log-linear fit of its daily visits:

* spike days (a day more than 2.5x its fitted trend value, e.g. a one-day
  viral burst that fades) are dropped iteratively before fitting, so a spike
  inflates neither the game's level nor its growth slope;
* the fitted level at the snapshot day and the fitted daily growth slope
  (shrunk towards 0 for short histories, capped at +0.20/day) are the main
  signals, together with the favorites share, the average session length,
  total visits, days since release and the length of the observed history.

The week type is read from the data itself: the median daily-growth slope of
the established games (visits >= 25,000) separates the four kinds of week
(no-breakout weeks sit near -0.023, quiet near -0.008, normal near 0.000,
viral near +0.027).  The output policy follows it: in a no-breakout-like
week output nothing; in a quiet week keep the list short (3) and strict; in
a normal week take the top 4; in a viral week take the top 10 and fill any
empty slots with first-day games (a lottery ticket that costs nothing there,
because the score denominator is already maxed out by the many breakouts).

Pure standard library, deterministic: no randomness, no clock, no network.
Runs in well under a second per snapshot.
"""

import json
import math
import os
import statistics
import sys

# --- fitted logistic-regression weights (fit on the 12 practice snapshots) ---
# Feature order (index 0 is the intercept, never standardised):
#   1 log(level)  2 slope  3 slope^2  4 fav share  5 log(session min)
#   6 log(visits)  7 log(days since release)  8 history/14  9 platform drift
#   10 established-games median slope  11 spike seen  12 log-fit residual std
W = [-5.945681, 1.338182, 0.881784, 0.082847, 0.383923, 0.456219, 0.527695,
     -0.099545, 0.024145, -0.048135, 0.688418, -0.819383, 0.022681]
MU = [4.573591, 0.008664, 0.002364, 0.052418, 2.46058, 8.114469, 3.65451,
      0.870121, 0.025977, -0.000961, 0.105587, 0.165747]
SD = [1.530485, 0.047842, 0.004781, 0.029674, 0.619782, 1.268941, 1.503478,
      0.265322, 0.022066, 0.018762, 0.307309, 0.072316]

SHRINK_K = 5.0      # slope shrinkage for short histories: s * n_used/(n_used+5)
SLOPE_CAP = 0.20    # fitted daily growth is capped at +20%/day
SLOPE_FLOOR = -0.05
SPIKE_RATIO = 2.5   # a day >2.5x its fitted value is treated as a spike

# Week-type cut on the established-games median daily slope.
NONE_CUT = -0.015   # below: a week where nothing breaks out -> empty list
QUIET_CUT = -0.005  # below: quiet week
NORMAL_CUT = 0.015  # below: normal week; at/above: viral week

# (probability threshold, max picks) per week type.
POLICY = {
    "quiet": (0.15, 3),
    "normal": (0.20, 4),
    "viral": (0.05, 10),
}


def _ols(xs, ys):
    """Least-squares line through (xs, ys); returns (intercept, slope)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return my, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    return my - slope * mx, slope


def robust_fit(daily):
    """Robust log-linear fit of a game's daily visits.

    Returns (level, slope, n_used, resid_std, n_spike) where level is the
    fitted value at the last day.  Spike days are dropped iteratively.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if not pts:
        return 0.0, 0.0, 0, 0.0, 0
    if len(pts) == 1:
        return math.exp(pts[0][1]), 0.0, 1, 0.0, 0
    keep = pts[:]
    n_spike = 0
    for _ in range(4):
        a, b = _ols([x for x, _ in keep], [y for _, y in keep])
        cut = math.log(SPIKE_RATIO)
        new_keep = [(x, y) for x, y in keep if y - (a + b * x) <= cut]
        dropped = len(keep) - len(new_keep)
        n_spike += dropped
        keep = new_keep
        if dropped == 0 or len(keep) < 2:
            break
    if len(keep) < 2:
        vals = sorted(math.exp(y) for _, y in pts)
        return vals[len(vals) // 2], 0.0, len(pts), 0.0, n_spike
    a, b = _ols([x for x, _ in keep], [y for _, y in keep])
    level = math.exp(a + b * (len(daily) - 1))
    resid = [y - (a + b * x) for x, y in keep]
    rs = math.sqrt(sum(r * r for r in resid) / len(resid))
    return level, b, len(keep), rs, n_spike


def week_features(games):
    """Platform drift and the established-games median daily slope."""
    n_days = len(games[0]["daily_visits"]) if games else 0
    if n_days == 0:
        return 0.0, 0.0
    totals = []
    for i in range(n_days):
        totals.append(sum(g["daily_visits"][i] for g in games))
    drift = _ols(list(range(n_days)),
                 [math.log(max(t, 1)) for t in totals])[1]
    slopes = []
    for g in games:
        if g["visits"] >= 25000:
            d = g["daily_visits"]
            slopes.append(_ols(list(range(len(d))),
                               [math.log(max(v, 1)) for v in d])[1])
    med = statistics.median(slopes) if slopes else 0.0
    return drift, med


def breakout_prob(game, drift, med_slope):
    """Fitted P(game breaks out) and its robust level / history length."""
    daily = game["daily_visits"]
    level, slope, n_used, rs, n_spike = robust_fit(daily)
    nz = sum(1 for v in daily if v > 0)
    visits = game["visits"]
    fav = game["favorites"] / visits if visits else 0.0
    sess = game["avg_session_min"]
    dsr = game["days_since_release"]
    # Shrink the slope towards 0 for short histories, then cap it.
    s = slope * n_used / (n_used + SHRINK_K) if n_used else 0.0
    s = max(SLOPE_FLOOR, min(SLOPE_CAP, s))
    x = [1.0,
         math.log(max(level, 1.0)),
         s,
         s * s,
         fav,
         math.log(max(sess, 0.1)),
         math.log(max(visits, 1)),
         math.log(max(dsr, 1)),
         min(nz, 14) / 14.0,
         drift,
         med_slope,
         1.0 if n_spike > 0 else 0.0,
         min(rs, 1.0)]
    z = W[0]
    for i in range(1, 13):
        z += W[i] * (x[i] - MU[i - 1]) / SD[i - 1]
    if z >= 0:
        p = 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    else:
        ez = math.exp(z) if z > -700 else 0.0
        p = ez / (1.0 + ez)
    return p, level, nz


def rank(snapshot):
    games = snapshot.get("games", [])
    drift, med_slope = week_features(games)
    if med_slope < NONE_CUT:
        return []
    if med_slope < QUIET_CUT:
        threshold, max_picks = POLICY["quiet"]
    elif med_slope < NORMAL_CUT:
        threshold, max_picks = POLICY["normal"]
    else:
        threshold, max_picks = POLICY["viral"]
    scored = []
    all_ranked = []
    day_one = []
    seen = set()
    for g in games:
        gid = g["id"]
        if gid in seen or g["visits"] >= 25000:
            continue
        seen.add(gid)
        p, level, nz = breakout_prob(g, drift, med_slope)
        if level <= 0:
            continue
        if nz == 1:
            day_one.append((level, gid))
        else:
            all_ranked.append((p, gid))
            if p >= threshold:
                scored.append((p, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    all_ranked.sort(key=lambda t: (-t[0], t[1]))
    picks = [gid for _, gid in scored[:max_picks]]
    if med_slope >= NORMAL_CUT:
        # Viral week: fill spare slots with first-day games.  The score
        # denominator is already maxed out by the many breakouts, so a
        # lottery ticket at the bottom costs nothing and sometimes hits.
        day_one.sort(key=lambda t: (-t[0], t[1]))
        for level, gid in day_one:
            if len(picks) >= 10:
                break
            if level >= 300:
                picks.append(gid)
    if not picks and len(all_ranked) + len(day_one) <= 3:
        # Tiny snapshot (e.g. the brief's example): take the best we have.
        if all_ranked:
            picks = [all_ranked[0][1]]
        elif day_one:
            day_one.sort(key=lambda t: (-t[0], t[1]))
            picks = [day_one[0][1]]
    return picks[:10]


def main():
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        return 0
    if not names:
        return 0
    in_name = names[0]
    in_path = os.path.join(in_dir, in_name)
    out_name = in_name[:-3] + ".out"
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    except (OSError, ValueError):
        snapshot = {"games": []}
    picks = rank(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")))
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
