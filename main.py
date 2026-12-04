#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
likeliest first) to /output/<id>.out. Stdlib only, deterministic, no network.

Method: a logistic-regression forecaster over 26 per-game features (the
two-week daily-visits trend and its shape, spike detection, favorites
share, session length, age, and the recent level against the daily rate a
breakout needs). The weights were fitted on the kit's 12 public practice
snapshots. A platform-drift gate spots weeks where nothing breaks out
(the median trend of the established games is deeply negative) and answers
with an empty list there; otherwise the shortlist length maximises the
expected NDCG-style score for the week's estimated breakout count.
"""

import json
import math
import os
import sys

# Logistic-regression weights fitted on the kit's 12 practice snapshots.
# Feature order: recent, s_all, s_first, s_last, s_last3, curv, resid,
# spike, last_ratio, gr, fav, sess, days, visits, need_ratio, upfrac, run,
# cv, last7, last1, max7, min7, ratio_last7_early, zeros, log_recent,
# log_last.
MU = [297.298065, 0.123526, 0.089476, 0.179148, 0.171536, 0.089672,
      0.580957, 2.134434, 1.071303, 0.134876, 0.052467, 13.89871,
      97.71957, 6150.114409, 0.099921, 0.430046, 0.748817, 0.473953,
      252.358402, 325.592258, 544.504946, 114.12172, 47.610795, 2.068387,
      4.681772, 4.696691]
SD = [470.449506, 0.204319, 0.289387, 0.414739, 0.73395, 0.537556,
      0.628354, 2.733557, 0.423574, 1.363224, 0.029847, 7.748136,
      130.055692, 6380.040893, 0.167301, 0.179721, 1.101965, 0.528077,
      351.658019, 647.820664, 1016.830383, 190.431721, 170.966605,
      4.02776, 1.589163, 1.614792]
W = [0.182931, -0.234609, 0.677012, 0.585786, -0.007333, 0.087488,
     -1.324622, -0.680434, 0.639731, 1.339644, 0.479619, 0.34583,
     -0.96616, 0.039854, 0.092144, -0.030228, 0.082027, -0.490119,
     -0.088389, -0.093221, -1.160945, 0.056326, -0.367879, 0.508939,
     0.896743, 0.978917]
B = -3.092628

WTS = [1.0 / math.log2(i + 1) for i in range(1, 31)]
DRIFT_DEAD = -0.017
RECAL = 10.0


def _slope(xs, ys):
    """Least-squares slope of ys against xs (0.0 when undefined)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(g):
    """The 26 features, in MU/SD/W order, for one game record."""
    d = [float(v) for v in g.get("daily_visits") or []]
    if not d:
        d = [0.0]
    n = len(d)
    ys = [math.log(v + 1.0) for v in d]
    xs = list(range(n))
    s_all = _slope(xs, ys)
    s_first = _slope(xs[:7], ys[:7])
    s_last = _slope(xs[7:], ys[7:])
    s_last3 = _slope(xs[11:], ys[11:])
    icept = sum(ys) / n - s_all * (sum(xs) / n)
    resid = math.sqrt(
        sum((y - (icept + s_all * x)) ** 2 for x, y in zip(xs, ys)) / n)
    recent = sum(d[-3:]) / 3.0
    early = sum(d[:7]) / 7.0
    visits = float(g.get("visits", 0))
    need = (100000.0 - visits) / 30.0
    run = 0
    for i in range(n - 1, 0, -1):
        if d[i] > d[i - 1]:
            run += 1
        else:
            break
    tail = d[-7:]
    m7 = sum(tail) / len(tail)
    cv = (math.sqrt(sum((v - m7) ** 2 for v in tail) / len(tail))
          / max(1.0, m7))
    lo = max(1, n - 7)
    ups = [1.0 if d[i] > d[i - 1] else 0.0 for i in range(lo, n)]
    upfrac = sum(ups) / len(ups) if ups else 0.0
    return [
        recent,
        s_all,
        s_first,
        s_last,
        s_last3,
        s_last - s_first,
        resid,
        max(d) / max(1.0, recent),
        d[-1] / max(1.0, recent),
        math.log(max(1.0, recent) / max(50.0, early)),
        float(g.get("favorites", 0)) / max(1.0, visits),
        float(g.get("avg_session_min", 0.0)),
        float(g.get("days_since_release", 1)),
        visits,
        recent / need if need > 0 else 0.0,
        upfrac,
        float(run),
        cv,
        m7,
        d[-1],
        max(tail),
        min(tail),
        m7 / max(1.0, early),
        float(sum(1 for v in d if v == 0)),
        math.log(max(1.0, recent)),
        math.log(max(1.0, d[-1])),
    ]


def _prob(feat):
    """Breakout probability from the fitted logistic regression."""
    z = B
    for f, m, s, w in zip(feat, MU, SD, W):
        z += w * (f - m) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _drift(games):
    """Median log-trend of the established games (visits >= 25,000).

    The platform drifts up in viral weeks, stays flat in normal weeks,
    drifts down in quiet weeks and is weakest in weeks where nothing
    breaks out, so this median separates the week kinds.
    """
    slopes = []
    for g in games:
        if float(g.get("visits", 0)) >= 25000:
            d = [float(v) for v in g.get("daily_visits") or []]
            if len(d) >= 2:
                ys = [math.log(v + 1.0) for v in d]
                slopes.append(_slope(list(range(len(d))), ys))
    if not slopes:
        return 0.0
    slopes.sort()
    m = len(slopes)
    if m % 2:
        return slopes[m // 2]
    return 0.5 * (slopes[m // 2 - 1] + slopes[m // 2])


def rank_games(games):
    """Rank eligible games by breakout likelihood; return the shortlist."""
    elig = [g for g in games if float(g.get("visits", 0)) < 25000]
    if not elig:
        return []
    drift = _drift(games)
    if drift < DRIFT_DEAD:
        # A week where nothing breaks out: only an empty list scores.
        return []
    scored = [(_prob(_features(g)), str(g.get("id"))) for g in elig]
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift >= 0.02:
        bhat = 15
    elif drift >= 0.005:
        bhat = 7
    else:
        bhat = 4
    best_k, best_v = 0, 0.0
    for k in range(0, min(10, len(scored)) + 1):
        earn = 0.0
        for i in range(k):
            p = scored[i][0]
            pr = p / (p + RECAL * (1.0 - p)) if 0.0 < p < 1.0 else p
            earn += WTS[i] * pr
        denom = sum(WTS[:max(k, bhat)])
        val = earn / denom if denom else 0.0
        if val > best_v:
            best_v, best_k = val, k
    return [gid for _, gid in scored[:best_k]]


def _find_paths(argv):
    """Input/output paths: argv, else the mounted /input + /output pair."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    in_dir = "/input"
    out_dir = "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if names:
        stem = names[0][:-3]
        return os.path.join(in_dir, names[0]), os.path.join(out_dir, stem + ".out")
    return None, None


def main(argv):
    in_path, out_path = _find_paths(argv)
    if in_path is None:
        data = json.load(sys.stdin)
        games = data.get("games", []) if isinstance(data, dict) else []
        sys.stdout.write(json.dumps({"ranked": rank_games(games)}) + "\n")
        return 0
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    games = data.get("games", []) if isinstance(data, dict) else []
    ranked = rank_games(games)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
