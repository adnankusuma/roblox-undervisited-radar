#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

For every snapshot file in the input directory this program scores each
eligible game (total visits under 25,000) with an ensemble fitted
offline on the twelve public practice snapshots, then writes the list
of games it expects to pass 100,000 visits within the next 30 days,
likeliest first. The pick list is chosen to maximise the expected
contest score, which includes answering with an empty list for a week
where nothing is likely to break out.

The ensemble blends a binned gradient-boosted tree ensemble with a
logistic model, both over per-game trajectory features plus features
describing the snapshot's week as a whole. Pure Python standard
library, deterministic, no network.
"""
import bisect
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_BELOW = 25000
TARGET = 100000
DCG = [1.0 / math.log2(i + 2) for i in range(10)]

GAME_KEYS = [
    "log_visits", "fav_rate", "sess_min", "log_age",
    "log_recent1", "log_recent3", "log_recent7",
    "trend_all", "trend_late", "log_week_growth", "log_accel",
    "peak_ratio", "fade_ratio", "volatility", "rising_days",
    "silent_start", "dead_days", "log_headroom_rate", "log_projection",
    "engagement",
]
WEEK_KEYS = [
    "wk_drift_all", "wk_drift_big", "wk_drift_small",
    "wk_hot_share", "wk_mean_trend", "wk_mean_growth", "wk_third_level",
]
ALL_KEYS = GAME_KEYS + WEEK_KEYS


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _lin_slope(values):
    """Least-squares slope of log1p(values) against day index."""
    n = len(values)
    if n < 2:
        return 0.0
    logs = [math.log(v + 1.0) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(logs) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(logs):
        dx = i - mean_x
        num += dx * (y - mean_y)
        den += dx * dx
    return num / den if den > 0 else 0.0


def game_features(game):
    daily = game["daily_visits"]
    n = len(daily)
    visits = game["visits"]

    recent1 = daily[-1]
    recent3 = _mean(daily[-3:])
    recent7 = _mean(daily[-7:])
    if n >= 14:
        early7 = _mean(daily[:7])
    else:
        early7 = _mean(daily[: max(1, n // 2)])
    before_recent = _mean(daily[-7:-3]) if n >= 7 else recent3

    trend_all = _lin_slope(daily)
    trend_late = _lin_slope(daily[n // 2:])

    window7 = daily[-7:]
    ordered = sorted(window7)
    median7 = ordered[len(ordered) // 2]
    rising = sum(1 for i in range(n - 6, n) if daily[i] > daily[i - 1])
    silent = 0
    for v in daily:
        if v == 0:
            silent += 1
        else:
            break
    dead = sum(1 for v in window7 if v == 0)

    peak = (max(window7) / median7) if median7 > 0 else 9.0
    fade = (max(window7) / recent3) if recent3 > 0 else 9.0
    if recent7 > 0:
        var = _mean([(v - recent7) ** 2 for v in window7])
        vol = math.sqrt(var) / recent7
    else:
        vol = 0.0

    still_needed = TARGET - visits
    daily_rate_needed = still_needed / 30.0
    if daily_rate_needed > 0:
        headroom = math.log(recent7 / daily_rate_needed + 1e-9)
    else:
        headroom = 0.0

    growth = math.exp(max(-0.05, min(0.12, trend_all)))
    projected = visits + sum(recent3 * growth ** k for k in range(30))

    fav_rate = (game["favorites"] / visits) if visits else 0.0
    sess = game["avg_session_min"]

    return {
        "log_visits": math.log(visits + 1.0),
        "fav_rate": fav_rate,
        "sess_min": sess,
        "log_age": math.log(game["days_since_release"]),
        "log_recent1": math.log(recent1 + 1.0),
        "log_recent3": math.log(recent3 + 1.0),
        "log_recent7": math.log(recent7 + 1.0),
        "trend_all": trend_all,
        "trend_late": trend_late,
        "log_week_growth": math.log((recent7 + 1.0) / (early7 + 1.0)),
        "log_accel": math.log((recent3 + 1.0) / (before_recent + 1.0)),
        "peak_ratio": peak,
        "fade_ratio": fade,
        "volatility": vol,
        "rising_days": rising,
        "silent_start": silent,
        "dead_days": dead,
        "log_headroom_rate": headroom,
        "log_projection": math.log(projected),
        "engagement": fav_rate * sess,
    }


def _drift(games, ndays):
    """Ratio of mean daily platform visits, second half vs first half."""
    half = ndays // 2
    if half == 0 or not games:
        return 1.0
    totals = [0.0] * ndays
    for g in games:
        dv = g["daily_visits"]
        for d in range(ndays):
            totals[d] += dv[d]
    first = sum(totals[:half])
    second = sum(totals[half:])
    if first <= 0:
        return 1.0
    return (second / (ndays - half)) / (first / half)


def week_features(games, eligible_feats):
    ndays = len(games[0]["daily_visits"]) if games else 14
    small = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    big = [g for g in games if g["visits"] >= ELIGIBLE_BELOW]
    m = max(1, len(eligible_feats))
    levels = sorted((f["log_headroom_rate"] for f in eligible_feats),
                    reverse=True)
    if len(levels) >= 3:
        third = levels[2]
    elif levels:
        third = levels[-1]
    else:
        third = 0.0
    return {
        "wk_drift_all": _drift(games, ndays),
        "wk_drift_big": _drift(big, ndays) if big else 1.0,
        "wk_drift_small": _drift(small, ndays) if small else 1.0,
        "wk_hot_share": sum(1 for f in eligible_feats
                            if f["trend_all"] > 0.15) / m,
        "wk_mean_trend": sum(f["trend_all"] for f in eligible_feats) / m,
        "wk_mean_growth": sum(f["log_week_growth"]
                              for f in eligible_feats) / m,
        "wk_third_level": third,
    }


def snapshot_vectors(snapshot):
    """Return (ids, feature dicts) for the eligible games of a snapshot."""
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    feats = [game_features(g) for g in eligible]
    week = week_features(games, feats)
    for f in feats:
        f.update(week)
    return [g["id"] for g in eligible], feats

def sigmoid(x):
    if x < -30.0:
        return 0.0
    if x > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def predict_probs(model, rows):
    """Blend the tree ensemble and the logistic model per game."""
    keys = model["keys"]
    edges = model["edges"]
    logit = model["logit"]
    w_gbm = model["w_gbm"]
    probs = []
    for f in rows:
        x = [f[k] for k in keys]
        bins = [bisect.bisect_left(edges[k], x[j])
                for j, k in enumerate(keys)]
        p_gbm = 0.0
        for gbm in model["gbms"]:
            s = gbm["base"]
            for tree in gbm["trees"]:
                node = tree
                while "j" in node:
                    node = node["l"] if bins[node["j"]] <= node["thr"] \
                        else node["r"]
                s += gbm["lr"] * node["val"]
            p_gbm += sigmoid(s)
        p_gbm /= len(model["gbms"])
        z = logit["bias"]
        for j in range(len(keys)):
            z += logit["w"][j] * (x[j] - logit["mu"][j]) / logit["sd"][j]
        p_log = sigmoid(z)
        probs.append(w_gbm * p_gbm + (1.0 - w_gbm) * p_log)
    return probs


def pick_count(sorted_probs, ef):
    """How many of the best-first probabilities to submit (0 = empty).

    Compares, for each candidate list length, the expected score of
    that list against the expected score of an empty answer (which
    pays off only when nothing breaks out, scaled by the model's ef).
    """
    if not sorted_probs:
        return 0
    total = sum(sorted_probs)
    est_breakouts = int(min(10, max(1, round(total))))
    p_none = 1.0
    for p in sorted_probs:
        p_none *= (1.0 - p)
    best_k = 0
    best_value = p_none * ef
    gained = 0.0
    denom_cache = {}
    for k in range(1, min(10, len(sorted_probs)) + 1):
        gained += sorted_probs[k - 1] * DCG[k - 1]
        denom_size = max(k, est_breakouts)
        if denom_size not in denom_cache:
            denom_cache[denom_size] = sum(DCG[:denom_size])
        value = gained / denom_cache[denom_size]
        if value > best_value:
            best_value = value
            best_k = k
    return best_k


def answer(snapshot, model):
    ids, feats = snapshot_vectors(snapshot)
    if not ids:
        return []
    probs = predict_probs(model, feats)
    order = sorted(range(len(ids)), key=lambda i: -probs[i])
    sorted_probs = [probs[i] for i in order]
    k = pick_count(sorted_probs, model["ef"])
    return [ids[order[i]] for i in range(k)]

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or (
        sys.argv[1] if len(sys.argv) > 1 else "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or (
        sys.argv[2] if len(sys.argv) > 2 else "/output")
    with open(os.path.join(HERE, "model.json"), "r", encoding="utf-8") as fh:
        model = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = answer(snapshot, model)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()


