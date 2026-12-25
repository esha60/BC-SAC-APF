#!/usr/bin/env python3
"""Summaries and figures from the training logs and evaluation outputs.

    python bc_sac_plots.py --runs runs --eval eval --out figures

Reads   runs/<config>/seed_<s>/{periodic_eval.csv, train_updates.csv}
        eval/<config>/seed_<s>/<Cx>_filter_<on|off>_metrics.json and *_episodes.csv
        eval/autopilot/C1_filter_off_metrics.json        (normalised-return reference)
Writes  figures/*.png and figures/summary.csv / summary.json (mean +- SD over seeds; rates pooled
        over all episodes; steps to 90 % per seed, then averaged).
Nothing is plotted for runs that do not exist; no value is filled in.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wirin.metrics import aggregate, steps_to_fraction

ORDER = ["bc_only", "sac_scratch", "alternating", "no_qfilter", "no_apf", "full"]
LABEL = {"bc_only": "BC-only", "sac_scratch": "SAC from scratch", "alternating": "Alternating BC-SAC",
         "no_qfilter": "Without Q-filter", "no_apf": "Without APF", "full": "BC-SAC-APF"}
# Okabe-Ito order, fixed per configuration (colour follows the configuration, never its rank)
COLOR = dict(zip(ORDER, ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2"]))


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = defaultdict(list)
    for r in rows:
        for k, v in r.items():
            try:
                out[k].append(float(v))
            except (TypeError, ValueError):
                out[k].append(float("nan"))
    return {k: np.asarray(v) for k, v in out.items()}


def runs_by_config(root):
    res = defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(root, "*", "seed_*"))):
        cfg, seed = d.split(os.sep)[-2], int(d.split("seed_")[-1])
        res[cfg][seed] = d
    return res


def band_plot(ax, runs, file, key, ylabel, scale=None):
    drew = False
    for cfg in ORDER:
        curves = []
        for d in runs.get(cfg, {}).values():
            p = os.path.join(d, file)
            if os.path.exists(p):
                t = read_csv(p)
                if key in t and np.isfinite(t[key]).any():
                    y = t[key] / scale if scale else t[key]
                    curves.append((t["step"], y))
        if not curves:
            continue
        n = min(len(c[0]) for c in curves)
        x = curves[0][0][:n]
        Y = np.stack([c[1][:n] for c in curves])
        m = np.nanmean(Y, 0)
        ax.plot(x, m, lw=2, color=COLOR[cfg], label=f"{LABEL[cfg]} (n={len(curves)})")
        if len(curves) > 1:
            sd = np.nanstd(Y, 0, ddof=1)
            ax.fill_between(x, m - sd, m + sd, color=COLOR[cfg], alpha=0.15, lw=0)
        drew = True
    ax.set_xlabel("Training steps")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, lw=0.5)
    if drew:
        ax.legend(fontsize=8, frameon=False)
    return drew


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--eval", default="eval")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = runs_by_config(a.runs)

    ap_ret = None
    ap = os.path.join(a.eval, "autopilot", "C1_filter_off_metrics.json")
    if os.path.exists(ap):
        ap_ret = json.load(open(ap))["mean_return"]
        if ap_ret <= 0:
            print("[plots] autopilot return <= 0: normalised return not defined, skipped")
            ap_ret = None

    figs = [("periodic_eval.csv", "SR", "Success rate (%)", "sr_vs_steps.png", None),
            ("periodic_eval.csv", "CR", "Collision rate (%)", "cr_vs_steps.png", None),
            ("periodic_eval.csv", "mean_return", "Normalised return", "norm_return_vs_steps.png", ap_ret),
            ("periodic_eval.csv", "val_expert_mse", "Expert MSE (validation subset)", "val_mse_vs_steps.png", None),
            ("train_updates.csv", "zeta", "BC weight zeta", "zeta.png", None),
            ("train_updates.csv", "pass_rate", "Q-filter pass rate", "q_filter_pass_rate.png", None),
            ("train_updates.csv", "lambda_q", "lambda_Q", "lambda_q.png", None),
            ("train_updates.csv", "alpha", "Temperature alpha", "alpha.png", None),
            ("train_updates.csv", "actor_loss", "Actor loss", "actor_loss.png", None),
            ("train_updates.csv", "critic_loss", "Critic loss (both critics)", "critic_loss.png", None)]
    for file, key, ylabel, name, scale in figs:
        if key == "mean_return" and scale is None:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        if band_plot(ax, runs, file, key, ylabel, scale):
            save(fig, a.out, name)
        else:
            plt.close(fig)

    # ---- final-evaluation summary (pooled rates; SR mean +- SD over seeds; steps to 90 %)
    summary = []
    for cfg in ORDER + ["full_no_filter"]:
        for cond in ("C1", "C2", "C3", "C4"):
            for filt in ("on", "off"):
                src_cfg = "full" if cfg == "full_no_filter" else cfg
                if cfg == "full_no_filter" and filt == "on":
                    continue
                eps_by_seed = {}
                for f in glob.glob(os.path.join(a.eval, src_cfg, "seed_*", f"{cond}_filter_{filt}_episodes.csv")):
                    seed = int(f.split("seed_")[-1].split(os.sep)[0])
                    with open(f) as fh:
                        rows = list(csv.DictReader(fh))
                    for r in rows:
                        for k in list(r):
                            try:
                                r[k] = float(r[k])
                            except ValueError:
                                pass
                    eps_by_seed[seed] = rows
                if not eps_by_seed:
                    continue
                pooled = [e for v in eps_by_seed.values() for e in v]
                m = aggregate(pooled)
                srs = [100.0 * np.mean([e["outcome"] == "success" for e in v]) for v in eps_by_seed.values()]
                s90 = []
                for seed, d in runs.get(src_cfg, {}).items():
                    pe = os.path.join(d, "periodic_eval.csv")
                    if os.path.exists(pe):
                        t = read_csv(pe)
                        s90.append(steps_to_fraction(t["step"], t["mean_return"] / ap_ret if ap_ret else t["mean_return"]))
                row = {"config": cfg, "condition": cond, "filter": filt, "seeds": len(eps_by_seed), **m,
                       "SR_seed_mean": float(np.mean(srs)),
                       "SR_seed_sd": float(np.std(srs, ddof=1)) if len(srs) > 1 else float("nan"),
                       "steps_to_90_mean": float(np.nanmean(s90)) if s90 else float("nan"),
                       "norm_return": m["mean_return"] / ap_ret if ap_ret else float("nan")}
                summary.append(row)
    if summary:
        keys = list(summary[0].keys())
        with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(summary)
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        c1 = [r for r in summary if r["condition"] == "C1" and r["config"] in ORDER and
              r["filter"] == ("off" if r["config"] == "no_apf" else "on")]
        if c1:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
            for ax, key, lab in ((axes[0], "SR", "Success rate (%)"), (axes[1], "CR", "Collision rate (%)")):
                names = [r["config"] for r in c1]
                ax.bar(range(len(c1)), [r[key] for r in c1], color=[COLOR[n] for n in names], width=0.6)
                ax.set_xticks(range(len(c1)))
                ax.set_xticklabels([LABEL[n] for n in names], rotation=30, ha="right", fontsize=8)
                ax.set_ylabel(lab)
                ax.grid(axis="y", alpha=0.25, lw=0.5)
            save(fig, a.out, "ablation_c1.png")
    print(f"[plots] wrote {len(os.listdir(a.out))} files to {a.out}")


if __name__ == "__main__":
    main()
