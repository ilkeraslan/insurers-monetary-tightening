"""Figure 3 (households), Figure 4 (surrender rate and policy rate) and Figure 5 (French market)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from households import SAMPLES, W_HH, average

O, BLUE = "../results/", "#1f4e79"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Figure 3: households' life insurance after a tightening
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True)
for ax, (title, weights) in zip(axes, [("Countries weighted equally", None), ("Countries weighted by size", W_HH)]):
    for sample, colour, style in (("1999-2014", "0.45", "--"), ("2015-2025", BLUE, "-")):
        b, s = np.array([average("hh_F62", h, SAMPLES[sample], weights) for h in range(9)]).T
        ax.fill_between(range(9), b - 1.645 * s, b + 1.645 * s, color=colour, alpha=0.17, lw=0)
        ax.plot(range(9), b, color=colour, ls=style, lw=1.6, label=sample.replace("-", "\u2013"))
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Quarters after the shock")
axes[0].set_ylabel("Per cent of households'\nfinancial assets")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(O + "fig_households.pdf")

# Figure 4: surrender rate and policy rate
rate = pd.read_csv("../data/deposit_facility_rate.csv", parse_dates=["date"]).set_index("date")["deposit_facility_rate"]
rate = rate.reindex(pd.date_range("2009-05-13", "2025-12-31")).ffill()
policy = rate.groupby(rate.index.year).mean()
d = pd.read_csv("../data/surrenders_eiopa.csv")
base = d[d["year"].between(2017, 2021)].groupby("area")["life_provisions_eur_m"].mean()
d["rate"] = 100 * d["surrenders_eur_m"] / d["area"].map(base)
d["policy"] = d["year"].map(policy)
d = d[d["year"] >= 2018]
total = 100 * d.groupby("year")["surrenders_eur_m"].sum() / base.sum()
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.2))
x = policy.loc[2018:2025]
slope, level = np.polyfit(x, total, 1)
grid = np.array([-0.7, 4])
a.plot(grid, level + slope * grid, color="0.45", lw=1.2)
a.scatter(x, total, color=BLUE, s=22, zorder=3)
for year, offset in {2022: (5, -9), 2023: (-24, 4), 2024: (-6, -13), 2025: (5, -9)}.items():
    a.annotate(year, (x[year], total[year]), xytext=offset, textcoords="offset points", fontsize=8)
a.annotate("2018\u20132021", (x[2018], total[2018]), xytext=(6, -8), textcoords="offset points", fontsize=8)
a.set_xlabel("Policy rate (per cent)")
a.set_ylabel("Surrender rate (per cent)")
slopes = []
for area, g in d[~d["area"].isin(["MT", "HR"])].dropna(subset=["rate"]).groupby("area"):
    X = np.column_stack([np.ones(len(g)), g["policy"]])
    c = np.linalg.lstsq(X, g["rate"], rcond=None)[0]
    e = g["rate"] - X @ c
    s = np.sqrt((e @ e) / (len(g) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    slopes.append((area, c[1], 2.447 * s))   # 97.5 per cent quantile of t with six degrees of freedom
slopes = pd.DataFrame(slopes, columns=["area", "b", "half"]).sort_values("b").reset_index(drop=True)
b.errorbar(slopes["b"], slopes.index, xerr=slopes["half"], fmt="o", color=BLUE, ms=4, lw=1.2)
b.axvline(0, color="0.4", lw=0.6, ls="--")
b.set_yticks(slopes.index, slopes["area"], fontsize=7.5)
b.set_xlabel("Change in the surrender rate per point\nof the policy rate (percentage points)")
fig.tight_layout()
fig.savefig(O + "fig_policy.pdf")

# Figure 5: French market
f = pd.read_csv("../data/france_acpr.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.8))
a.plot(f["year"], f["rate_euro_funds"], "o-", color=BLUE, ms=4, label="Euro funds")
a.plot(f["year"], f["rate_unit_linked"], "s-", color="#c55a11", ms=4, label="Unit-linked contracts")
a.set_ylabel("Surrender rate (per cent)")
b.plot(f["year"], f["credited_rate"], "o-", color=BLUE, ms=4, label="Credited rate")
b.plot(f["year"], f["oat_10y"], "--", color="#3a7d34", label="Ten-year yield")
b.plot(f["year"], f["year"].map(policy), ":", color="#6a4c93", lw=1.6, label="Policy rate")
b.set_ylabel("Per cent")
for ax in (a, b):
    ax.set_xticks([2012, 2015, 2018, 2021, 2025])
    ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(O + "fig_france.pdf")
