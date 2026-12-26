"""Surrenders and the policy rate, the French market and the stress for surrender risk (Sections 5.3, 5.4 and 7,
Tables 6, 7 and 13). Uses surrenders_eiopa.csv, france_acpr.csv and deposit_facility_rate.csv in data/."""
import pathlib

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

HERE = pathlib.Path(__file__).parent.parent / "data"

changes = pd.read_csv(HERE / "deposit_facility_rate.csv", parse_dates=["date"]).set_index("date")["deposit_facility_rate"]
daily = changes.reindex(pd.date_range("2009-05-13", "2025-12-31")).ffill()
policy = daily.groupby(daily.index.year).mean()

d = pd.read_csv(HERE / "surrenders_eiopa.csv").sort_values(["area", "year"])
d["policy"] = d["year"].map(policy)
base = d[d["year"].between(2017, 2021)].groupby("area")["life_provisions_eur_m"].mean()
d["base"] = d["area"].map(base)
d["rate"] = 100 * d["surrenders_eur_m"] / d["base"]           # relative to average provisions 2017-2021
d["lagged"] = d.groupby("area")["life_provisions_eur_m"].shift(1)

# --- euro area aggregate ----------------------------------------------------
total = d.groupby("year")[["premiums_eur_m", "surrenders_eur_m", "life_provisions_eur_m"]].sum() / 1000
base_total = total.loc[2017:2021, "life_provisions_eur_m"].mean()
total["share of previous provisions"] = 100 * total["surrenders_eur_m"] / total["life_provisions_eur_m"].shift(1)
total["share of 2017-21 provisions"] = 100 * total["surrenders_eur_m"] / base_total
total["growth"] = 100 * total["surrenders_eur_m"].pct_change()
total["policy rate"] = policy
with_yield = d.dropna(subset=["yield_10y"])
total["yield"] = with_yield.groupby("year").apply(lambda x: np.average(x["yield_10y"], weights=x["base"]), include_groups=False)
print("Euro area, EUR billion and per cent")
print(total.loc[2018:].round(2).to_string())
print(f"Average life provisions 2017-2021: {base_total:,.0f}")


def ols(y, *x):
    X = np.column_stack([np.ones(len(y)), *x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    se = np.sqrt(np.diag(e @ e / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
    return b, se, 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))


a = total.loc[2018:]
y, r, l = (a[k].to_numpy() for k in ("share of 2017-21 provisions", "policy rate", "yield"))
print("\nAggregate regressions (8 years): coefficients, standard errors, R2")
for name, x in (("policy rate", (r,)), ("ten-year yield", (l,)), ("both", (r, l))):
    b, se, r2 = ols(y, *x)
    print(f"  {name:15s}", b.round(3), se.round(3), round(r2, 3))
early = a.index <= 2023
for name, x in (("policy rate", r), ("ten-year yield", l)):
    b, _, _ = ols(y[early], x[early])
    print(f"  estimated to 2023 on the {name}: forecast 2024 {b[0] + b[1] * x[6]:.2f}, 2025 {b[0] + b[1] * x[7]:.2f}; observed {y[6]:.2f}, {y[7]:.2f}")

# --- country panel ------------------------------------------------------------
p = d[(d["year"] >= 2018) & (d["area"] != "MT")].dropna(subset=["rate", "yield_10y"]).copy()
p["s"] = p["rate"].clip(*p["rate"].quantile([0.02, 0.98]))
q = d[d["area"] != "MT"].copy()
for new, old in (("ds", "rate"), ("dr", "policy"), ("dl", "yield_10y")):
    q[new] = q.groupby("area")[old].diff()
q = q[q["year"] >= 2018].dropna(subset=["ds", "dr", "dl"])
q["ds"] = q["ds"].clip(*q["ds"].quantile([0.02, 0.98]))


def panel(formula, data, weights, keys):
    model = smf.wls(formula, data, weights=data["base"]) if weights else smf.ols(formula, data)
    m = model.fit(cov_type="cluster", cov_kwds={"groups": data["area"]})
    cells = ", ".join(f"{k} {m.params[k]:.2f} ({m.bse[k]:.2f})" for k in keys)
    print(f"  {'weighted  ' if weights else 'unweighted'} {formula:38s} {cells}; n = {int(m.nobs)}, countries = {data['area'].nunique()}")


print("\nCountry panel, standard errors clustered by country")
for weights in (False, True):
    panel("s ~ policy + C(area)", p, weights, ["policy"])
    panel("s ~ yield_10y + C(area)", p, weights, ["yield_10y"])
    panel("s ~ policy + yield_10y + C(area)", p, weights, ["policy", "yield_10y"])
    panel("ds ~ dr + dl", q, weights, ["dr", "dl"])

print("\nSlope on the policy rate by country, surrender rate in 2021 and 2023, growth of surrenders in 2023")
for area, x in d[(d["year"] >= 2018) & (d["area"] != "MT")].dropna(subset=["rate"]).groupby("area"):
    b, se, r2 = ols(x["rate"].to_numpy(), x["policy"].to_numpy())
    s = x.set_index("year")
    print(f"  {area}: {b[1]:5.2f} ({se[1]:.2f}), {s['rate'][2021]:.1f}, {s['rate'][2023]:.1f}, "
          f"{100 * (s['surrenders_eur_m'][2023] / s['surrenders_eur_m'][2022] - 1):.0f}, guaranteed share {s['guaranteed_share'][2021]:.2f}")

# --- France -------------------------------------------------------------------
f = pd.read_csv(HERE / "france_acpr.csv")
f["policy"] = f["year"].map(policy)
print("\nFrance: regression of the surrender rate on the policy rate, 2014-2025")
g = f[f["year"] >= 2014]
for k in ("rate_euro_funds", "rate_unit_linked", "rate_all"):
    b, se, r2 = ols(g[k].to_numpy(), g["policy"].to_numpy())
    print(f"  {k}: {b[1]:.2f} ({se[1]:.2f}), R2 {r2:.2f}")

# --- stress ---------------------------------------------------------------------
b, se, _ = ols(y, r)
t = stats.t.ppf(0.975, len(y) - 2)
share, share_se = 0.39, 0.12
print("\nStress: rise in the policy rate, surrender rate, additional surrenders and lower bond purchases (EUR billion)")
for rise in (1, 2, 3):
    extra = rise * b[1] * base_total / 100
    half = t * rise * se[1] * base_total / 100
    sales = share * extra
    sales_se = np.hypot(extra * share_se, share * rise * se[1] * base_total / 100)
    print(f"  {rise}: {y[-1] + rise * b[1]:.1f}, {extra:.0f} [{extra - half:.0f}, {extra + half:.0f}], {sales:.0f} [{sales - 1.96 * sales_se:.0f}, {sales + 1.96 * sales_se:.0f}]")
rise = policy[2023] - policy[2021]
print(f"  2021-2023: policy rate +{rise:.2f}, implied additional surrenders {rise * b[1] * base_total / 100:.0f}, observed {total['surrenders_eur_m'][2023] - total['surrenders_eur_m'][2021]:.0f}")
