"""Estimates that leave out or add years by the date of the shock, with leads and lags taken from the calendar
(rows of Table 12), size weights, the role of life insurance in the cross-country comparison and the
pass-through with Anderson-Rubin confidence sets. Run after build.py."""
import json

import numpy as np
import pandas as pd

from lp import P, dk_se, winsor

Q = pd.Period
H = (0, 1, 2, 4, 6, 8)
D = P[P["ea"] == 1].copy()
D["q"] = D["date"].dt.to_period("Q")
L = pd.read_csv("../data/ecb_households.csv")
key = L["KEY"].str.split(".", expand=True)
L = L[(key[5] == "S128") & (key[9] == "F") & (key[10] == "F62")].assign(area=key[3], f62=L["VALUE"])
L["q"] = pd.PeriodIndex(L["TIME"].str.replace("-", ""), freq="Q")
D = D.merge(L[["area", "q", "f62"]], on=["area", "q"], how="left").sort_values(["area", "q"]).reset_index(drop=True)
D["life"] = winsor(100 * D["f62"] / D.groupby("area")["ic_assets"].shift(1))
G = D.groupby("area")

from2016 = lambda s, t: s >= Q("2016Q1")
from2015 = lambda s, t: s >= Q("2015Q1")
from2017 = lambda s, t: s >= Q("2017Q1")
no2223 = lambda s, t: (s >= Q("2016Q1")) & ~s.between(Q("2022Q1"), Q("2023Q4"))
no2020 = lambda s, t: ~s.between(Q("2020Q1"), Q("2020Q4"))
size = D[from2016(D["q"], None)].groupby("area")["ic_assets"].mean()


def cum(y, h):
    return sum(G[y].shift(-k) for k in range(h + 1))


def lags(*names):
    return pd.DataFrame({f"{n}_{i}": G[n].shift(i) for n in names for i in range(1, 5)})


def within(M, Z, weights=None, time=False):
    a = Z["area"].map(weights) if weights is not None else pd.Series(1.0, index=Z.index)
    M = M - M.mul(a, axis=0).groupby(Z["area"]).transform("sum").div(a.groupby(Z["area"]).transform("sum"), axis=0)
    if time:
        M = M - M.groupby(Z["date"]).transform("mean")
    return M.mul(np.sqrt(a / a.mean()), axis=0)


def ols(y, X, dates, h):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, dk_se(X, y - X @ b, dates, h + 4)


def sample(M, keep, h):
    Z = pd.concat([M, D[["area", "date"]]], axis=1)[keep(D["q"], D["q"] + h)].dropna()
    return Z, list(M.columns)


def average(y, h, keep, weights=None):
    Z, c = sample(pd.concat([cum(y, h).rename("Y"), D[["mp", "cbi"]], lags(y, "mp", "dy10")], axis=1), keep, h)
    W = within(Z[c], Z, weights)
    b, s = ols(W["Y"].values, W.drop(columns="Y").values, Z["date"], h)
    return b[0], s[0]


def exposure(keep):
    return D["mp"] * (D["guar_share"] - D[keep(D["q"], None)].drop_duplicates("area")["guar_share"].mean())


def differential(y, h, keep):
    Z, c = sample(pd.concat([cum(y, h).rename("Y"), exposure(keep).rename("x"), lags(y, "dy10")], axis=1), keep, h)
    W = within(Z[c], Z, time=True)
    b, s = ols(W["Y"].values, W.drop(columns="Y").values, Z["date"], h)
    return b[0], s[0]


def iv(y, h, keep, flow="ic_f6_s_w"):
    Z, c = sample(pd.concat([cum(y, h).rename("Y"), cum(flow, h).rename("X"), exposure(keep).rename("z"), lags(y, flow, "dy10")], axis=1), keep, h)
    W = within(Z[c], Z, time=True)
    C = W.drop(columns=["Y", "X", "z"]).values
    F = np.column_stack([W["z"], C])
    g, sg = ols(W["X"].values, F, Z["date"], h)
    S = np.column_stack([F @ g, C])
    b = np.linalg.lstsq(S, W["Y"].values, rcond=None)[0]
    s = dk_se(S, W["Y"].values - np.column_stack([W["X"], C]) @ b, Z["date"], h + 4)
    inside = []
    for beta in np.arange(-1.5, 2.505, 0.01):   # Anderson-Rubin confidence set
        r, sr = ols((W["Y"] - beta * W["X"]).values, F, Z["date"], h)
        if abs(r[0] / sr[0]) < 1.96:
            inside.append(beta)
    return b[0], s[0], (g[0] / sg[0]) ** 2, min(inside), max(inside)


R = {}


def show(name, f, y=None):
    v = {h: f(h) for h in H}
    n = D.loc[D[y].notna(), "area"].nunique() if y else 20
    R[name] = {str(h): {"mp": [float(v[h][0]), float(v[h][1])], "N": int(n)} for h in H}
    print(f"{name:58s}", "  ".join("{:6.2f} ({:.2f})".format(*v[h]) for h in H))


if __name__ == "__main__":
    debt, long, reserves = "ic_f3_s_w", "ic_f3l_s_w", "ic_f6_s_w"
    print("Quarters", H)
    show("baseline", lambda h: average(debt, h, from2016), debt)
    show("excluding 2022-2023", lambda h: average(debt, h, no2223), debt)
    show("including 2015", lambda h: average(debt, h, from2015), debt)
    show("including 2015, long-term", lambda h: average(long, h, from2015), long)
    show("from 2017", lambda h: average(debt, h, from2017), debt)
    show("full sample, excluding 2020", lambda h: average(debt, h, no2020), debt)
    show("technical reserves, including 2015", lambda h: average(reserves, h, from2015), reserves)
    show("technical reserves, excluding 2022-2023", lambda h: average(reserves, h, no2223), reserves)
    show("weighted by size, including 2015", lambda h: average(debt, h, from2015, size), debt)
    show("weighted by size, excluding 2022-2023", lambda h: average(debt, h, no2223, size), debt)
    show("differential, technical reserves", lambda h: differential(reserves, h, from2016), reserves)
    show("differential, life insurance (F.62)", lambda h: differential("life", h, from2016), "life")
    show("differential, technical reserves, excluding 2022-2023", lambda h: differential(reserves, h, no2223), reserves)
    show("differential, debt securities, excluding 2022-2023", lambda h: differential(debt, h, no2223), debt)
    for name, keep in (("all shocks", from2016), ("excluding shocks of 2022-2023", no2223)):
        b, s, f, lo, hi = (float(v) for v in iv(debt, 8, keep))
        R["pass-through at eight quarters, " + name] = {"estimate": b, "se": s, "F": f, "anderson_rubin": [round(lo, 2), round(hi, 2)]}
        print(f"Pass-through at eight quarters, {name}: {b:.2f} ({s:.2f}), F = {f:.1f}, Anderson-Rubin set {lo:.2f} to {hi:.2f}")
    json.dump(R, open("../results/robustness.json", "w"), indent=1)
