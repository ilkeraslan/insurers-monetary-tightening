"""Households' life insurance and deposits (Table 5, Figure 3), size-weighted estimates (Table 3) and life
insurance in the cross-country comparison (Table 9, Panel C). Run after build.py."""
import json

import numpy as np
import pandas as pd

from lp import P, dk_se

Q = pd.Period
HORIZONS = (0, 1, 2, 4, 6, 8)

raw = pd.read_csv("../data/ecb_households.csv")
key = raw["KEY"].str.split(".", expand=True)
raw["area"], raw["name"] = key[3], key[5] + "_" + key[9] + "_" + key[10]
H = raw.pivot_table(index=["area", "TIME"], columns="name", values="VALUE").reset_index()
H["q"] = pd.PeriodIndex(H["TIME"].str.replace("-", ""), freq="Q")
H = H.sort_values(["area", "q"])
H["hh_assets_lag"] = H.groupby("area")["S1M_LE_F"].shift(1)

D = P[P["ea"] == 1].copy()
D["q"] = D["date"].dt.to_period("Q")
D = D.merge(H.drop(columns="TIME"), on=["area", "q"], how="left").sort_values(["area", "q"]).reset_index(drop=True)
D["ins_assets_lag"] = D.groupby("area")["ic_assets"].shift(1)


def winsor(s):
    return s.clip(s.quantile(0.01), s.quantile(0.99))


for v in ("F62", "F62A", "F62B", "F29", "F22"):
    x = D[f"S1M_F_{v}"]
    if v in ("F62A", "F62B"):  # both parts zero: split not reported
        x = x.where(~((D["S1M_F_F62A"] == 0) & (D["S1M_F_F62B"] == 0)))
    D["hh_" + v] = winsor(100 * x / D["hh_assets_lag"])
D["ins_F62"] = winsor(100 * D["S128_F_F62"] / D["ins_assets_lag"])
D["hhins_F62"] = winsor(100 * D["S1M_F_F62"] / D["ins_assets_lag"])
G = D.groupby("area")

late = D[D["q"] >= Q("2016Q1")].groupby("area")
W_INS, W_HH = late["ic_assets"].mean(), late["hh_assets_lag"].mean()

SAMPLES = {
    "1999-2014": lambda s, t: t <= Q("2014Q4"),
    "2015-2025": lambda s, t: s >= Q("2016Q1"),
    "including 2015": lambda s, t: s >= Q("2015Q1"),
    "without 2022-23": lambda s, t: (s >= Q("2016Q1")) & ~s.between(Q("2022Q1"), Q("2023Q4")),
    "windows to 2021": lambda s, t: (s >= Q("2016Q1")) & (t < Q("2022Q1")),
}


def cumulate(y, h):
    return sum(G[y].shift(-k) for k in range(h + 1))


def controls(y, shocks=True):
    X = pd.DataFrame(index=D.index)
    for i in range(1, 5):
        X[f"y{i}"], X[f"dy{i}"] = G[y].shift(i), G["dy10"].shift(i)
        if shocks:
            X[f"mp{i}"] = G["mp"].shift(i)
    return X


def fit(Y, X, Z, h, weights=None, timefe=False):
    """Weighted within regression; returns the first coefficient and its Driscoll-Kraay standard error."""
    a = Z["area"].map(weights) if weights is not None else pd.Series(1.0, index=Z.index)
    M = pd.concat([Y.rename("Y"), X], axis=1)
    M = M - M.mul(a, axis=0).groupby(Z["area"]).transform("sum").div(a.groupby(Z["area"]).transform("sum"), axis=0)
    if timefe:
        M = M - M.groupby(Z["date"]).transform("mean")
    M = M.mul(np.sqrt(a / a.mean()), axis=0)
    A, y = M.drop(columns="Y").values, M["Y"].values
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return b[0], dk_se(A, y - A @ b, Z["date"], h + 4)[0]


def average(y, h, keep, weights=None):
    M = pd.concat([cumulate(y, h).rename("Y"), D[["mp", "cbi"]], controls(y), D[["area", "date"]]], axis=1)
    M = M[keep(D["q"], D["q"] + h)].dropna()
    return fit(M["Y"], M.drop(columns=["Y", "area", "date"]), M, h, weights)


def change(y, h, weights=None):
    M = pd.concat([cumulate(y, h).rename("Y"), (D["mp"] * (D["q"] >= Q("2015Q1"))).rename("mpx"),
                   D[["mp", "cbi"]], controls(y), D[["area", "date"]]], axis=1).dropna()
    return fit(M["Y"], M.drop(columns=["Y", "area", "date"]), M, h, weights)


def exposure(keep):
    g = D[keep(D["q"], D["q"])].drop_duplicates("area")["guar_share"].mean()
    return (D["mp"] * (D["guar_share"] - g)).rename("mpx")


def differential(y, h, keep):
    M = pd.concat([cumulate(y, h).rename("Y"), exposure(keep), controls(y, shocks=False), D[["area", "date"]]], axis=1)
    M = M[keep(D["q"], D["q"] + h)].dropna()
    return fit(M["Y"], M.drop(columns=["Y", "area", "date"]), M, h, timefe=True)


R = {}


def line(name, f):
    R[name] = [tuple(float(v) for v in f(h)) for h in HORIZONS]
    print(f"{name:62s}", "  ".join(f"{b:6.2f} ({s:.2f})" for b, s in R[name]))


if __name__ == "__main__":
    hh = {"hh_F62": "life insurance", "hh_F62B": "non-unit-linked", "hh_F62A": "unit-linked",
          "hh_F29": "time and savings deposits", "hh_F22": "overnight deposits"}
    for y, n in hh.items():
        for s, keep in SAMPLES.items():
            if s == "1999-2014" and y in ("hh_F62A", "hh_F62B"):
                continue
            line(f"households, {n}, {s}", lambda h: average(y, h, keep))
            line(f"households, {n}, {s}, weighted", lambda h: average(y, h, keep, W_HH))
    line("households, life insurance, change", lambda h: change("hh_F62", h))
    line("households, life insurance, change, weighted", lambda h: change("hh_F62", h, W_HH))
    for y, n in {"ic_f3_s_w": "debt securities", "ic_f3l_s_w": "long-term", "ic_f6_s_w": "technical reserves"}.items():
        for s, keep in SAMPLES.items():
            line(f"insurers, {n}, {s}, weighted", lambda h: average(y, h, keep, W_INS))
        line(f"insurers, {n}, change, weighted", lambda h: change(y, h, W_INS))
    for y, n in {"ins_F62": "insurers' life reserves", "hhins_F62": "households' life insurance"}.items():
        line(f"differential, {n}, 2015-2025", lambda h: differential(y, h, SAMPLES["2015-2025"]))
    json.dump(R, open("../results/households.json", "w"), indent=1)
