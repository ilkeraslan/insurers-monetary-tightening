# Monetary Tightening, Policyholder Outflows and Insurers' Bond Sales in the Euro Area

Data and code behind every table and figure of

> Aslan, I. (2026). Monetary tightening, policyholder outflows and insurers' bond sales in the euro area. Working paper, December 2026. [Abstract and PDF](https://ilkeraslan.github.io/papers/monetary-tightening-and-insurers-bond-sales.html)

![Net purchases of debt securities by euro area insurers, by issuing sector](results/fig_ea_2022.png)

Insurers are often regarded as stabilisers of bond markets. The paper combines the quarterly financial accounts of insurers and households in twenty euro area countries, 1999 to 2025, with high-frequency ECB policy shocks in panel local projections. Before 2015 a tightening surprise raised inflows to insurers, which bought more long-term bonds. Since 2016 the same surprise has lowered inflows and bond purchases, while households reduce their life insurance and add to their deposits. Solvency II statistics show that surrenders rose in 2023 and that they follow the policy rate.

## Main results

Cumulative responses to a tightening surprise of 10 basis points, in per cent of financial assets, with Driscoll–Kraay standard errors in parentheses:

| | 1999–2014 | 2015–2025 |
|---|---|---|
| Insurers' net purchases of long-term bonds, after eight quarters | 1.22 (0.47) | −1.25 (0.63) |
| Same, countries weighted by size | 1.03 (0.27) | −1.15 (0.54) |
| Insurers' technical-reserve inflows, after four quarters | 0.61 (0.29) | −0.61 (0.29) |
| Households' life insurance, countries weighted by size, after four quarters | 0.10 (0.03) | −0.22 (0.05) |

The estimates for 2015–2025 use the shocks from 2016 onward, because the four lags take up 2015.

| Surrenders in the euro area | |
|---|---|
| Increase in 2023 | 36 per cent |
| Rise in the annual surrender rate per percentage point of the policy rate, 2018–2025 | 0.37 percentage points (0.02) |

## Files

| Path | Content |
|---|---|
| `data/` | The source files as downloaded (see Data) |
| `code/build.py` | Country-quarter panel, exposure to guaranteed savings, quarterly shocks |
| `code/lp.py` | Panel local projections with Driscoll–Kraay standard errors |
| `code/robust.py` | Robustness checks and the 2022–2023 episode |
| `code/extra.py` | Splits before and after 2015, guarantee interactions, break test, tightening and easing shocks |
| `code/robustness.py` | Estimates that leave out or add years, size weights, life insurance in the cross-country comparison, Anderson–Rubin confidence sets |
| `code/figtab.py` | Figures and table bodies |
| `code/mech.py` | Instrumental-variable estimate, sovereign spreads, leave-one-country-out |
| `code/perm.py` | Randomisation inference for the cross-country interaction |
| `code/eiopa.py` | Surrenders and premiums in the Solvency II statistics |
| `code/moneyness.py` | Interaction with a moneyness proxy, reported in the discussion |
| `code/households.py` | Households' life insurance and deposits, estimates weighted by size |
| `code/surrenders_policy_rate.py` | Surrender rate, policy rate and ten-year yield; French market; stress for surrender risk |
| `code/figures.py` | Figures 3 to 5 |
| `results/` | Outputs of the code: intermediate data (`*.csv`), estimates (`*.json`), table bodies (`tab_*.tex`) and figures (`fig_*.pdf`) |

Where to find each table and figure in `results/`:

| Paper | File |
|---|---|
| Table 1, 2, 4 | `tab_desc.tex`, `tab_main.tex`, `tab_sectors.tex` |
| Table 3, 5 | `households.json` |
| Table 6 | `surrenders_policy_rate.txt` (upper panel), `tab_eiopa_link.tex` (lower panel) |
| Table 7, 13 | `surrenders_policy_rate.txt` |
| Table 8, 9, 10, 11 | `tab_episode.tex`, `tab_guar.tex` (Panel C of Table 9: `households.json`, `robustness.json`), `tab_iv.tex`, `tab_spread.tex` |
| Table 12 | `tab_robust.tex` |
| Appendix tables | `tab_full.tex`, `tab_expo.tex` |
| Figure 1 to 7 | `fig_prepost.pdf`, `fig_sectors.pdf`, `fig_households.pdf`, `fig_policy.pdf`, `fig_france.pdf`, `fig_ea_2022.pdf`, `fig_guarantee.pdf` |

The figures show the same data as those in the paper; fonts and labels differ slightly.

## Running the code

```
python -m pip install -r requirements.txt
cd code
python build.py
python lp.py
python robust.py
python extra.py
python robustness.py
python figtab.py
python mech.py
python perm.py
python eiopa.py
python moneyness.py
python households.py
python surrenders_policy_rate.py > ../results/surrenders_policy_rate.txt
python figures.py
```

Run the scripts from the `code` folder in this order; together they take about a minute and reproduce the files in `results/`. They were last checked with Python 3.13, pandas 3.0, NumPy 2.5, statsmodels 0.15 and Matplotlib 3.11.

## Data

All series are public and were retrieved in November and December 2026.

| File | Source |
|---|---|
| `ecb_insurers.csv` | ECB Data Portal: quarterly sector accounts (QSA; transactions and stocks of insurance corporations S.128, investment funds S.124, pension funds S.129 and deposit-taking corporations S.12K), insurance corporation statistics (ICB; technical reserves by country, euro area debt-security transactions by issuer) and long-term interest rate statistics (IRS). Columns: SDMX series key, period, value |
| `ecb_households.csv` | ECB Data Portal, quarterly sector accounts: households' transactions in life insurance (F.62, with the unit-linked and non-unit-linked parts F.62A and F.62B) and deposits (F.22, F.29), their financial assets, and insurers' life insurance reserves. Columns as above |
| `eiopa_annual_pce.csv` | EIOPA insurance statistics, solo annual, premiums, claims and expenses (S.05.01): life gross written premiums, claims and total surrenders |
| `eiopa_annual_bs.csv` | EIOPA insurance statistics, solo annual balance sheet (S.02.01): life technical provisions |
| `surrenders_eiopa.csv` | Extract by country and year from the two EIOPA files, with the annual average of the ten-year government bond yield (ECB) and the guaranteed share |
| `deposit_facility_rate.csv` | Changes in the ECB deposit facility rate since May 2009 |
| `france_acpr.csv` | Surrender rates, surrenders and credited rates in French life insurance, from the ACPR's *Analyses et synthèses* 157, 179 and 180, with the ten-year yield of French government bonds |
| `jk.csv` | ECB monetary policy and central bank information shocks, monthly, from the update of Jarociński and Karadi (2020), file `shocks_ecb_mpd_me_m.csv` in [marekjarocinski/jkshocks_update_ecb](https://github.com/marekjarocinski/jkshocks_update_ecb), licensed CC BY 4.0 |

Jarociński, M. and Karadi, P. (2020). Deconstructing monetary policy surprises: The role of information shocks. *American Economic Journal: Macroeconomics*, 12(2), 1–43. https://doi.org/10.1257/mac.20180090

## Changes in December 2026

- The estimates that leave out 2022–2023 and 2020 now take leads and lags from the calendar. The earlier version computed them across the gap. The new values are close to the old ones.
- Shocks from 2015 do not enter the estimates for 2015–2025. The table of robustness checks now includes rows that add them and rows that start in 2017.
- New: households' accounts, estimates weighted by size, pension funds as a comparison sector, surrenders and the policy rate, and the French market.

## Citation

Please cite the paper. GitHub's "Cite this repository" button gives the reference in APA and BibTeX formats.

## Licence

Code: MIT licence (see `LICENSE`). The data are from the public sources listed above and remain subject to their terms; `jk.csv` is redistributed unchanged under CC BY 4.0.

## Author

Ilker Aslan, Lecturer, Kalaidos University of Applied Sciences, Zürich
[ORCID 0000-0001-9241-9420](https://orcid.org/0000-0001-9241-9420) · [ilkeraslan.github.io](https://ilkeraslan.github.io)
