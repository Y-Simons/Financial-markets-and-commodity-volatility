# Data of the revised edition, version 2 (vintage of 2 December 2026)

`monthly_vintage_2026-12.csv` is built by `../fetch_data.py` from files downloaded
on 2 December 2026 from the official sources below (no account or key needed).
Monthly frequency, January 2000 to October 2026 (last month for which oil prices,
EPU and GPR are all available).

| Column | Description | Source |
|---|---|---|
| `WTI`, `Brent` | Crude oil spot prices, US$ per barrel, monthly averages | FRED series `MCOILWTICO`, `MCOILBRENTEU` (U.S. Energy Information Administration) |
| `EPU` | US Economic Policy Uncertainty, three-component index (the series used in the 2022 thesis, now labelled "legacy") | Baker, Bloom & Davis, policyuncertainty.com, `US_Policy_Uncertainty_Data.xlsx` |
| `EPU_news` | US Economic Policy Uncertainty, news-based index | same file |
| `GPR`, `GPR_threats`, `GPR_acts` | Geopolitical Risk index (recent, 10 newspapers) and its threats and acts sub-indices | Caldara & Iacoviello, matteoiacoviello.com/gpr.htm, `data_gpr_export.xls` |
| `IP` | US industrial production index | FRED `INDPRO` |
| `CORE_CPI` | US CPI excluding food and energy | FRED `CPILFESL` (no value for October 2025) |
| `IGREA` | Index of global real economic activity (Kilian) | FRED `IGREA` (ends September 2026) |
| `USREC` | NBER recession indicator | FRED `USREC` |
| `RV_WTI`, `RV_Brent` | Monthly realized volatility of daily spot prices, annualised, % | computed from FRED `DCOILWTICO`, `DCOILBRENTEU` |
| `NDAYS_WTI`, `NDAYS_Brent` | Number of daily returns in the month | same |

`build_notes.json` records the last observation available at each source and the
treatment of the negative WTI price of 20 April 2020 (the two daily returns that
involve it are dropped).

The VIX (FRED `VIXCLS`, CBOE) is used by the analysis but is not redistributed:
`fetch_data.py` writes it to `vix_monthly.csv`, which is excluded from the
repository.

Credits: Baker, S. R., Bloom, N. & Davis, S. J. (2016), *Measuring Economic Policy
Uncertainty*, QJE — data from www.PolicyUncertainty.com, free to use with
attribution. Caldara, D. & Iacoviello, M. (2022), *Measuring Geopolitical Risk*,
AER — data downloaded from https://www.matteoiacoviello.com/gpr.htm on 2 December
2026 (CC BY licence). Federal Reserve Bank of St. Louis, FRED.
