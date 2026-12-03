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
| `IGREA` | Index of global real economic activity (Kilian) | Federal Reserve Bank of Dallas, via FRED `IGREA` (ends September 2026) |
| `USREC` | NBER based recession indicator | FRED `USREC` |
| `RV_WTI`, `RV_Brent` | Monthly realized volatility of daily spot prices, annualised, % | computed from FRED `DCOILWTICO`, `DCOILBRENTEU` |
| `NDAYS_WTI`, `NDAYS_Brent` | Number of returns (between consecutive available daily prices) in the month | same |

Realized volatility is `100 * sqrt(252 * sum(r^2) / D)`, where the returns `r` are
taken between consecutive available prices and `D` is the number of business days
they span. The daily FRED series has gaps (for WTI, 22 months have fewer than 15
prices), so a return can cover several days; dividing by the days spanned rather
than by the number of returns avoids overstating volatility in those months.
`build_notes.json` records the last observation available at each source, the
number of returns per month and the treatment of the negative WTI price of
20 April 2020 (the two returns that involve it are dropped).

The VIX (FRED `VIXCLS`, Chicago Board Options Exchange, copyrighted) is used by the
analysis but is not redistributed: `python fetch_data.py vix data/` downloads it
and writes `vix_monthly.csv` for the months of the vintage. That file is excluded
from the repository.

## Credits and licences

- Baker, S. R., Bloom, N. & Davis, S. J. (2016), *Measuring Economic Policy
  Uncertainty*, Quarterly Journal of Economics — data from
  www.PolicyUncertainty.com, licensed under Creative Commons Attribution 4.0.
- Caldara, D. & Iacoviello, M. (2022), *Measuring Geopolitical Risk*, American
  Economic Review — data downloaded from https://www.matteoiacoviello.com/gpr.htm
  on 2 December 2026 (Creative Commons BY licence).
- Federal Reserve Bank of Dallas, Index of Global Real Economic Activity [IGREA],
  retrieved from FRED, Federal Reserve Bank of St. Louis;
  https://fred.stlouisfed.org/series/IGREA (Public Domain: Citation Requested).
- Federal Reserve Bank of St. Louis, NBER based Recession Indicators for the
  United States from the Period following the Peak through the Trough [USREC],
  retrieved from FRED, Federal Reserve Bank of St. Louis;
  https://fred.stlouisfed.org/series/USREC (Copyrighted: Citation Required).
- Other series: U.S. Energy Information Administration and Board of Governors of
  the Federal Reserve System / Bureau of Labor Statistics, retrieved from FRED,
  Federal Reserve Bank of St. Louis.

## Extension (pre-registered, see `../analysis_plan_extension.md`)

Built by `../fetch_extension.py`. The daily EPU and GPR files and the structural
shocks were downloaded on 3 December 2026; the oil prices and the monthly EPU and
GPR come from the downloads of 2 December 2026 used for the 2026 vintage.

| File | Content | Source | Redistributed |
|---|---|---|---|
| `monthly_long.csv` | WTI (FRED `MCOILWTICO`), three-component EPU, GPR, January 1986 – October 2026 | as above | yes |
| `weekly.csv` | Weeks ending on Friday, 2000 – 30 October 2026: last daily WTI price of the week (FRED `DCOILWTICO`), average of the daily news-based EPU (policyuncertainty.com, `All_Daily_Policy_Data.csv`, CC BY 4.0) and of the daily GPR (matteoiacoviello.com, `data_gpr_daily_recent.xls`, CC BY) | as stated | yes |
| `shocks_monthly.csv` | Baumeister & Hamilton (2019) oil supply, economic activity, consumption demand and inventory demand shocks (posterior medians, Christiane Baumeister's data page, data to June 2026); Känzig (2021) oil supply news shock (github.com/dkaenzig/oilsupplynews, vintage 2025M12) | as stated | no: the source files carry no licence; `fetch_extension.py build ... --shocks-only` rebuilds it |
