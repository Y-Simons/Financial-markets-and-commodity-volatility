# Financial market & oil volatility within distressed economies

**Wavelet coherence evidence from the early 21st century**

Final thesis — EDHEC Business School, International BBA (4th year, 2020/2021
programme). Thesis director: Ms Stepanyan. Final version: July 2022.

📄 **[Read the thesis (PDF)](thesis/Simons_EDHEC_thesis_oil-volatility-wavelet-coherence.pdf)** —
original version, unchanged.

📘 **[Revised edition, 2026 (PDF)](revised-edition-2026/Simons_EDHEC_thesis_revised-edition-2026.pdf)** —
same question, corrected text, re-run analysis and data extended to October 2026
(second version, December 2026; see below).

## Research question

What drives oil price fluctuations, how do crises affect them, and how strongly
do economic and geopolitical uncertainty interfere with the oil price — in
particular during distressed periods (2008 financial crisis, Covid-19, early
2022 tensions)?

## Data

Monthly series, January 2000 – March 2022 (267 observations):

| Variable | Description | Source |
|---|---|---|
| `WTI` | West Texas Intermediate crude oil price | FRED, Federal Reserve Bank of St. Louis |
| `EPU` | Economic Policy Uncertainty index (Baker, Bloom & Davis) | policyuncertainty.com |
| `GPR` | Geopolitical Risk index (Caldara & Iacoviello) | matteoiacoviello.com/gpr.htm |

`rWTI`, `rEPU`, `rGPR` are simple monthly percentage changes.

## Method

1. **Descriptive statistics and stationarity** — autocorrelation functions,
   Phillips-Perron unit-root tests, Jarque-Bera normality tests, on levels and
   on returns.
2. **Classical econometrics** — OLS regression of WTI returns on EPU and GPR
   returns, Granger causality tests, VAR lag selection.
3. **Wavelet coherence** (R package `biwavelet`, 100 Monte-Carlo
   randomisations) between WTI and EPU, and between WTI and GPR, to locate
   co-movement in both time and frequency.

## Main findings

- The regression approach was **not robust enough** to support a model or a
  conclusion on the WTI / EPU / GPR relationship.
- Wavelet coherence shows **significant co-movement** between oil returns and
  uncertainty, concentrated in crisis periods:
  - **EPU**: high coherence 2001–2005, a large cluster during the 2008
    financial crisis, a low-frequency spike in 2016 and the Covid period after
    2019;
  - **GPR**: weaker than expected — around 2001 (medium frequency), 2004 (low
    frequency) and after Covid;
  - a common **8-to-10-month band** appears for both indices.
- Economic policy uncertainty appears to matter more for oil than geopolitical
  risk over the sample.
- Limits: wavelet coherence does not give the direction of the effect. Further
  work suggested: directional analysis, macroeconomic controls (inflation), and
  a Brent benchmark.

## Revised edition (2026)

### Conclusions

**Established**

- Rising US economic policy uncertainty goes with falling oil prices in the same
  month: elasticity −0.076 on 2000–October 2026 (p = 0.007). The result holds
  with macroeconomic controls, without the pandemic months, with the news-based
  EPU index and for Brent. It is not specific to *policy* uncertainty: given the
  VIX it falls to −0.030 (p = 0.201).
- The co-movement is concentrated in economic crises (2000–2004, 2007–2010,
  2018–2021), in anti-phase, at horizons of 8 to 16 months. This wavelet band
  survives the Holm correction for multiple testing (adjusted p = 0.008 on the
  2022 data, 0.004 on the extended sample).
- Within the week, geopolitical risk does not move oil by an economically
  notable amount: the standardized coefficient's 90% interval, [−0.02, 0.07],
  lies inside the pre-registered bounds of ±0.10 (equivalence test, Holm
  p = 0.004).
- The answer of the 2022 thesis, *economic uncertainty matters more for oil
  than geopolitical risk*, holds at the monthly horizon: the EPU association is
  robust, the GPR association is borderline and not robust (0.037, p = 0.094).
  The comparison rests on each association, not on a formal test of their
  difference.

**Still open**

- Which series leads at high frequency: uncertainty leads by about 1.3 months
  in 2007–2010 only, and the weekly Granger tests are not significant.
- The mechanism, demand or supply: published structural oil shocks absorb the
  association without showing which shock carries it.
- Why the association is weaker when 1986–1999 is included (−0.044, p = 0.091).
- Whether geopolitical risk matters from month to month: the monthly interval,
  [0.01, 0.18], still includes notable positive values.

**In one sentence**: from 2000 to 2026, oil prices fall when economic
uncertainty rises, mainly during economic crises and over horizons of about a
year, in a way largely shared with general financial uncertainty, whereas
geopolitical risk has no robust link with oil from month to month and a
negligible one from week to week.

### Versions

[`revised-edition-2026/`](revised-edition-2026/) holds the revised edition of the
thesis. It exists in two versions; the original thesis in [`thesis/`](thesis/) is
never modified.

| Version | Date | What it contains | Where to find it |
|---|---|---|---|
| Original thesis | July 2022 | R analysis, January 2000 – March 2022 | [`thesis/`](thesis/), [`code/`](code/), [`data/`](data/) |
| Revised edition, v1 | November 2026 | Corrected text and erratum; analysis re-run in Python on the 2022 data | Git tag [`revised-edition-v1`](https://github.com/Y-Simons/Financial-markets-and-commodity-volatility/tree/revised-edition-v1/revised-edition-2026) — [PDF](https://github.com/Y-Simons/Financial-markets-and-commodity-volatility/blob/revised-edition-v1/revised-edition-2026/Simons_EDHEC_thesis_revised-edition-2026.pdf) |
| Revised edition, v2 | December 2026 | v1 plus data extended to October 2026 and new analyses (below) | [`revised-edition-2026/`](revised-edition-2026/) |

### What v1 added to the original

- WTI is non-stationary in levels; all models use monthly log changes, with
  heteroskedasticity- and autocorrelation-robust standard errors.
- Granger tests in both directions with lag selection; the 2022 tests described
  as significant were not.
- Wavelet coherence with Monte Carlo significance, cone of influence and phase
  (lead–lag) analysis.
- An erratum to the 2022 text and a point-by-point comparison.

### What v2 adds to v1

- **Updated data.** WTI, EPU and GPR downloaded again from FRED,
  policyuncertainty.com and matteoiacoviello.com (2 December 2026) and extended
  to October 2026, i.e. 55 months after the original sample (war in Ukraine,
  2025 tariff shock, 2026 conflict involving Iran). The original sample is kept
  as the reference, and the 2022 data are compared with the current vintage.
- **Index revisions documented.** The 2022 thesis used the *three-component* US
  EPU index, which the website now labels "legacy" (the news-based index is now
  the main series); the GPR search terms were changed in 2021, before the thesis,
  so only preliminary values were revised.
- **Robustness of the regressions**: macroeconomic controls, VIX, Brent,
  news-based EPU, exclusion of the pandemic months, recession and post-2022
  interactions (including a fully interacted model with the VIX), geopolitical
  threats versus acts with a test of their equality, alternative standard errors
  for GPR; heteroskedasticity-robust Granger tests.
- **Wavelets**: partial wavelet coherence (EPU net of GPR and vice versa, each
  net of the VIX) tested against conditional surrogates; a **global Monte Carlo
  test** of each coherence map; a Holm adjustment of the band tests; mean phase
  and lead in months for each episode.
- **Oil volatility**: realized volatility from daily prices (dividing by the
  business days the returns span, since the daily series has gaps), related to
  uncertainty (the title of the thesis is about volatility).
- **Pre-registered extension**: an analysis plan
  ([`analysis_plan_extension.md`](revised-edition-2026/analysis_plan_extension.md)) committed
  before any estimation, then weekly data (2000–2026), a monthly sample starting
  in 1986, the structural oil shocks of Baumeister and Hamilton (2019) and
  Känzig (2021), and equivalence tests (TOST) with a smallest effect of interest
  fixed in advance. All tests are reported, including the inconclusive ones.
- **Corrections to v1** (erratum in the PDF): the phase is now computed from the
  smoothed coherency, as the v1 text described (the lead–lag readings do not
  change); the significance of each coherence map is tested instead of being
  compared with 5%; the description of the EPU series and of the indices'
  history is corrected.

### Reproduce

Python 3 with pandas, numpy, scipy, statsmodels, arch, pycwt, matplotlib,
openpyxl and xlrd. The data vintage of 2 December 2026 is in the repository; only
the VIX, which is not redistributed, has to be downloaded:

```
python revised-edition-2026/fetch_data.py vix revised-edition-2026/data/   # VIX only, for the months of the vintage
python revised-edition-2026/revised_analysis.py                            # tables, figures, results.json
python revised-edition-2026/fetch_extension.py download raw_ext/           # extension sources
python revised-edition-2026/fetch_extension.py build revised-edition-2026/data/ raw_ext/ --shocks-only
python revised-edition-2026/extension_analysis.py                          # results_extension.json
```

The weekly and long monthly files of the extension are in the repository; the
structural shocks (`shocks_monthly.csv`) are not redistributed, since their
source files carry no licence, so only they are rebuilt before
`extension_analysis.py`. The Baumeister–Hamilton file is re-estimated by its
authors over time, so a later download may give slightly different shocks; the
PDF uses the files downloaded on 3 December 2026.

The full run (1,000 Monte Carlo draws per coherence map, including the
conditional draws for partial coherence) took about 16 minutes on a laptop; set
the environment variable `N_MC` to a smaller number for a quick check. To rebuild the data from the sources, run
`fetch_data.py download raw/` and then `fetch_data.py build raw/ <new folder>/`:
the result reflects the data published on the day it is run, which differ from
the 2026 vintage once the sources add or revise values, so `build` refuses to
overwrite the vintage.

`revised-edition-2026/data/monthly_vintage_2026-12.csv` is the 2026 vintage used
in v2 (sources and licences in
[`revised-edition-2026/data/SOURCES.md`](revised-edition-2026/data/SOURCES.md)).

## Repository

```
thesis/                final thesis (PDF, original)
code/                  final R script used for the thesis
data/                  input data (levels workbook, wavelet pairs, CSV with returns)
revised-edition-2026/  revised edition, v2 (PDF), Python scripts, 2026 data vintage, LaTeX source, figures, tables
paper-2026/            2026 follow-up paper (draft)
```

To run the script, see the reproduction notes at the top of
[`code/thesis_code.R`](code/thesis_code.R).

## 2026 follow-up

[`paper-2026/paper-1-oil-wavelet.pdf`](paper-2026/paper-1-oil-wavelet.pdf) —
*Geopolitical Risk, Economic Policy Uncertainty, and Oil Price Volatility: A
Multi-Resolution Wavelet and DCC-GARCH Approach, 2000–2024* (draft, May 2026).
It revisits the thesis with a longer sample, return-based specifications,
DCC-GARCH and a quantile causality test.

## Data credits

- Baker, S. R., Bloom, N. & Davis, S. J. (2016). *Measuring Economic Policy
  Uncertainty.* Quarterly Journal of Economics. Data: www.policyuncertainty.com,
  Creative Commons Attribution 4.0.
- Caldara, D. & Iacoviello, M. (2022). *Measuring Geopolitical Risk.* American
  Economic Review. Data: www.matteoiacoviello.com/gpr.htm, Creative Commons BY.
- WTI spot price: U.S. Energy Information Administration, via FRED.
- Revised edition: Federal Reserve Bank of Dallas, Index of Global Real Economic
  Activity [IGREA], retrieved from FRED (citation requested); Federal Reserve Bank
  of St. Louis, NBER based Recession Indicators for the United States from the
  Period following the Peak through the Trough [USREC], retrieved from FRED
  (citation required). Full list in
  [`revised-edition-2026/data/SOURCES.md`](revised-edition-2026/data/SOURCES.md).
