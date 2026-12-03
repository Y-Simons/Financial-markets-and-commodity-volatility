# Analysis plan for the extension of the revised edition (written 3 December 2026, before any estimation)

This plan is committed on its own, before the extension is estimated. Every
result it specifies will be reported, whatever its sign or significance. Any
departure from it will be flagged as a deviation in the paper.

## Why an extension

The second revised version leaves several questions open:
- **H1 (EPU).** The EPU–oil association is robust, but it is largely shared with
  the VIX. Its lead–lag structure cannot be read reliably at monthly frequency.
- **H2 (GPR).** The GPR coefficient is small and imprecise. The analysis can say
  neither that it matters nor that it does not.

The aim is to reach conclusions in either direction through more power or
better identification, not through more specifications. A conclusion can be:
- an association that is robust; or
- a *conclusive null*: an equivalence test that excludes any economically
  notable association.

## What is already known

The monthly results for January 2000 – October 2026 are reported in the second
revised version, so tests on that sample are not new evidence. They are
repeated below only as a reference point. The original sample, January 2000 –
March 2022, remains the reference of the thesis. The new evidence comes from the
data that have not been used so far:
- **Long monthly sample.** January 1986 – October 2026, which starts with the
  first month of the FRED monthly WTI series. The three-component EPU and the
  GPR index start in January 1985.
- **Weekly data.** Built from the daily news-based EPU index (policyuncertainty.com),
  the daily GPR index (matteoiacoviello.com) and daily WTI (FRED, DCOILWTICO).
  Sample: the first week of 2000 to the last full week ending on or before
  30 October 2026.
  - A week ends on Friday.
  - The weekly oil price is the last available daily price of the week.
  - The weekly EPU and GPR are the averages of their daily values.
  - All variables are in log changes.
- **Structural oil shocks.**
  - Baumeister and Hamilton (2019): oil supply, economic activity, oil
    consumption demand and oil inventory demand shocks, monthly, posterior
    medians, file vintage with data to June 2026.
  - Känzig (2021): oil supply news shock, monthly, file vintage 2025M12.
  - Neither file carries a licence, so both are downloaded by the script and
    not redistributed.

## Smallest effect size of interest (SESOI)

Associations are measured as standardized coefficients:
b_std = b × sd(x) / sd(y), computed within each estimation sample.

The SESOI is |b_std| = 0.10. A one-standard-deviation change in the regressor
then goes with a change of one tenth of a standard deviation in the dependent
variable. At monthly frequency, for oil, that is about one percentage point.

Why this threshold:
- it is the conventional lower bound of a "small" correlation;
- it is below the standardized EPU coefficient already reported on the 2022
  data;
- an association smaller than that would be negligible for anyone exposed to
  oil prices.

The same SESOI is used in every equivalence test.

## Families of tests

Within each family, p-values are adjusted with the method of Holm (1979).
All regressions use OLS with Newey–West standard errors:
- monthly: 6 lags;
- weekly: 7 lags, from the rule floor(4 (T/100)^(2/9)) with T ≈ 1,400;
- local projections at horizon h: h + 7 lags.

### Family A — power for H1 (EPU), long monthly sample

- **A1 (primary).** Regress Δln WTI on Δln EPU (three-component) and Δln GPR,
  January 1986 – October 2026. Test H0: β_E = 0.
- Reference only, not part of the family: the same regression on 2000–2026,
  already reported.

### Family B — H1 at weekly frequency, and the lead–lag question

- **B1.** Weekly regression of Δln WTI on Δln EPU (news-based) and Δln GPR.
  Test H0: β_E = 0.
- **B2.** Granger test, weekly, EPU → WTI.
- **B3.** Granger test, weekly, WTI → EPU.
  - B2 and B3 use bivariate VARs in log changes, with the lag length chosen by
    BIC (maximum 12) and HC3 Wald tests.
- **Descriptive, not tested.** Local projections (Jordà 2005), h = 0 … 8 weeks:
  - the cumulative log change of WTI from t−1 to t+h on Δln EPU_t;
  - the cumulative log change of EPU on Δln WTI_t.
  Both include two lags of the weekly changes of WTI, EPU and GPR as controls.

  They show the timing of the responses and serve no test.

### Family C — mechanism, monthly, January 1986 – June 2026 (Baumeister–Hamilton coverage)

- **C1.** Regress Δln EPU on the four Baumeister–Hamilton shocks.
  Test H0: the coefficient on the economic activity shock is 0. The expected
  sign is negative: weaker global activity goes with higher policy uncertainty.
- **C2.** Same regression: equivalence test (TOST) for the oil supply shock,
  standardized coefficient within ±0.10.
- **C3.** Regress Δln EPU on the Känzig oil supply news shock, January 1986 –
  December 2025: TOST, standardized coefficient within ±0.10.
- **Descriptive, not tested.** The baseline regression of Δln WTI on Δln EPU and
  Δln GPR, with and without the four Baumeister–Hamilton shocks as controls.
  It shows how much of β_E the shocks absorb.

### Family D — H2 (GPR): can an economically notable association be excluded?

TOST on the standardized GPR coefficient, from the regression of the oil change
on the EPU and GPR changes:
- **D1.** Long monthly sample, January 1986 – October 2026.
- **D2.** Weekly sample, 2000–2026.
- Reference only, not part of the family: monthly 2000–2026, already reported.

## Criteria of conclusion

- **Conclusive association:** Holm-adjusted p < 0.05 in the family, and a sign
  consistent with the reference sample when there is one.
- **Conclusive null:** Holm-adjusted TOST p < 0.05. Equivalently, the 90%
  confidence interval of the standardized coefficient lies inside ±0.10.
- **Otherwise inconclusive**, and reported as such.

## Not done

Weekly wavelet coherence is not part of this plan, for reasons of computing
time.
