# Statistical tests used in audit-AI

This document answers a recurring question about the library (see
[issue #31](https://github.com/pymetrics/audit-ai/issues/31)): **which
statistical tests does audit-AI actually implement, what does each one
compute, and which higher-level function calls it?**

Everything below is grounded directly in the source under
[`auditai/`](../auditai). Function and file names are cited so you can
cross-check the description against the code. Where the code itself does
not make the statistical basis fully explicit (e.g. missing references in
a docstring), that is called out rather than guessed.

## The shared building blocks

Most tests in `auditai/stats.py` and `auditai/misc.py` operate on the same
two inputs:

- `labels`: categorical group membership for each observation (e.g.
  `['M', 'F', ...]`).
- `results`: either binary pass/fail decisions, or continuous scores that
  are converted to pass/fail with a `threshold` (`result >= threshold` is
  "pass").

The conversion to booleans happens in
[`auditai/utils/validate.py::boolean_array`](../auditai/utils/validate.py).
Groups are then cross-tabulated into contingency tables by
[`auditai/utils/crosstabs.py`](../auditai/utils/crosstabs.py):

- `crosstab_df` / `crosstab`: a full `labels x pass/fail` contingency
  table (shape `n x 2` for `n` groups).
- `top_bottom_crosstab`: when there are more than 2 groups, this reduces
  the table to just the group with the **highest** pass rate and the
  group with the **lowest** pass rate (via `get_top_bottom_indices`),
  producing a 2x2 table. audit-AI uses this reduction so that tests which
  only support 2x2 tables (z-test, Fisher's exact test) can still be
  applied when there are more than two demographic groups — the
  comparison becomes "most-favored group vs. least-favored group."

Keep this "top vs. bottom group" behavior in mind: for >2 groups, the
z-test and Fisher's exact test below are not testing all groups jointly,
they are testing the two most extreme groups against each other.

## Practical-significance test: the 4/5ths rule

**Where:** `auditai.misc.proportion_test`, `auditai.misc.get_group_proportions`,
and the `min_props` output of `auditai.misc.compare_groups`
([`auditai/misc.py`](../auditai/misc.py)).

This isn't a p-value test — it implements the EEOC's "4/5ths rule" for
adverse impact. For each group, the pass rate is divided by the pass rate
of the highest-passing group, producing a ratio in `(0, 1]` where the
top group is always `1.0`. `bias_test_check` (see below) flags a value as
failing when this minimum ratio is `< 0.8`.

## Two-tailed z-test for proportions

**Where:** `auditai.stats.ztest`, which calls
`auditai.utils.crosstabs.crosstab_ztest`, which calls
`auditai.utils.general.two_tailed_ztest`.

Given two groups' pass counts and totals, `two_tailed_ztest` computes the
standard pooled two-proportion z-statistic:

```text
p1 = success1 / total1
p2 = success2 / total2
p_pooled = (success1 + success2) / (total1 + total2)
var = p_pooled * (1 - p_pooled) * (1/total1 + 1/total2)
z = (p1 - p2) / sqrt(var)
p_value = 2 * scipy.stats.norm.sf(abs(z))
```

This is only ever applied to a 2x2 table (via `top_bottom_crosstab`), so
with more than two groups it compares the highest- and lowest-passing
groups. Per the `ztest` docstring, `|z| > 1.960` corresponds to `p < .05`,
`|z| > 2.575` to `p < .01`, and `|z| > 3.100` to `p < .001`.

## Fisher's exact test

**Where:** `auditai.stats.fisher_exact_test`, a thin wrapper around
`scipy.stats.fisher_exact` applied to the (possibly top/bottom-reduced)
2x2 crosstab.

Returns the sample odds ratio and the exact hypergeometric p-value for
the null hypothesis that pass/fail is independent of group. Because
`scipy.stats.fisher_exact` only supports 2x2 tables, this is the same
"most-favored vs. least-favored group" comparison described above when
there are more than two groups.

## Chi-squared test of independence

**Where:** `auditai.stats.chi2_test`, a wrapper around
`scipy.stats.chi2_contingency` applied to the *full* `labels x pass/fail`
crosstab (not reduced to top/bottom groups).

Unlike the z-test and Fisher's test, this one is applied to the full
`n x 2` table, so it is a genuine joint test across all groups at once —
it answers "are pass rates independent of group membership across *all*
groups," not just the two most extreme ones.

## Bayes factor (Dirichlet/multinomial-Dirichlet)

**Where:** `auditai.stats.bayes_factor`, which delegates to
`auditai.utils.crosstabs.crosstab_bayes_factor` and
`crosstab_odds_ratio`; the log-Dirichlet term itself is
`auditai.utils.general.dirichln`.

This computes an analytical Bayes factor for independence in an `n x 2`
contingency table, adapted (per the docstring) from Albert, *Bayesian
Computation with R* (1st ed., 2007, pp. 178–184) — a Dirichlet-multinomial
model comparing the "independent" vs. "dependent" hypotheses for the
table given a Dirichlet prior (uniform, i.e. all-ones, by default; a
custom prior of the same shape can be supplied). The function also
returns an odds ratio between the highest- and lowest-passing groups
(`crosstab_odds_ratio`), reducing to the top/bottom groups first when
`top_bottom=True` (the default in `stats.bayes_factor`).

Per the docstring's own interpretation scale for the returned `BF`:

- `BF < 1`: supports dependence (i.e., supports bias)
- `1 < BF < 3`: marginal support for independence
- `3 < BF < 20`: moderate support for independence
- `20 < BF < 150`: strong support for independence
- `BF > 150`: very strong support for independence

`auditai.misc.bias_test_check` treats `BF > 3` as "passing" (no bias
detected).

## One-way ANOVA (for continuous, non-binary outcomes)

**Where:** `auditai.misc.anova`, a wrapper around `scipy.stats.f_oneway`.

Used for regression-style outputs where results are real-valued rather
than pass/fail. It splits `results` by each unique value in `labels`
(optionally restricted to `subset_labels`) and runs a one-way ANOVA
F-test on whether the groups have the same mean. This is listed in the
README under "Regression tasks" and is the only test in the library that
does not operate on a contingency table.

## Cochran–Mantel–Haenszel (CMH) test

**Where:** `auditai.stats.cmh_test`, using
`auditai.utils.cmh.extract_data` / `parse_matrix` for per-stratum counts.

This tests whether an association between group and pass/fail is
consistent across `K` strata (e.g. time periods or locations), each
represented as its own 2x2 pass/fail table. For each stratum the code
computes the classic CMH numerator and denominator components
(`extract_data`'s `c_num`/`c_den`, based on each stratum's observed count
vs. its expectation under independence, and the hypergeometric
variance), sums them across strata, and forms:

```text
CMH = (sum of per-stratum c_num)^2 / (sum of per-stratum c_den)
p_value = 1 - chi2.cdf(CMH, df=1)
```

The docstring explicitly notes that **no Yates continuity correction is
applied**, and explains why: a correction would lower the test statistic
and raise the p-value, which is a conservative choice in general
experimental settings but is explicitly rejected here because, in
adverse-impact monitoring, that conservatism "would systematically allow
marginal cases of bias to go undetected." The README describes this as
apparently the first open-source Python implementation of this test, which
the EEOC uses to evaluate adverse impact over time.

## Common (pooled) odds ratio across strata

**Where:** `auditai.stats.multi_odds_ratio`, using the same
`extract_data` per-stratum decomposition as `cmh_test`.

Pools per-stratum odds-ratio numerators/denominators
(`(pass_g0 * fail_g1) / total` and `(fail_g0 * pass_g1) / total`) across
all strata and divides their sums, giving a single Mantel–Haenszel-style
common odds ratio `r` summarizing the group effect across all `K` tables.
This value is fed into the Breslow-Day test below, and is also returned
alongside the CMH statistic by `test_cmh_bd`.

## Breslow-Day test of homogeneous association

**Where:** `auditai.stats.bres_day`.

Given a single stratum's 2x2 table and the common odds ratio `r` (from
`multi_odds_ratio`), this solves for the expected cell count under the
assumption that this stratum shares the common odds ratio (by finding the
root of a quadratic derived from the fixed marginals and `r`, then
deriving the other three expected cell counts from the margins), computes
a chi-squared-like statistic comparing the observed vs. expected count
scaled by the hypergeometric variance, and returns a per-stratum p-value.
`test_cmh_bd` (below) sums this statistic over all strata to get an
overall Breslow-Day statistic on `K-1` degrees of freedom, testing
whether the odds ratio is homogeneous across strata (a large statistic /
small p-value means the group effect is *not* consistent across strata,
i.e. the single pooled odds ratio is not a good summary).

**Honesty note:** the `bres_day` docstring's "References" section is left
blank in the source, and the code contains two commented-out lines
(alternate coefficient formulas) with no explanation of why they were
replaced. The algebra that remains matches the standard textbook
Breslow-Day approach (solving for expected counts consistent with a
common odds ratio, then a variance-scaled squared-deviation statistic),
but readers relying on the exact formula for a citation should verify it
independently rather than relying on the docstring, which does not supply
one.

## `auditai.stats.test_cmh_bd`: the CMH/Breslow-Day workflow

This is the "master function" (its own docstring's term) that ties the
above three together for a list of `K` per-stratum 2x2 tables: it computes
the common odds ratio (`multi_odds_ratio`), the CMH statistic and p-value
(`cmh_test`), and the summed Breslow-Day statistic and p-value (`bres_day`
per stratum). The intended reading, per the docstring's own worked
example (from McDonald's *Handbook of Biological Statistics*), is: a
**significant CMH test** says there is a consistent association between
group and outcome across strata; a **non-significant Breslow-Day test**
says that a single common odds ratio is an adequate summary of that
association (i.e., the effect size doesn't vary meaningfully by stratum).

## How the pairwise tests get orchestrated across thresholds

Three functions in `auditai/misc.py` wire the pairwise tests above
together for practical use, especially when `results` are continuous
scores rather than fixed pass/fail decisions:

- **`test_multiple(labels, decisions, tests=(...))`**: for a single fixed
  set of decisions, runs any subset of `{'ztest', 'fisher', 'chi2', 'BF',
  'prop'}` and returns a dict of results. This is the direct, single-call
  entry point if you already have binary decisions and don't need a
  threshold sweep.
- **`compare_groups(labels, results, low, high, num, comp_groups)`**:
  sweeps `num` thresholds between `low` and `high` (via `np.linspace`),
  and at each threshold builds the crosstab and runs all four pairwise
  tests. Exactly which table each test sees depends on how many groups
  there are: if `labels` has only 2 groups (crosstab already 2x2), all
  four tests run via `test_multiple` on that same 2x2 table. If there
  are **more than 2 groups**, the z-test and Fisher's test still run on
  the top/bottom-reduced 2x2 table (`top_bottom_crosstab`), but the
  chi-squared test and the Bayes factor are computed on the **full**
  `n x 2` crosstab across all groups — so in the >2-group case, the
  Bayes factor returned here is a joint measure across every group, not
  just the two most extreme ones (unlike `stats.bayes_factor`, whose
  default `top_bottom=True` does reduce to the extreme two groups).
  Thresholds where the crosstab degenerates to one dimension (everyone
  assigned the same decision) are skipped. It returns, per threshold, the
  minimum group pass-rate ratio and each test's p-value/Bayes factor —
  this is what `auditai.viz.plot_threshold_tests` plots.
- **`bias_test_check(labels, results, category=None, test_thresh=None)`**:
  the highest-level convenience function (shown in the README's usage
  example). If no `test_thresh` is given, it defaults to the mean of the
  two unique values (for already-binary results) or the median (for
  continuous results) via `default_thresh_value`. It calls
  `compare_groups` at that single threshold and prints a pass/fail line
  for each of the five checks, using these fixed cutoffs:

  | Check | Function/statistic | Source lambda (`check`) | Prints "passes" when |
  | --- | --- | --- | --- |
  | 4/5ths rule | `min_props` (min group pass-rate ratio) | `x < 0.8` | `ratio >= 0.8` |
  | Fisher exact | `fisher_ps` (p-value) | `x < 0.05` | `p >= 0.05` |
  | Chi-squared | `chi_ps` (p-value) | `x < 0.05` | `p >= 0.05` |
  | z-test | `z_ps` (p-value) | `x < 0.05` | `p >= 0.05` |
  | Bayes Factor | `bfs` | `x > 3.` | `BF <= 3` |

  Each entry's `check` lambda is written as a *failing* condition, and the
  surrounding loop prints "passes" whenever `check(x)` evaluates to
  `False` (and `x` is truthy — a value of exactly `0` falls through to the
  "fails" branch instead, since `stat_value and not check(...)` short-
  circuits on falsy `0`).

  **Important discrepancy, confirmed by running the code directly**: for
  the first four checks, "passes" lines up with the intuitive reading of
  the statistic (large p-value / high 4/5ths ratio → no detected bias).
  For the Bayes Factor check, it does not. Running
  `misc.bias_test_check` on a *perfectly balanced, no-difference* dataset
  (`labels=[0]*4+[1]*6`, `results=[.25,.25,.75,.75,.25,.25,.25,.75,.75,.75]`,
  the exact case in `auditai/tests/test_misc.py::test_bias_test_check_all_pass`)
  gives `BF ≈ 0.888` and prints `*passes Bayes Factor test*`. Running it on
  a *perfectly separated, maximally biased* dataset (`labels=[0]*4+[1]*6`,
  `results=[0]*4+[1]*6`) gives `BF ≈ 88.8` and prints
  `*fails Bayes Factor test*`. That is the reverse of the interpretation
  scale documented on `crosstab_bayes_factor`/`stats.bayes_factor`
  themselves (where `BF > 150`/`BF > 20` is *strong-to-very-strong support
  for independence*, i.e. evidence *against* bias, and `BF < 1` supports
  dependence, i.e. evidence *for* bias). In other words, **the "Bayes
  Factor" pass/fail line printed by `bias_test_check` is inverted relative
  to how the Bayes factor is documented and interpreted everywhere else in
  this library** — a large, "strong evidence of no bias" BF is reported as
  a failure, and a small, "some evidence of bias" BF is reported as a
  pass. If you use `bias_test_check`, we recommend reading the raw BF
  value yourself (via `compare_groups`) using the scale in the Bayes
  factor section above, rather than trusting the printed "passes"/"fails"
  label for that one line.

## Threshold sweeps for a fitted classifier

When you have a fitted `sklearn`-style classifier rather than pre-computed
decisions, two more entry points in `auditai/simulations.py` sweep
decision thresholds directly against a dataframe:

- **`get_bias_chi2_pvals(clf, df, feature_names, categories, low, high, num)`**:
  for each of `num` thresholds, marks the top `(1 - threshold)` proportion
  of the classifier's decision scores as "matched" and runs
  `scipy.stats.chi2_contingency` (the same chi-squared test of
  independence as `stats.chi2_test`) for each demographic category. Used
  by `auditai.viz.plot_bias_pvals`.
- **`generate_bayesfactors(clf, df, feature_names, categories, ...)`** and
  its helper **`sim_beta_ratio(table, threshold, prior_strength,
  hyperparam, N, return_bayes)`**: for each pair of groups within a
  category, model each group's match probability as a Beta posterior
  (`Beta(alpha + successes, beta + failures)`, with `alpha`/`beta` set
  according to `prior_strength` — `'weak'`, `'strong'`, `'uniform'`, or a
  custom `hyperparam` tuple), then draw `N` Monte Carlo samples of each
  group's probability and take their ratio. This yields simulated means,
  standard deviations, and 95% credible intervals for the group-to-group
  probability ratio, and (`return_bayes=True`) a Bayes factor defined as
  `P(ratio in [0.8, 1.25]) / (1 - P(ratio in [0.8, 1.25]))` — i.e., the
  posterior odds that the ratio falls inside a 4/5ths-rule-derived "no
  practical bias" band versus outside it. This is a simulation-based
  Bayesian approach, not a closed-form test, and its Bayes factor is
  defined differently from (and is not directly comparable to) the
  analytical Bayes factor in `stats.bayes_factor` / `crosstab_bayes_factor`.
- **`classifier_posterior_probabilities(clf, df, feature_names, categories,
  low, high, num)`**: similar setup, but for each individual demographic
  value (not pairs) it computes a Beta posterior with a fixed Jeffreys-like
  prior (`alpha = successes + 0.5`, `beta = failures + 0.5`) and reports
  the posterior mean and 95% credible interval of that group's match
  probability at each threshold. Used by `auditai.misc.make_bias_report`
  for the bar-plot data consumed by `auditai.viz`.

## Not a hypothesis test, but related: mutual information

**Where:** `auditai.misc.one_way_mi`.

This computes `sklearn.metrics.mutual_info_score` between each feature and
a group column, and separately between each feature and the target
variable, after binning both into a joint histogram
(`np.histogramdd`). It is an information-theoretic association measure,
not a significance test — it has no associated null distribution or
p-value in this implementation, and is included here only because it is
sometimes reached for in the same bias-auditing workflows. Use it to get a
relative sense of which features carry the most information about group
membership vs. about the outcome, not as a pass/fail check.

## Practical guidance on picking a test

Reading across the functions above and the project's own
[`examples/implementation_suggestions.md`](../examples/implementation_suggestions.md):

- If you have **two groups and fixed pass/fail decisions**: Fisher's
  exact test (`stats.fisher_exact_test`) is exact and appropriate at any
  sample size, including small samples where the chi-squared
  approximation is unreliable. The z-test (`stats.ztest`) is a normal
  approximation that is standard practice in EEOC/adverse-impact contexts
  but is best trusted with reasonably large per-group sample sizes.
- If you have **more than two groups and fixed pass/fail decisions**:
  the chi-squared test (`stats.chi2_test`) tests all groups jointly; the
  z-test and Fisher's test in this codebase will only ever compare the
  single highest- and lowest-passing groups against each other
  (`top_bottom_crosstab`).
- If you want a **practical-significance** check independent of sample
  size (which can make p-values misleadingly small or large): use the
  4/5ths ratio (`misc.proportion_test` / the `min_props` output of
  `misc.compare_groups`), as recommended by the EEOC's Uniform Guidelines.
- If you want a single number that trades off **effect size and sample
  size** together, or want to state evidence *for* the null of no bias
  (something p-values cannot do), use the analytical Bayes factor
  (`stats.bayes_factor`) or, for a distributional/credible-interval view,
  the simulation-based `simulations.generate_bayesfactors` /
  `sim_beta_ratio`.
- If your outcome is **continuous rather than pass/fail** (a regression
  target, not a binary decision): use `misc.anova`, or pick a threshold
  and fall back to the binary tests above.
- If you need to check for bias **consistently across multiple time
  periods or locations** rather than in one snapshot: use
  `stats.test_cmh_bd`, which reports both whether there is a
  significant overall association (CMH) and whether a single pooled
  odds ratio is an adequate summary of it across strata (Breslow-Day).
- `bias_test_check` and `compare_groups` are the convenience layer that
  runs the 4/5ths ratio, z-test, Fisher's test, chi-squared test, and
  Bayes factor together at one or many thresholds, and are the fastest
  way to get all five practical/statistical-significance views at once,
  as shown in the top-level README usage example.
