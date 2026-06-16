# Research Plan: Is an AI-Driven Jobs Apocalypse Already Visible in U.S. Data?

A practical, Python-first plan for descriptive and causal analysis of the productivity / pay / profits / sector-exposure pattern, with embedded refreshers on the underlying economics.

---

## 0. How to Use This Plan

The plan is organized as **five phases** that map to the analytical layers in `high-level-overview.md`:

1. Build the data stack and replicate the headline aggregate facts (description).
2. Quantify the productivity–pay gap and verify it survives measurement choices (robustness).
3. Bring in the capital side: labor share, profit share, markups (distribution).
4. Move to sector-level panels with AI-exposure scores (cross-section).
5. Causal identification: event studies, DiD, growth accounting (attribution).

Each phase lists: (a) the **question being answered**, (b) **exact variables and series IDs** from authoritative U.S. sources, (c) the **method**, and (d) a short **concept refresher** so the analysis also acts as a study guide.

The recommended ordering is sequential — do not skip ahead to causal inference until the descriptive pattern is locked in and stress-tested.

---

## 1. Setup

### 1.1 Authoritative U.S. data sources (all free, public)

| Source | What it gives you | Access |
| --- | --- | --- |
| **FRED** (St. Louis Fed) | One-stop API for most macro series; aliases for BLS, BEA, Census, Fed data | `fredapi` Python package; free API key at fred.stlouisfed.org |
| **BLS** (Bureau of Labor Statistics) | Productivity and Costs program, CES, OEWS, CPI, ECI | `bls.gov/data`, public API, or via FRED |
| **BEA** (Bureau of Economic Analysis) | NIPA tables (GDP, GDI, corporate profits), Industry Accounts, fixed assets | `bea.gov/data`, BEA API |
| **Federal Reserve Board** | Industrial production, financial accounts (Z.1), capital flows | FRED mirrors most series |
| **Census Bureau** | Business Dynamics Statistics (BDS), Annual Business Survey (incl. AI module), QCEW | `census.gov/data` and direct download |
| **World Bank / OECD** | Out of scope per your constraint (U.S. only), but their definitions of TFP and labor share are useful references |

### 1.2 Python toolchain

```bash
pip install --break-system-packages \
  pandas numpy statsmodels linearmodels \
  fredapi requests beautifulsoup4 \
  matplotlib seaborn plotly \
  arch ruptures  # structural breaks
```

- `pandas` / `numpy`: data wrangling.
- `statsmodels`: OLS, time series, HP filter, structural breaks.
- `linearmodels`: panel regressions with fixed effects, IV, DiD.
- `fredapi`: pulls FRED series by ID into DataFrames.
- `arch`: ARCH/GARCH, Bai-Perron-style tests.
- `ruptures`: change-point detection (a good Hamilton-filter alternative for trend breaks).

### 1.3 Project layout suggestion

```
AI-Jobs-Apocalypse-Analysis/
├── high-level-overview.md
├── research-plan.md           ← this file
├── data/
│   ├── raw/                   ← downloaded csv/xlsx from BLS/BEA
│   └── derived/               ← cleaned parquet files
├── notebooks/
│   ├── 01_macro_descriptive.ipynb
│   ├── 02_productivity_pay_gap.ipynb
│   ├── 03_factor_shares.ipynb
│   ├── 04_sector_panel.ipynb
│   └── 05_causal.ipynb
└── src/
    ├── fetch.py               ← FRED / BEA / BLS pull helpers
    └── plots.py
```

---

## 2. Phase 1 — Descriptive Macro Pattern

**Goal:** verify or refute that the four headline facts (rising productivity, weak real wages, fast GDP per person, rising profit share) are visible in current U.S. aggregate data.

### 2.1 Productivity

#### Refresher

There are three productivity concepts, and conflating them is the single most common analytical error:

- **Labor productivity** = real output ÷ labor input. Usually expressed as *output per hour*. Easy to measure but tells you nothing about *why* it rose.
- **Multifactor (or total factor) productivity (TFP / MFP)** = the residual after subtracting the contributions of labor and capital inputs from output growth. Formally, in a Cobb-Douglas frame:
  - $\Delta \ln Y = \alpha \Delta \ln K + (1-\alpha) \Delta \ln L + \Delta \ln A$
  - $\Delta \ln A$ is the **Solow residual** — what we attribute to technology, organization, or anything not captured by measured K and L. This is where "AI productivity gains" would show up if real.
- **Output per worker**: similar to per hour but contaminated by changes in hours worked per worker (e.g., remote work, part-time share).

Use *output per hour* as the headline, but always cross-check with TFP.

#### Series to pull

| Concept | Series ID | Source | Frequency |
| --- | --- | --- | --- |
| Nonfarm business labor productivity (output/hour, index) | `OPHNFB` (FRED) / `PRS85006092` (BLS) | BLS | Quarterly |
| Nonfarm business real output | `OUTNFB` | BLS | Quarterly |
| Nonfarm business hours | `HOANBS` | BLS | Quarterly |
| Manufacturing labor productivity | `OPHMFG` | BLS | Quarterly |
| Multifactor productivity, private nonfarm business | BLS MFP tables (no FRED) | BLS | Annual |
| Industry-level labor productivity | BLS Productivity by Industry | BLS | Annual |

#### What to compute

1. Year-over-year growth in `OPHNFB` and plot against a 10- and 20-year moving average. Question: is the recent growth rate unusually high relative to the post-2005 trend?
2. Same for MFP. (MFP is annual and revises a lot — be patient.)
3. A **trend-break test** (see §3.3) to ask whether the slope changed around 2020 or 2023.

### 2.2 GDP per person

#### Refresher

Real GDP per capita differs from labor productivity because:

$$\frac{Y}{Pop} = \underbrace{\frac{Y}{H}}_{\text{labor productivity}} \times \underbrace{\frac{H}{E}}_{\text{hours per worker}} \times \underbrace{\frac{E}{LF}}_{\text{employment rate}} \times \underbrace{\frac{LF}{Pop_{16+}}}_{\text{LFPR}} \times \underbrace{\frac{Pop_{16+}}{Pop}}_{\text{demography}}$$

So GDP per capita can rise even with flat productivity if employment or participation rises, and vice versa. The decomposition above is the diagnostic.

#### Series to pull

| Concept | Series ID | Notes |
| --- | --- | --- |
| Real GDP | `GDPC1` | Quarterly, chained 2017 dollars |
| Real GDP per capita | `A939RX0Q048SBEA` | Quarterly |
| Civilian population (16+) | `CNP16OV` | Monthly |
| Employment level | `PAYEMS` (establishment) and `CE16OV` (household) | Monthly |
| Labor force participation rate | `CIVPART` | Monthly |
| Average weekly hours, all employees | `AWHAETP` | Monthly |

#### What to compute

1. Decompose YoY growth in `A939RX0Q048SBEA` into the five terms above. This is just identity arithmetic but it isolates whether the per-capita number is rising because of productivity or because of demography / employment.
2. Compare per-capita growth to the 2.5% threshold mentioned in the overview. Note that 2.5% is *very* fast by post-2000 standards (long-run average is ~1.7%).

### 2.3 Real wages and compensation

#### Refresher — and the most common pitfall

There are at least eight ways to measure "wages" and they tell different stories:

- **Average hourly earnings** (CES, production & nonsupervisory or all employees) — easy, monthly, but excludes benefits.
- **Average hourly compensation** (BLS Productivity & Costs) — includes employer-paid benefits and is the right series to compare to productivity.
- **Median weekly earnings** (CPS) — robust to top-coding and skew.
- **Employment Cost Index (ECI)** — fixed-weight, controls for occupation/industry mix shifts; the cleanest measure of "wage pressure".
- **Real Personal Income** — broader still, includes investment income (don't use for the labor-share question).

Deflator choice matters: **CPI-U** runs hotter than **PCE** and the **GDP deflator**, and the productivity series uses an output deflator, not CPI. Comparing productivity (output-deflated) with wages (CPI-deflated) is a common mistake that mechanically widens the gap. To compare apples to apples, deflate both with the **nonfarm business output deflator** (or use BLS's own `RCPHBS` series).

#### Series to pull

| Concept | Series ID | Notes |
| --- | --- | --- |
| Real hourly compensation, nonfarm business | `COMPRNFB` (FRED) / `PRS85006152` (BLS) | Output-deflated — use this for the productivity gap |
| Real compensation per hour, business | `RCPHBS` | Alternative deflator |
| Real average hourly earnings, all employees | `CES0500000003` (nominal) ÷ `CPIAUCSL` | CPI-deflated |
| Median real weekly earnings | `LES1252881600Q` | CPI-deflated |
| Employment Cost Index, total comp, private | `ECIWAG` / `CIU2010000000000A` | Quarterly, fixed weights |
| PCE price index (preferred deflator) | `PCEPI` | Monthly |
| CPI-U | `CPIAUCSL` | Monthly |
| GDP deflator | `GDPDEF` | Quarterly |

#### What to compute

1. Index `OPHNFB` and `COMPRNFB` to 100 at 2000 Q1 and plot together. The wedge between them is the *productivity–pay gap*, properly measured.
2. Repeat with `LES1252881600Q` and average wages to show the **distributional** wedge (median vs. mean) — useful but a different story.
3. Always show at least two deflators side by side as a robustness panel.

### 2.4 Corporate profits and labor / capital share

#### Refresher

The **labor share** is labor compensation divided by total income generated in production:

$$LS = \frac{\text{Compensation of employees}}{\text{Gross value added}}$$

In NIPA, total income (GDI) is split among:

- Compensation of employees
- Proprietors' income (mixed — part labor, part capital)
- Rental income
- Corporate profits
- Net interest
- Taxes on production net of subsidies
- Consumption of fixed capital (depreciation)

The BLS publishes a **labor share for the nonfarm business sector** that handles the proprietors-income ambiguity by imputing a labor portion. Use that, not a hand-rolled NIPA calculation, unless you want to learn the imputation.

**Profit share** is the reciprocal-ish concept: corporate profits ÷ GDP (or ÷ GVA). The "labor share fell, profit share rose" narrative is real over 1980–2014 but the post-pandemic move is small and noisy — be careful with start-date cherry-picking.

#### Series to pull

| Concept | Series ID | Notes |
| --- | --- | --- |
| Labor share, nonfarm business | `PRS85006173` | The headline series; index, 2017=100 |
| Compensation of employees | `COE` | NIPA, quarterly |
| Gross value added, nonfinancial corporate business | `A455RC1Q027SBEA` | Denominator option |
| Corporate profits with IVA & CCAdj | `CP` | Quarterly, NIPA |
| Corporate profits as share of GDP | construct: `CP` ÷ `GDP` | |
| Nonfinancial corporate profits per unit of real GVA | `A466RD3Q052SBEA` | Markup-like measure |
| Net operating surplus, nonfinancial corporate | `W328RC1Q027SBEA` | A cleaner "capital income" proxy |

#### What to compute

1. Plot labor share (`PRS85006173`) over 1947–present. Identify break points visually and statistically (§3.3).
2. Plot corporate profits / GVA. Decompose into unit profits, unit labor costs, and unit non-labor costs using NIPA Table 1.15 — this is the standard "what's behind the profit margin" view and shows whether high profits reflect AI-style productivity or just pricing power.
3. Compute the **markup proxy**: price ÷ unit labor cost. Rising markups + falling labor share is the De Loecker–Eeckhout pattern that AI worries draw on.

### 2.5 Phase 1 deliverable

A single notebook (`01_macro_descriptive.ipynb`) producing:

- 6–8 charts of headline trends, all on consistent date ranges and deflators.
- A one-page summary table: latest level, 1-year change, 5-year average, 20-year average, and a "Z-score" of the latest change relative to the 20-year distribution.

If, after Phase 1, the four headline facts don't all show up clearly, that's already a finding — the article's premise is partly empirically wrong and the project pivots toward *which* parts are visible.

---

## 3. Phase 2 — The Productivity–Pay Gap, Carefully

**Goal:** make the gap claim survive measurement choices and statistical scrutiny.

### 3.1 Constructing the gap properly

The canonical EPI chart uses CPI-deflated production-worker wages against output-deflated productivity. The Bivens-Mishel response to critics decomposes the gap into:

1. **Deflator wedge** (output prices rose less than consumer prices) — typically ~30–40% of the gap.
2. **Compensation–wages wedge** (benefits grew faster than wages) — typically ~15–25%.
3. **Within-labor inequality** (median fell behind average) — typically ~30%.
4. **Net-of-depreciation wedge** (gross vs. net productivity) — small.
5. **Residual** — what's left and is sometimes labeled labor-share decline.

If you want to be honest, you do all five decompositions. The first three explain *most* of the headline gap and are not, in themselves, evidence of AI.

#### Method (Python)

```python
import pandas as pd
from fredapi import Fred
fred = Fred(api_key=API_KEY)

series = {
    "prod":        "OPHNFB",
    "comp_real":   "COMPRNFB",   # output-deflated
    "ahe_nom":     "CES0500000003",
    "cpi":         "CPIAUCSL",
    "pce":         "PCEPI",
    "gdpdef":      "GDPDEF",
    "median_real": "LES1252881600Q",
}
df = pd.concat({k: fred.get_series(v) for k, v in series.items()}, axis=1)
df = df.resample("Q").mean().dropna(how="all")
```

Then build five versions of the gap (production-worker vs. all-employee, CPI vs. PCE, mean vs. median, wages vs. compensation) and show them all. The honest narrative falls out of the comparison.

### 3.2 Refresher: indexing and growth rates

- **Geometric mean** for compounding rates (`(1 + r1)(1 + r2)... = (1 + r_avg)^n`).
- Use **log differences** (`np.log(x).diff()`) for growth rates above ~10% to avoid the asymmetric bias of simple differences.
- When indexing, pick a base period *before* any candidate structural break, not in the middle of one.

### 3.3 Trend-break tests

You want to know: did productivity growth (or the gap, or the labor share) shift at a specific date?

Three useful approaches, in increasing sophistication:

1. **Chow test** with a pre-specified break date (e.g., 2020 Q1 or 2022 Q4 / ChatGPT). Simple but cheats — you chose the date.
2. **Bai-Perron** (`ruptures` package or `statsmodels` `breaks_cusumolsresid`): tests for an unknown number of breaks at unknown dates with critical values that account for the search.
3. **Hamilton filter** (not the HP filter — Hamilton 2018 argued the HP filter is spurious): regress y(t+h) on y(t)…y(t-3), use residuals as cyclical component, the fitted as trend. The `statsmodels.tsa.filters.hp_filter` is still the most cited though, so report both if you use trends.

A clean trend-break write-up: report the break date, the pre- and post-break slope, the F-statistic, and a chart with both fitted segments overlaid.

### 3.4 Phase 2 deliverable

`02_productivity_pay_gap.ipynb` containing the gap decomposition (the five wedges), the trend-break tests on productivity and labor share, and a written conclusion of the form: *"Of the headline X% gap, A% is deflator, B% is benefits, C% is within-labor inequality, D% is labor-share decline."*

---

## 4. Phase 3 — Sector-Level Panel and AI Exposure

**Goal:** if the AI hypothesis is correct, the pattern should appear earlier and more strongly in AI-exposed industries.

### 4.1 Refresher: what "AI exposure" means

There are three standard exposure measures in the literature, each with a different theory of impact:

- **Felten, Raj, Seamans (FRS) AI Occupational Exposure (AIOE)**: links O*NET work activities to AI benchmark domains; an occupation-level score. Public download.
- **Webb (2019)** occupational AI/robot exposure: based on patent text vs. occupation task descriptions.
- **Acemoglu–Restrepo / Eloundou et al. (GPT exposure)**: task-level scores for what LLMs in particular can do (the "GPTs are GPTs" paper from OpenAI/UPenn).

Map occupation-level exposure to industry-level using **BLS OEWS occupation × industry employment shares**:

$$E_j = \sum_o s_{o,j} \cdot \text{exposure}_o$$

where $s_{o,j}$ is occupation $o$'s share of employment in industry $j$.

### 4.2 Series to pull

| Concept | Source | Notes |
| --- | --- | --- |
| Industry labor productivity (output/hour) | BLS Productivity by Industry tables | NAICS 3- or 4-digit |
| Industry employment, hours, compensation | BLS QCEW + CES | QCEW is admin data, very granular |
| Industry gross output, value added, KL inputs | BEA Industry Economic Accounts | Annual, KLEMS-style detail |
| Occupation × industry employment | BLS OEWS | Annual matrix |
| AIOE scores | Felten/Raj/Seamans public release | Occupation level |
| GPT exposure scores | Eloundou et al. public release | Occupation level |
| AI adoption (firm-level) | Census Annual Business Survey, AI module 2018–2023 | Industry aggregates available |
| Industrial Production by industry | Federal Reserve G.17 | Monthly, narrower coverage |

### 4.3 What to estimate

#### 4.3.1 Cross-section snapshot

Rank industries by AI exposure. Plot, for each industry, the change in productivity / wages / labor share from 2019→2024 against the exposure score. A simple scatter with a regression line is the right first look.

#### 4.3.2 Panel: two-way fixed-effects DiD with continuous treatment

Run, on annual industry-level data $j, t$:

$$y_{j,t} = \beta \cdot (\text{Exposure}_j \times \mathbb{1}[t \ge 2022]) + \alpha_j + \lambda_t + \varepsilon_{j,t}$$

- $y$ = productivity growth, real wage growth, or labor share.
- $\alpha_j$ industry fixed effects (absorbs time-invariant industry differences).
- $\lambda_t$ year fixed effects (absorbs common shocks like the pandemic).
- $\beta$ is the differential effect on AI-exposed industries after the treatment date.

In Python:

```python
from linearmodels.panel import PanelOLS
df = df.set_index(["industry", "year"])
mod = PanelOLS.from_formula(
    "y ~ 1 + exposure_post + EntityEffects + TimeEffects",
    data=df
).fit(cov_type="clustered", cluster_entity=True)
```

**Identification assumptions you must defend:**

- **Parallel pre-trends**: exposed and non-exposed industries had similar trends *before* the treatment date. Test by interacting exposure with year dummies and plotting the coefficients — flat coefficients pre-treatment, divergence post.
- **No anticipation**: industries didn't change behavior in expectation of LLMs before late 2022.
- **No confounding shocks** hitting exposed industries differentially at the same time (post-pandemic remote-work normalization is the biggest worry — controls for tradable-services share help).

#### 4.3.3 Shift-share / Bartik

For wage outcomes specifically, use a **Bartik instrument**: the predicted change in industry wages from national wage trends weighted by the local industry mix. This isn't strictly necessary here but is the canonical way to handle the endogeneity of industry-level exposure scores.

### 4.4 Phase 3 deliverable

`04_sector_panel.ipynb` with:

- Map of industry exposure scores (sanity check — the highest-exposure industries should be things like software, finance, professional services, not agriculture).
- Cross-sectional scatter plots (exposure vs. outcome change).
- Panel DiD coefficient table.
- Event-time plot (the parallel-trends check).

---

## 5. Phase 4 — Causal Inference and Attribution

**Goal:** move from "the pattern is correlated with AI exposure" to "AI is plausibly causal." Be honest that this is hard.

### 5.1 Refresher: the identification ladder

For a claim that AI *caused* the pattern, you need to rule out reverse causation, omitted variables, and selection. From weakest to strongest:

| Method | Identifying assumption | Use case here |
| --- | --- | --- |
| **OLS with controls** | All confounders observed | Almost never credible alone |
| **Fixed effects** (panel) | Confounders are time-invariant or industry-invariant | Phase 3 spec |
| **DiD** | Parallel pre-trends | The right baseline for AI shock |
| **Event study** | Same as DiD, but flexible over time | Best descriptive causal evidence around a discrete event like ChatGPT launch |
| **IV / shift-share** | Instrument relevance + exclusion | Useful for endogenous exposure |
| **Synthetic control** | Donor pool can reconstruct counterfactual | When treatment is concentrated in a few units |
| **RCT** | Random assignment | Not available macro-level |

### 5.2 Event study around ChatGPT (Nov 2022) / GPT-4 (Mar 2023)

The cleanest "discrete shock" the literature uses. Estimate, for each industry $j$:

$$y_{j,t} = \sum_{k \ne -1} \beta_k \cdot (\text{Exposure}_j \times \mathbb{1}[t = t^* + k]) + \alpha_j + \lambda_t + \varepsilon_{j,t}$$

Plot the $\beta_k$ coefficients with confidence intervals. Pre-period coefficients near zero with monotone divergence post-shock is the qualitative pattern you'd expect under the AI hypothesis.

Quarterly data is preferable here because the shock is recent. Use QCEW for industry employment / wages.

### 5.3 Growth accounting decomposition

#### Refresher

The **Solow decomposition** is the textbook tool for attributing output growth:

$$\Delta \ln Y = s_K \Delta \ln K + s_L \Delta \ln L + \Delta \ln A$$

where $s_K, s_L$ are factor income shares (read from NIPA). Compute the residual $\Delta \ln A$ and see whether it accelerates in recent years.

Refinements that matter for AI:

- **Capital quality / composition**: separate ICT capital from other capital using BEA fixed-asset tables. AI-related capital (computers, software, IP products) is the relevant sub-aggregate. Series: `K1NTOTL1ES000` (private nonresidential), plus BEA detailed asset categories for "Information processing equipment" and "Intellectual property products."
- **Labor quality**: BLS provides a labor composition adjustment (educational/experience mix).
- **Sectoral aggregation**: do this industry-by-industry then aggregate; the aggregate residual hides sector-level differences.

If the TFP residual is rising and rising fastest in AI-capital-intensive industries, that's the strongest piece of purely-from-data evidence you can offer.

### 5.4 Synthetic control (optional, advanced)

If you want to argue "U.S. productivity is unusual relative to peers", synthetic control on cross-country data is the right tool — but you constrained to U.S. only, so skip unless you change your mind.

A within-U.S. synthetic control is possible at the state or metro level: construct a synthetic "low-AI-exposure" state from a weighted average of states and compare to actual high-exposure states (e.g., California vs. its synthetic twin). Data: BEA state GDP, BLS QCEW state-industry employment.

### 5.5 Honest limits — write these up explicitly

- The post-2022 window is ~3 years; standard errors will be wide.
- ChatGPT exposure proxies the marginal LLM, not AI broadly — pre-LLM AI (recommender systems, computer vision) is older.
- The pandemic confound is enormous. Any 2019→2024 comparison is partly post-COVID normalization.
- Capital is mismeasured. Software and AI investment is partially expensed, partially capitalized; BEA has changed treatment over time.
- The labor-share decline began ~2000, not 2022. AI cannot explain the long-run trend; at best it can explain *acceleration* of an existing trend.

### 5.6 Phase 4 deliverable

`05_causal.ipynb` with the event study, the growth-accounting decomposition with ICT-capital detail, and a "limits and caveats" written section. The honest conclusion is likely: *"Pattern partially visible; causal attribution to AI cannot yet be sustained at conventional significance levels; revisit in 2027."*

---

## 6. Measurement Pitfalls Checklist

Print this and tape it to your monitor:

- [ ] Are productivity and wages deflated with the **same** price index?
- [ ] Are you using **compensation** (incl. benefits) not just **wages**?
- [ ] Are you using **median** earnings for inequality questions, not the mean?
- [ ] Have you separated **gross** from **net** (depreciation) measures?
- [ ] Are you using **hourly** measures, or did you accidentally use per-worker (contaminated by hours)?
- [ ] Is your base year *before* the candidate structural break, not inside it?
- [ ] Have you tested for **parallel pre-trends** before claiming a DiD effect?
- [ ] Have you clustered standard errors at the **industry** level for panel work?
- [ ] Have you checked whether the pandemic confound explains the post-2020 pattern by stopping the series in 2019 and re-running?
- [ ] Have you cross-checked aggregate findings against industry detail (BEA Industry vs. NIPA)?

---

## 7. Recommended Order, with Time Budget

| Week | Phase | Deliverable | Concept refresher embedded |
| --- | --- | --- | --- |
| 1 | Setup + data fetching scripts | `src/fetch.py` pulling all listed FRED/BEA/BLS series | None — engineering |
| 2 | Phase 1 (descriptive macro) | `01_macro_descriptive.ipynb` + headline-fact summary table | Three productivity concepts; GDP-per-capita identity |
| 3 | Phase 2 (productivity-pay gap) | `02_productivity_pay_gap.ipynb` with five-wedge decomposition | Deflator choice; growth-rate computation; trend-break tests |
| 4 | Phase 3a (sector descriptive) | Cross-section scatter plots, exposure rankings | Occupational exposure construction; OEWS crosswalk |
| 5 | Phase 3b (panel DiD) | `04_sector_panel.ipynb` with two-way FE results | DiD identifying assumptions; clustered SEs; parallel pre-trends |
| 6 | Phase 4 (causal) | `05_causal.ipynb` event study + Solow decomposition | Identification ladder; growth accounting; ICT capital |
| 7 | Synthesis | A short markdown write-up tying findings together | None — composition |

If you're working part-time, double the timeline. The data-fetching scripts are the boring foundation; budget more time for week 1 than feels right.

---

## 8. Key References (free, public)

For the economics:

- Solow, R. (1957). "Technical Change and the Aggregate Production Function." *Review of Economics and Statistics*. — Foundational growth-accounting paper.
- Bivens, J. & Mishel, L. (2015). "Understanding the Historic Divergence Between Productivity and a Typical Worker's Pay." EPI. — The productivity-pay gap canonical write-up.
- Karabarbounis, L. & Neiman, B. (2014). "The Global Decline of the Labor Share." *QJE*. — The labor-share-decline literature.
- De Loecker, J., Eeckhout, J. & Unger, G. (2020). "The Rise of Market Power and the Macroeconomic Implications." *QJE*. — Markup-rise evidence.
- Acemoglu, D. & Restrepo, P. (2022). "Tasks, Automation, and the Rise in U.S. Wage Inequality." *Econometrica*. — Task-framework for automation impacts.
- Felten, E., Raj, M. & Seamans, R. (2021). "Occupational, Industry, and Geographic Exposure to Artificial Intelligence." *Strategic Management Journal*. — The AIOE measure.
- Eloundou, T. et al. (2023). "GPTs are GPTs: An Early Look at the Labor Market Impact Potential of LLMs." OpenAI/UPenn working paper. — LLM-specific exposure.
- Brynjolfsson, E., Li, D. & Raymond, L. (2023). "Generative AI at Work." NBER. — One of the first AI-on-productivity RCT-style studies (call-center workers).
- Hamilton, J. (2018). "Why You Should Never Use the Hodrick-Prescott Filter." *Review of Economics and Statistics*. — The HP-filter critique.

For the data:

- BLS Productivity & Costs methodology handbook: bls.gov/lpc
- BEA NIPA Handbook: bea.gov/resources/methodologies
- FRED ALFRED (real-time vintages) — useful if you want to redo analysis as data was originally released.

---

## 9. What Success Looks Like

By the end of week 7 you will have, in this folder, evidence for one of three possible verdicts:

1. **Pattern is visible and concentrated in AI-exposed industries** — the strongest case for the article's hypothesis, but still well short of "proven."
2. **Pattern is visible in aggregate but not correlated with AI exposure** — suggests other drivers (pricing power, demographics, post-COVID).
3. **Pattern is not robustly visible once measurement choices are corrected** — the article overstated; common.

Any of the three is a real finding and worth writing up.
