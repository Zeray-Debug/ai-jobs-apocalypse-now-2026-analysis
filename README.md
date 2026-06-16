# AI Jobs Apocalypse Analysis

An empirical investigation into whether the U.S. economy is already showing signs of an AI-driven labor-market disruption — rising productivity, weak real wage growth, above-trend GDP per capita, and a growing capital share of income.

## Core Question

Is the pattern some analysts associate with an early AI-driven "jobs apocalypse" already visible in U.S. macroeconomic data?

- Sharply rising productivity
- Weak real wage growth
- Real GDP per person growing above ~2.5%
- Higher corporate profits and profit share

## Project Structure

```
├── data/
│   ├── raw/            # Cached CSV files pulled from FRED
│   └── derived/        # Transformed / intermediate datasets
├── notebooks/
│   ├── phase1_walkthrough.ipynb       # Guided tour of the U.S. macro backdrop
│   ├── 02_productivity_pay_gap.ipynb  # Phase 2: five-wedge gap decomposition + trend breaks
│   ├── 03_sector_panel.ipynb          # Phase 3: AI-exposure cross-section, DiD, event study
│   └── 04_causal.ipynb                # Phase 4: quarterly event study + Solow growth accounting
├── outputs/
│   ├── charts/         # Generated PNG charts
│   └── summary_table.csv
├── src/
│   ├── fetch.py        # FRED data fetching and caching helpers
│   ├── phase1.py       # Phase 1 analysis script (productivity, GDP, wages, labor share)
│   ├── phase2.py       # Phase 2 analysis script (gap decomposition, trend-break tests)
│   ├── phase3.py       # Phase 3 analysis script (AI-exposure panel, DiD, event study)
│   └── phase4.py       # Phase 4 analysis script (event study, growth accounting, ICT capital)
├── high-level-overview.md   # Analytical framework and methodology
├── research-plan.md         # Detailed research plan
└── pyproject.toml
```

## Analytical Framework

The analysis proceeds in layers:

1. **Productivity Analysis** — Is output per hour worked accelerating?
2. **GDP per Capita Decomposition** — What's driving per-capita growth: productivity, hours, employment, or participation?
3. **Productivity–Pay Gap** — Are real wages tracking productivity, or is the gap widening?
4. **Labor vs. Capital Share** — Is national income shifting from labor to capital?
5. **Attribution** — If the pattern exists, is AI the most plausible explanation?

See [`high-level-overview.md`](high-level-overview.md) for the full conceptual framework and [`research-plan.md`](research-plan.md) for the detailed plan.

## Phase 2 — The productivity-pay gap, carefully

`src/phase2.py` and `notebooks/02_productivity_pay_gap.ipynb` build the headline
productivity-pay gap with consistent measurement and decompose it into five
additive wedges (Bivens-Mishel 2015 style), then test whether the trend actually
broke around COVID (2020) or ChatGPT (2022 Q4).

**Key findings (cumulative since 2000):**

- The gap between gross productivity and the typical worker's real wage is ~40 pp.
- It decomposes into: deflator ~29%, labor-share decline ~40%, within-labor
  inequality ~16%, benefits ~10%, depreciation ~5%. The five wedges reconcile to
  the observed median within ~1 pp (a genuine accounting identity).
- Statistically located trend breaks (Bai-Perron) sit at **1997 and 2008, not 2022**.
  Productivity decelerated to ~1.6%/yr after 2008; the labor-share decline began ~2000.
- **Verdict:** the gap is real but mostly a measurement-and-distribution story that
  predates LLMs. Nothing in the aggregate data yet shows a break attributable to AI.

Outputs: `outputs/charts/07..12_*.png`, `outputs/phase2_wedge_decomposition.csv`,
`outputs/phase2_trendbreaks.csv`.

## Phase 3 — Sector panel and AI exposure

`src/phase3.py` and `notebooks/03_sector_panel.ipynb` move from the aggregate to a
sector cross-section. They take the **Felten–Raj–Seamans (2021) AI Industry
Exposure (AIIE)** scores — both overall and the LLM-specific *Language Modeling*
variant — map them onto the 10 BLS private supersectors, and test whether AI
exposure predicts the post-ChatGPT path of industry **employment** and PCE-deflated
**real wages**. Methods: a 2019→2024 cross-section, a two-way fixed-effects
difference-in-differences with continuous treatment (`Exposure × Post-2022`,
industry + year FE, SEs clustered by industry), and an event study to check
parallel pre-trends.

**Key findings:**

- The exposure ranking is face-valid: **Financial activities** and **Information**
  are most exposed; **Mining & logging** and **Construction** least.
- Cross-section: the exposure→employment slope is mildly **positive** and
  insignificant (p≈0.24) — exposed industries did *not* shed jobs. No apocalypse.
- DiD: **no** employment effect (β≈+0.03 log pts/SD, p≈0.5). The real-wage
  coefficient is positive and marginally significant (p=0.06 overall; p=0.02 for
  LLM exposure) — the *wrong sign* for the displacement thesis.
- Event study: pre-trends are **not parallel**. The positive wage result is a
  decade-long pre-2022 convergence that *flattens* at ChatGPT, not a break caused
  by it. The one "significant" result does not survive the parallel-trends test.
- **Verdict:** through 2025 the AI-displacement pattern is **not concentrated in
  AI-exposed industries** — consistent with Phases 1–2. Caveats: small panel (10
  sectors), coarse post-aggregation exposure, ~2.5-year window, and a large
  post-COVID confound. NAICS-4 outcomes (QCEW/BEA KLEMS) are the natural extension.

Outputs: `outputs/charts/13..16_*.png`, `outputs/phase3_exposure_by_industry.csv`,
`outputs/phase3_crosssection.csv`, `outputs/phase3_did_results.csv`,
`outputs/phase3_eventstudy.csv`.

## Phase 4 — Causal inference and attribution

`src/phase4.py` and `notebooks/04_causal.ipynb` ask whether any of the pattern can be
*attributed* to AI. Two tools: a **quarterly event study** around the ChatGPT shock
(2022Q4) — AI exposure × quarter interactions with industry and quarter fixed
effects, to test parallel pre-trends and look for post-shock divergence — and a
**Solow growth-accounting** decomposition that splits labour-productivity growth into
capital deepening and the **TFP (Solow) residual**, with **ICT/IP-capital** detail
(information-processing equipment, software, R&D).

**Key findings:**

- **Event study:** after 2022Q4, exposed-industry employment drifts to ≈ −0.01 log
  points/SD — *directionally* consistent with AI displacement, but every CI covers
  zero and pre-trends aren't clean. No wage effect. Not significant.
- **Growth accounting:** the TFP residual averages ~1.4 %/yr in 2020–2024 vs ~0.9 %
  in 2005–2019 — a modest pickup, but *within historical norms* (IT boom 1.9 %,
  golden age 1.8 %), arriving in 2020–2021 (pandemic), **not** after ChatGPT.
- **ICT/IP capital:** the one place the AI story is visible — real **software** and
  **R&D** investment inflect sharply upward around 2022. The *input* side of an AI
  build-out is real; the productivity/jobs payoff is not yet measurable.
- **Verdict — the productivity J-curve:** capital is being deployed; output and
  labour-market effects have not (yet) followed. Causal attribution to AI **cannot be
  sustained at conventional significance**. Combined with Phases 1–3, the project's
  answer to *"is an AI jobs apocalypse already visible in U.S. data?"* is **not yet —
  revisit in 2027.** Caveats: ~3-year window, pandemic confound, mismeasured capital,
  small panel, exposure ≠ adoption.

Outputs: `outputs/charts/17..20_*.png`, `outputs/phase4_eventstudy_quarterly.csv`,
`outputs/phase4_growth_accounting.csv`, `outputs/phase4_ict_investment.csv`.

## Overall verdict (Phases 1–4)

See [`outputs/SYNTHESIS.md`](outputs/SYNTHESIS.md) for the full write-up. In short: the
four headline facts are only partly visible once measurement is done carefully; the
gap is mostly deflators, benefits, and a labour-share decline that began ~2000; there
is no AI-exposure gradient across industries; and the strongest causal tools show no
attributable break. AI-relevant *investment* is rising, but the productivity and jobs
payoff has not arrived. **Pattern partially visible; not attributable to AI yet.**

## Data Sources

All data is sourced from [FRED (Federal Reserve Economic Data)](https://fred.stlouisfed.org/). Key series include:

| Series | Description |
|--------|-------------|
| `OPHNFB` | Nonfarm business labor productivity (output per hour) |
| `OPHMFG` | Manufacturing labor productivity |
| `GDPC1` | Real GDP |
| `A939RX0Q048SBEA` | Real GDP per capita |
| `COMPRNFB` | Real compensation per hour (nonfarm business) |
| `CPIAUCSL` | Consumer Price Index |
| `PCEPI` | PCE Price Index |

Raw CSVs are cached locally under `data/raw/` after the first fetch.

Phase 3 additionally uses the **AI Industry Exposure (AIIE)** scores from Felten,
Raj & Seamans (2021), *"Occupational, Industry, and Geographic Exposure to
Artificial Intelligence,"* Strategic Management Journal 42(12):2195–2217. The Excel
files (overall and Language-Modeling variants) are cached under
`data/raw/aioe/`. Phase 3 also requires the `linearmodels` package for
fixed-effects panel estimation (`pip install linearmodels`).

## Getting Started

### Prerequisites

- Python ≥ 3.12

### Setup

```bash
# Clone the repository
git clone <repo-url>
cd AI-Jobs-Apocalypse-Analysis

# Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -e .
```

### Running the Analysis

```bash
# Run the Phase 1 analysis script
python src/phase1.py

# Or explore interactively via the notebook
jupyter notebook notebooks/phase1_walkthrough.ipynb
```

## License

Released under the [MIT License](LICENSE). The analysis code and write-up are
provided for research and educational purposes.

Note on data: FRED series are public-domain and re-downloaded on first run (they
are not redistributed in this repo). The Felten–Raj–Seamans AIIE Excel files used
in Phase 3 are **not** included — download them from the original source and place
them in `data/raw/aioe/`.
