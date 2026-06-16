# Is an AI-driven jobs apocalypse already visible in U.S. data?

**Synthesis of Phases 1–4 · June 2026**

The article's premise rests on four headline facts and one causal claim: that U.S.
productivity is rising sharply, real wages are lagging, GDP per person is growing
fast, and profits are taking a bigger share — and that **AI** is driving it. We
tested each layer in turn, with consistent measurement and the strongest
purely-from-data tools available. The short answer: **the pattern is only partly
real once measured carefully, it is not concentrated where AI should bite, and none
of it can yet be attributed to AI.**

## What each phase found

**Phase 1 — Descriptive macro.** The four facts do not all show up cleanly. Output
per hour is *not* accelerating relative to its post-2005 trend; real GDP per capita
is not durably above 2.5%; the labour-share decline is real but old. The most
rhetorically powerful fact — the productivity–pay gap — survives, so we stress-tested
it next.

**Phase 2 — The productivity–pay gap, carefully.** The ~40 pp cumulative gap since
2000 decomposes into **deflators (~29%), labour-share decline (~40%), within-labour
inequality (~16%), benefits (~10%), and depreciation (~5%)** — an accounting identity
that reconciles to within ~1 pp. Statistically located trend breaks (Bai–Perron) sit
at **1997 and 2008, not 2022**. The gap is mostly a measurement-and-distribution
story that predates LLMs.

**Phase 3 — Sector panel and AI exposure.** Mapping the Felten–Raj–Seamans AI
Industry Exposure scores onto 10 supersectors, the AI-displacement pattern is **not
visible in the cross-section**: exposed industries did not lose jobs (the slope is
mildly *positive*), the DiD shows no employment effect, and the one marginally
significant result — a positive wage coefficient — turns out to be a decade-long
pre-2022 trend that *fails* the parallel-trends test.

**Phase 4 — Causal inference.** The quarterly event study around ChatGPT yields, at
most, a statistically **insignificant** post-shock employment softening in exposed
industries. The Solow TFP residual ticks up modestly in 2020–2024 (~1.4%/yr vs ~0.9%
in 2005–2019) but stays within historical norms and arrives in the pandemic years,
not after ChatGPT. The one clear AI signal is on the **input** side: real software
and R&D investment inflect upward around 2022.

## The unifying picture: a productivity J-curve, early and unproven

The evidence is internally consistent and points to the **Brynjolfsson productivity
J-curve**: firms are visibly deploying AI-adjacent capital, but the productivity and
labour-market payoff has not (yet) followed — and may not. That is the textbook
early-phase signature of a general-purpose technology. It is *also* exactly what a
hype cycle would look like at this stage. **Three years of post-ChatGPT data cannot
distinguish those two futures.**

## Verdict

On the research plan's three-way scale, the project lands at **outcome #2 tilting
#3**: the pattern is partially visible in aggregate and in AI *investment*, but it is
**not concentrated in AI-exposed industries** and **cannot be attributed to AI** at
conventional significance. The disciplined answer to the title question is:

> **Not yet. Revisit in 2027.**

## Caveats that bound every number above

A ~3-year post-ChatGPT window (wide standard errors); an enormous pandemic confound
on every 2019→2024 comparison; capital — the input where AI spending lives — is the
least well-measured; a small 10-sector panel; exposure measures *potential*, not
adoption; and the labour-share decline that anchors the whole narrative began ~2000,
so AI could at most *accelerate* an existing trend, which we do not observe.

## What would change the verdict

A clean post-2022 divergence in the quarterly event study that survives into
2026–2027; a TFP residual that keeps climbing after the pandemic noise clears; and
AI-capital deepening that finally shows up in measured output. None is present in
mid-2026 data.

---

*Reproducible analysis in `src/phase1.py`–`phase4.py` and `notebooks/`. All data from
FRED/BLS/BEA (public, no API key) and the Felten–Raj–Seamans AIIE release.*
