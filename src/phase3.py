"""
Phase 3 — Sector-level panel and AI exposure (research-plan.md §4).

Question: if the AI hypothesis is right, the productivity/pay/jobs pattern should
appear *earlier and more strongly in AI-exposed industries*. So we move from the
aggregate (Phases 1-2) to an industry panel and ask whether AI-exposure predicts
the post-ChatGPT change in employment and real wages.

Two data ingredients:

  1. AI EXPOSURE — Felten, Raj & Seamans (2021) "AI Industry Exposure" (AIIE),
     the published industry-level companion to their occupational AIOE measure.
     We use two flavours:
        - overall AIIE (NAICS-4, Data Appendix B), and
        - Language-Modeling AIIE (the LLM-specific domain, NAICS-6) — the right
          proxy for the *ChatGPT* shock specifically.
     Both are aggregated up to the 10 BLS/CES private supersectors, which is the
     grain at which we have clean, matched outcome series.

  2. OUTCOMES — a balanced industry x year panel from FRED/BLS-CES:
        - employment (all employees) — the "jobs apocalypse" outcome,
        - average hourly earnings, deflated by PCE — the "weak real wage" outcome.

Methods (research-plan §4.3):
  - Cross-section snapshot: change 2019->2024 vs exposure (scatter + OLS line).
  - Two-way fixed-effects DiD with *continuous* treatment:
        y_{j,t} = beta * (Exposure_j x 1[t >= 2023]) + alpha_j + lambda_t + e_{j,t}
    estimated with linearmodels.PanelOLS, SEs clustered by industry.
  - Event study: interact exposure with year dummies (base = 2022) to check
    parallel pre-trends and trace the post-ChatGPT divergence.

Outputs: outputs/charts/13..18_*.png,
         outputs/phase3_exposure_by_industry.csv,
         outputs/phase3_crosssection.csv,
         outputs/phase3_did_results.csv,
         outputs/phase3_eventstudy.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fetch import fetch_panel  # noqa: E402

CHARTS = ROOT / "outputs" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "outputs"
AIOE_DIR = ROOT / "data" / "raw" / "aioe"

CHATGPT_YEAR = 2022          # ChatGPT launched Nov 2022 -> 2023 is first full post year
TREAT_FROM = 2023            # treatment "on" from this year
PANEL_START = 2007           # CES all-employee AHE begins 2006 -> first full year 2007
PANEL_END = 2025             # last *complete* calendar year (drop partial current year)
CS_PRE, CS_POST = 2019, 2024 # cross-section window (plan §4.3.1)

plt.rcParams.update({
    "figure.figsize": (10, 5.5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})

# ---------------------------------------------------------------------------
# Industry definitions: the 10 private CES supersectors.
#   code -> (pretty name, AHE all-employee series, employment series, NAICS-2 set)
# AHE = CES<super>00000003 ; employment via FRED's human-readable supersector
# aliases. The NAICS-2 list is used to aggregate the FRS exposure scores up to
# each supersector.
# ---------------------------------------------------------------------------
SUPERSECTORS = {
    "10": ("Mining & logging",                 "CES1000000003", "USMINE", ["11", "21"]),
    "20": ("Construction",                     "CES2000000003", "USCONS", ["23"]),
    "30": ("Manufacturing",                    "CES3000000003", "MANEMP", ["31", "32", "33"]),
    "40": ("Trade, transport & utilities",     "CES4000000003", "USTPU",  ["22", "42", "44", "45", "48", "49"]),
    "50": ("Information",                       "CES5000000003", "USINFO", ["51"]),
    "55": ("Financial activities",             "CES5500000003", "USFIRE", ["52", "53"]),
    "60": ("Professional & business services", "CES6000000003", "USPBS",  ["54", "55", "56"]),
    "65": ("Education & health services",      "CES6500000003", "USEHS",  ["61", "62"]),
    "70": ("Leisure & hospitality",            "CES7000000003", "USLAH",  ["71", "72"]),
    "80": ("Other services",                   "CES8000000003", "USSERV", ["81"]),
}


# ---------------------------------------------------------------------------
# 1. AI exposure: load FRS AIIE and aggregate to supersector
# ---------------------------------------------------------------------------
def _naics2(x) -> str:
    """First two digits of a NAICS code given as int/float/str of any length."""
    s = str(x).split(".")[0]
    return s[:2]


def load_exposure() -> pd.DataFrame:
    """Return a supersector-indexed frame with overall AIIE and Language-Modeling
    AIIE, each aggregated (mean over constituent NAICS-2 sectors) and z-scored.
    """
    overall = pd.read_excel(AIOE_DIR / "AIOE_DataAppendix.xlsx", sheet_name="Appendix B")
    overall = overall.rename(columns={"AIIE": "aiie"})[["NAICS", "aiie"]]
    overall["n2"] = overall["NAICS"].map(_naics2)

    lm = pd.read_excel(AIOE_DIR / "LanguageModeling_AIOE_AIIE.xlsx", sheet_name="LM AIIE")
    lm = lm.rename(columns={"Language Modeling AIIE": "aiie_lm"})[["NAICS", "aiie_lm"]]
    lm["n2"] = lm["NAICS"].map(_naics2)

    rows = []
    for code, (name, _ahe, _emp, naics2) in SUPERSECTORS.items():
        a = overall.loc[overall["n2"].isin(naics2), "aiie"].mean()
        l = lm.loc[lm["n2"].isin(naics2), "aiie_lm"].mean()
        rows.append({"code": code, "industry": name, "aiie": a, "aiie_lm": l})
    exp = pd.DataFrame(rows).set_index("code")
    # z-score so DiD/event-study betas read as "per 1 SD of exposure"
    exp["aiie_z"] = (exp["aiie"] - exp["aiie"].mean()) / exp["aiie"].std(ddof=0)
    exp["aiie_lm_z"] = (exp["aiie_lm"] - exp["aiie_lm"].mean()) / exp["aiie_lm"].std(ddof=0)
    return exp


# ---------------------------------------------------------------------------
# 2. Outcomes: build the industry x year panel
# ---------------------------------------------------------------------------
def load_outcomes() -> pd.DataFrame:
    """Long panel (industry, year) with log employment and log real wage.

    Real wage = nominal all-employee AHE / PCE price index. Both AHE and
    employment are averaged to calendar years; PCE likewise.
    """
    ahe_ids = [v[1] for v in SUPERSECTORS.values()]
    emp_ids = [v[2] for v in SUPERSECTORS.values()]
    raw = fetch_panel(ahe_ids + emp_ids + ["PCEPI"])
    annual = raw.resample("YS").mean()
    annual.index = annual.index.year
    annual = annual[annual.index <= PANEL_END]   # drop partial current year

    recs = []
    for code, (name, ahe_id, emp_id, _n2) in SUPERSECTORS.items():
        for yr in annual.index:
            wage = annual.at[yr, ahe_id]
            emp = annual.at[yr, emp_id]
            pce = annual.at[yr, "PCEPI"]
            recs.append({"code": code, "industry": name, "year": int(yr),
                         "ahe_nom": wage, "employment": emp,
                         "real_wage": (wage / pce * 100) if pd.notna(wage) else np.nan})
    p = pd.DataFrame(recs)
    p["log_emp"] = np.log(p["employment"])
    p["log_rwage"] = np.log(p["real_wage"])
    return p


# ---------------------------------------------------------------------------
# 3. Cross-section: change 2019 -> 2024 vs exposure
# ---------------------------------------------------------------------------
def cross_section(panel: pd.DataFrame, exp: pd.DataFrame) -> pd.DataFrame:
    a = panel[panel["year"] == CS_PRE].set_index("code")
    b = panel[panel["year"] == CS_POST].set_index("code")
    out = pd.DataFrame(index=exp.index)
    out["industry"] = exp["industry"]
    out["aiie"] = exp["aiie"]
    out["aiie_lm"] = exp["aiie_lm"]
    out["d_emp_pct"] = 100 * (b["log_emp"] - a["log_emp"])       # % change in employment
    out["d_rwage_pct"] = 100 * (b["log_rwage"] - a["log_rwage"]) # % change in real wage
    return out.reset_index()


def _ols_line(x, y):
    """Return (slope, intercept, r2, p_slope) for y ~ x."""
    m = sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(x, float))).fit()
    return m.params[1], m.params[0], m.rsquared, m.pvalues[1]


# ---------------------------------------------------------------------------
# 4. Two-way fixed-effects DiD, continuous treatment
# ---------------------------------------------------------------------------
def did(panel: pd.DataFrame, exp: pd.DataFrame, outcome: str, exposure: str) -> dict:
    """y_{j,t} = beta*(exposure_z * 1[year>=TREAT_FROM]) + alpha_j + lambda_t.

    Returns the DiD coefficient, clustered SE, t and p. Estimated on PANEL_START+.
    """
    d = panel[panel["year"] >= PANEL_START].copy()
    d = d.merge(exp[[exposure]], left_on="code", right_index=True)
    d["post"] = (d["year"] >= TREAT_FROM).astype(float)
    d["treat"] = d[exposure] * d["post"]
    d = d.dropna(subset=[outcome, "treat"])
    d = d.set_index(["code", "year"])
    mod = PanelOLS.from_formula(
        f"{outcome} ~ 1 + treat + EntityEffects + TimeEffects", data=d
    ).fit(cov_type="clustered", cluster_entity=True)
    b = mod.params["treat"]
    se = mod.std_errors["treat"]
    return {"outcome": outcome, "exposure": exposure,
            "beta": round(float(b), 4), "se": round(float(se), 4),
            "t": round(float(b / se), 2), "p": round(float(mod.pvalues["treat"]), 4),
            "n_obs": int(mod.nobs)}


# ---------------------------------------------------------------------------
# 5. Event study: exposure x year dummies (base year = CHATGPT_YEAR)
# ---------------------------------------------------------------------------
def event_study(panel: pd.DataFrame, exp: pd.DataFrame, outcome: str,
                exposure: str, start=2012, base=CHATGPT_YEAR) -> pd.DataFrame:
    d = panel[panel["year"] >= start].copy()
    d = d.merge(exp[[exposure]], left_on="code", right_index=True)
    d = d.dropna(subset=[outcome])
    years = sorted(d["year"].unique())
    cols = []
    for y in years:
        if y == base:
            continue
        col = f"x_{y}"
        d[col] = d[exposure] * (d["year"] == y).astype(float)
        cols.append((y, col))
    dd = d.set_index(["code", "year"])
    formula = "{} ~ 1 + {} + EntityEffects + TimeEffects".format(
        outcome, " + ".join(c for _, c in cols))
    mod = PanelOLS.from_formula(formula, data=dd).fit(
        cov_type="clustered", cluster_entity=True)
    rows = [{"year": base, "coef": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}]
    for y, col in cols:
        b = mod.params[col]; se = mod.std_errors[col]
        rows.append({"year": y, "coef": float(b),
                     "ci_lo": float(b - 1.96 * se), "ci_hi": float(b + 1.96 * se)})
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def chart_exposure_ranking(exp: pd.DataFrame):
    e = exp.sort_values("aiie")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(e))
    ax.barh(y, e["aiie"], color="#4C78A8", label="Overall AIIE")
    ax.scatter(e["aiie_lm"], y, color="#E45756", zorder=3, s=36,
               label="Language-Modeling AIIE (LLM-specific)")
    ax.set_yticks(y); ax.set_yticklabels(e["industry"])
    ax.axvline(0, color="gray", lw=0.7)
    ax.set_xlabel("AI Industry Exposure (standardized index, FRS 2021)")
    ax.set_title("AI exposure by industry — sanity check\n(software/finance/professional high; mining/leisure low)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(CHARTS / "13_exposure_ranking.png", dpi=140)
    plt.close(fig)


def chart_scatter(cs: pd.DataFrame, ycol: str, ylab: str, fname: str, title: str):
    fig, ax = plt.subplots(figsize=(9.5, 6))
    x = cs["aiie"].values; y = cs[ycol].values
    ax.scatter(x, y, s=60, color="#4C78A8", zorder=3)
    slope, inter, r2, pval = _ols_line(x, y)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, inter + slope * xs, color="#E45756", lw=2,
            label=f"OLS slope={slope:.2f} (p={pval:.2f}, R²={r2:.2f})")
    for _, r in cs.iterrows():
        ax.annotate(r["industry"], (r["aiie"], r[ycol]), fontsize=7.5,
                    xytext=(4, 3), textcoords="offset points")
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_xlabel("Overall AI Industry Exposure (AIIE)")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout(); fig.savefig(CHARTS / fname, dpi=140)
    plt.close(fig)


def chart_event_study(es_emp: pd.DataFrame, es_wage: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for ax, es, title in [(axes[0], es_emp, "Employment"),
                          (axes[1], es_wage, "Real wage")]:
        ax.axhline(0, color="gray", lw=0.8)
        ax.axvline(CHATGPT_YEAR + 0.5, color="green", ls="--", lw=1.2,
                   label="ChatGPT (Nov 2022)")
        ax.errorbar(es["year"], es["coef"],
                    yerr=[es["coef"] - es["ci_lo"], es["ci_hi"] - es["coef"]],
                    fmt="o-", color="#4C78A8", ecolor="#9ecae1", capsize=3, lw=1.5)
        ax.set_title(f"Event study — {title}\n(exposure × year, base {CHATGPT_YEAR})")
        ax.set_xlabel("Year")
        ax.set_ylabel("Differential effect per 1 SD of AIIE (log points)")
        ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout(); fig.savefig(CHARTS / "16_event_study.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading AI exposure (FRS AIIE) ...")
    exp = load_exposure()
    exp_out = exp.reset_index()[["code", "industry", "aiie", "aiie_lm", "aiie_z", "aiie_lm_z"]]
    exp_out.to_csv(OUT / "phase3_exposure_by_industry.csv", index=False)
    print(exp_out.sort_values("aiie", ascending=False).to_string(index=False))

    print("\nLoading outcomes (CES employment + AHE, PCE-deflated) ...")
    panel = load_outcomes()

    print("Building exposure-ranking chart ...")
    chart_exposure_ranking(exp)

    print("\nCross-section %d -> %d ..." % (CS_PRE, CS_POST))
    cs = cross_section(panel, exp)
    cs.to_csv(OUT / "phase3_crosssection.csv", index=False)
    print(cs[["industry", "aiie", "d_emp_pct", "d_rwage_pct"]].to_string(index=False))
    chart_scatter(cs, "d_emp_pct", f"Employment change {CS_PRE}→{CS_POST} (%)",
                  "14_scatter_employment.png",
                  f"AI exposure vs employment growth, {CS_PRE}→{CS_POST}")
    chart_scatter(cs, "d_rwage_pct", f"Real-wage change {CS_PRE}→{CS_POST} (%)",
                  "15_scatter_wages.png",
                  f"AI exposure vs real-wage growth, {CS_PRE}→{CS_POST}")

    print("\nTwo-way FE DiD (continuous treatment, clustered by industry) ...")
    did_rows = []
    for outcome in ["log_emp", "log_rwage"]:
        for exposure in ["aiie_z", "aiie_lm_z"]:
            did_rows.append(did(panel, exp, outcome, exposure))
    did_tab = pd.DataFrame(did_rows)
    did_tab.to_csv(OUT / "phase3_did_results.csv", index=False)
    print(did_tab.to_string(index=False))

    print("\nEvent study (parallel-trends check) ...")
    es_emp = event_study(panel, exp, "log_emp", "aiie_z")
    es_wage = event_study(panel, exp, "log_rwage", "aiie_z")
    es_emp.assign(outcome="log_emp").to_csv(OUT / "phase3_eventstudy.csv", index=False)
    es_wage.assign(outcome="log_rwage").to_csv(
        OUT / "phase3_eventstudy.csv", mode="a", header=False, index=False)
    chart_event_study(es_emp, es_wage)

    print(f"\nCharts written to {CHARTS}")
    print("Tables: phase3_exposure_by_industry.csv, phase3_crosssection.csv,")
    print("        phase3_did_results.csv, phase3_eventstudy.csv")


if __name__ == "__main__":
    main()
