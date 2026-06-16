"""
Phase 4 — Causal inference and attribution (research-plan.md §5).

The descriptive pattern is in (Phases 1-2) and the sector cross-section showed no
AI-exposure gradient (Phase 3). Phase 4 asks the hardest question honestly: can any
of this be *attributed* to AI? Two tools, matching the plan:

  A. EVENT STUDY around the ChatGPT shock (§5.2), now at QUARTERLY frequency so the
     ~3-year post window has enough periods to see a break. We interact industry AI
     exposure with quarter dummies (base 2022Q3, the last full pre-ChatGPT quarter)
     in a two-way fixed-effects model and look for: flat pre-trends, then divergence.

  B. GROWTH ACCOUNTING / Solow decomposition (§5.3). Split labour-productivity
     growth into a capital-deepening term and the TFP (Solow) residual:
        dln(Y/H) = (1 - s_L) * dln(K/H) + dln A
     and ask whether dln A — "technology, organisation, anything not measured K/L",
     i.e. where real AI gains would surface — ACCELERATES after 2020/2022. We add
     ICT- and IP-capital detail (information-processing equipment, software, R&D)
     because AI-relevant capital is that sub-aggregate.

Honest-limits section is written up in the notebook (§5.5).

Outputs: outputs/charts/17..20_*.png,
         outputs/phase4_eventstudy_quarterly.csv,
         outputs/phase4_growth_accounting.csv,
         outputs/phase4_ict_investment.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fetch import fetch_panel          # noqa: E402
from src import phase3 as P3               # reuse exposure + supersector defs  # noqa: E402

CHARTS = ROOT / "outputs" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "outputs"

CHATGPT_Q = pd.Period("2022Q3", "Q")   # base quarter (last full pre-ChatGPT quarter)
TREAT_Q = pd.Period("2022Q4", "Q")     # ChatGPT launched Nov 2022
ES_START = pd.Period("2018Q1", "Q")
ES_END = pd.Period("2025Q4", "Q")

# NFB labor share LEVEL anchor: the PRS85006173 index is 2017=100; the actual
# nonfarm-business labor share in 2017 was ~0.59. We scale the index to that level.
LS_2017_LEVEL = 0.59

plt.rcParams.update({
    "figure.figsize": (10, 5.5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})


# ===========================================================================
# A. Quarterly event study around ChatGPT
# ===========================================================================
def build_quarterly_panel() -> pd.DataFrame:
    """Industry x quarter panel: log employment and log real wage (AHE / PCE)."""
    ahe_ids = [v[1] for v in P3.SUPERSECTORS.values()]
    emp_ids = [v[2] for v in P3.SUPERSECTORS.values()]
    raw = fetch_panel(ahe_ids + emp_ids + ["PCEPI"])
    q = raw.resample("QS").mean()
    q.index = pd.PeriodIndex(q.index, freq="Q")

    recs = []
    for code, (name, ahe_id, emp_id, _n2) in P3.SUPERSECTORS.items():
        for per in q.index:
            wage, emp, pce = q.at[per, ahe_id], q.at[per, emp_id], q.at[per, "PCEPI"]
            recs.append({"code": code, "industry": name, "quarter": per,
                         "log_emp": np.log(emp) if pd.notna(emp) else np.nan,
                         "log_rwage": np.log(wage / pce * 100) if pd.notna(wage) else np.nan})
    return pd.DataFrame(recs)


def event_study_q(panel: pd.DataFrame, exp: pd.DataFrame, outcome: str,
                  exposure="aiie_z", base=CHATGPT_Q) -> pd.DataFrame:
    d = panel[(panel["quarter"] >= ES_START) & (panel["quarter"] <= ES_END)].copy()
    d = d.merge(exp[[exposure]], left_on="code", right_index=True).dropna(subset=[outcome])
    quarters = sorted(d["quarter"].unique())
    cols = []
    for qp in quarters:
        if qp == base:
            continue
        col = f"x_{qp}"
        d[col] = d[exposure] * (d["quarter"] == qp).astype(float)
        cols.append((qp, col))
    d["qtime"] = d["quarter"].apply(lambda p: p.to_timestamp())
    dd = d.set_index(["code", "qtime"])
    formula = "{} ~ 1 + {} + EntityEffects + TimeEffects".format(
        outcome, " + ".join(c for _, c in cols))
    mod = PanelOLS.from_formula(formula, data=dd).fit(
        cov_type="clustered", cluster_entity=True)
    rows = [{"quarter": str(base), "coef": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}]
    for qp, col in cols:
        b, se = mod.params[col], mod.std_errors[col]
        rows.append({"quarter": str(qp), "coef": float(b),
                     "ci_lo": float(b - 1.96 * se), "ci_hi": float(b + 1.96 * se)})
    out = pd.DataFrame(rows)
    out["t"] = out["quarter"].map(lambda s: pd.Period(s, "Q"))
    return out.sort_values("t").reset_index(drop=True)


def chart_event_study_q(es_emp, es_wage):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharex=True)
    xt = [pd.Period(s, "Q") for s in es_emp["quarter"]]
    xn = [p.ordinal for p in xt]
    treat_x = TREAT_Q.ordinal - 0.5
    for ax, es, title in [(axes[0], es_emp, "Employment"),
                          (axes[1], es_wage, "Real wage")]:
        ax.axhline(0, color="gray", lw=0.8)
        ax.axvline(treat_x, color="green", ls="--", lw=1.2, label="ChatGPT (2022Q4)")
        ax.errorbar(xn, es["coef"],
                    yerr=[es["coef"] - es["ci_lo"], es["ci_hi"] - es["coef"]],
                    fmt="o-", color="#4C78A8", ecolor="#9ecae1", capsize=2.5, lw=1.3, ms=4)
        tick = [p.ordinal for p in xt if p.quarter == 1]
        ax.set_xticks(tick)
        ax.set_xticklabels([str(p.year) for p in xt if p.quarter == 1])
        ax.set_title(f"Quarterly event study — {title}\n(exposure × quarter, base 2022Q3)")
        ax.set_xlabel("Quarter")
        ax.set_ylabel("Differential effect per 1 SD of AIIE (log points)")
        ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout(); fig.savefig(CHARTS / "17_event_study_quarterly.png", dpi=140)
    plt.close(fig)


# ===========================================================================
# B. Solow growth accounting
# ===========================================================================
def growth_accounting() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (annual frame with TFP residual, era-summary table).

    Labour-productivity form:  dln(Y/H) = capshare * dln(K/H) + dln A
    Real capital = current-cost net stock of private nonresidential fixed assets
    deflated by the GDP deflator (capital is the least well-measured input — noted).
    """
    df = fetch_panel(["OUTNFB", "HOANBS", "OPHNFB", "PRS85006173",
                      "K1NTOTL1ES000", "GDPDEF"])
    a = df.resample("YS").mean()
    a.index = a.index.year
    a = a.dropna(subset=["OUTNFB", "HOANBS", "K1NTOTL1ES000", "GDPDEF"])

    s_L = LS_2017_LEVEL * a["PRS85006173"] / 100.0     # time-varying labour share
    capshare = 1.0 - s_L
    realK = a["K1NTOTL1ES000"] / a["GDPDEF"] * 100.0   # real capital stock (index)
    lp = a["OUTNFB"] / a["HOANBS"]                      # labour productivity = Y/H
    koh = realK / a["HOANBS"]                           # capital per hour

    g = pd.DataFrame(index=a.index)
    g["dln_lp"] = np.log(lp).diff() * 100              # labour-productivity growth, %
    g["dln_koh"] = np.log(koh).diff() * 100
    g["capshare"] = capshare
    g["capital_deepening"] = capshare * g["dln_koh"]   # contribution of K/H
    g["tfp"] = g["dln_lp"] - g["capital_deepening"]    # Solow residual, %
    g = g.dropna()

    eras = [("1948-1973 (golden age)", 1948, 1973),
            ("1974-1994 (slowdown)", 1974, 1994),
            ("1995-2004 (IT boom)", 1995, 2004),
            ("2005-2019 (great stagnation)", 2005, 2019),
            ("2020-2024 (pandemic + early AI)", 2020, 2024)]
    rows = []
    for name, lo, hi in eras:
        seg = g.loc[lo:hi]
        rows.append({"era": name,
                     "labor_prod_growth": round(seg["dln_lp"].mean(), 2),
                     "capital_deepening": round(seg["capital_deepening"].mean(), 2),
                     "tfp_residual": round(seg["tfp"].mean(), 2),
                     "avg_capital_share": round(seg["capshare"].mean(), 3)})
    return g, pd.DataFrame(rows)


def chart_tfp(g: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(g.index, g["tfp"], color="#54A24B", alpha=0.55, label="TFP residual (annual, %)")
    ma = g["tfp"].rolling(5, center=True).mean()
    ax.plot(ma.index, ma.values, color="#E45756", lw=2.4, label="5-year moving average")
    ax.axhline(0, color="gray", lw=0.7)
    ax.axvline(2022, color="green", ls="--", lw=1.2, label="ChatGPT (2022Q4)")
    ax.axvline(2020, color="gray", ls=":", lw=1.0, label="COVID (2020)")
    ax.set_title("Solow TFP residual, nonfarm business — does it accelerate post-2022?")
    ax.set_ylabel("Annual growth, %")
    ax.set_xlim(g.index.min() - 1, g.index.max() + 1)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(CHARTS / "18_tfp_residual.png", dpi=140)
    plt.close(fig)


def chart_growth_eras(tab: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    y = np.arange(len(tab))
    ax.barh(y, tab["capital_deepening"], color="#4C78A8", label="Capital deepening")
    ax.barh(y, tab["tfp_residual"], left=tab["capital_deepening"],
            color="#54A24B", label="TFP residual")
    ax.scatter(tab["labor_prod_growth"], y, color="k", zorder=4, s=40,
               label="Labour-productivity growth (total)")
    ax.set_yticks(y); ax.set_yticklabels(tab["era"])
    ax.invert_yaxis(); ax.axvline(0, color="gray", lw=0.7)
    ax.set_xlabel("Average annual growth, % (contributions sum to total)")
    ax.set_title("Growth accounting by era: capital deepening vs TFP")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(CHARTS / "19_growth_accounting_eras.png", dpi=140)
    plt.close(fig)


# ===========================================================================
# C. ICT / IP capital deepening detail
# ===========================================================================
def ict_investment() -> pd.DataFrame:
    """Real investment in AI-relevant capital vs total nonresidential investment."""
    ids = {"info_proc_equip_sw": "Y033RX1Q020SBEA",   # info-processing equip & software
           "ip_products": "Y001RX1Q020SBEA",          # IP products (software+R&D+originals)
           "software": "C307RX1Q020SBEA",             # software sub-component
           "rd": "B935RX1Q020SBEA",                   # R&D (IP products component)
           "nonres_total": "PNFIC1"}                  # total real private nonres investment
    df = fetch_panel(list(ids.values()))
    a = df.resample("YS").mean(); a.index = a.index.year
    a = a.rename(columns={v: k for k, v in ids.items()}).dropna()
    a = a[a.index <= 2025]            # drop partial current year
    a["ict_ip"] = a["info_proc_equip_sw"] + a["rd"]   # AI-relevant capital (approx; chain caveat)
    a["ict_ip_share"] = 100 * a["ict_ip"] / a["nonres_total"]
    return a


def chart_ict(a: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3))
    base = 2015
    for col, lab, col_c in [("info_proc_equip_sw", "Info-processing equip & software", "#4C78A8"),
                            ("software", "Software", "#F58518"),
                            ("rd", "R&D", "#54A24B"),
                            ("nonres_total", "All nonres investment", "#999999")]:
        idx = a[col] / a.loc[base, col] * 100
        ax1.plot(idx.index, idx.values, lw=2 if col != "nonres_total" else 1.6,
                 ls="-" if col != "nonres_total" else "--", color=col_c, label=lab)
    ax1.axvline(2022, color="green", ls="--", lw=1.2)
    ax1.set_title(f"Real AI-relevant investment ({base}=100)")
    ax1.set_ylabel("Index"); ax1.legend(loc="upper left", fontsize=8.5)
    ax1.set_xlim(2007, a.index.max())

    ax2.plot(a.index, a["ict_ip_share"], color="#B279A2", lw=2.4)
    ax2.axvline(2022, color="green", ls="--", lw=1.2, label="ChatGPT (2022Q4)")
    ax2.set_title("AI-relevant capital (ICT equip + software + R&D)\nas % of nonresidential investment")
    ax2.set_ylabel("Percent"); ax2.set_xlim(2007, a.index.max())
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(CHARTS / "20_ict_investment.png", dpi=140)
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================
def main():
    print("A. Quarterly event study around ChatGPT ...")
    exp = P3.load_exposure()
    qpanel = build_quarterly_panel()
    es_emp = event_study_q(qpanel, exp, "log_emp")
    es_wage = event_study_q(qpanel, exp, "log_rwage")
    chart_event_study_q(es_emp, es_wage)
    es_emp.assign(outcome="log_emp").drop(columns="t").to_csv(
        OUT / "phase4_eventstudy_quarterly.csv", index=False)
    es_wage.assign(outcome="log_rwage").drop(columns="t").to_csv(
        OUT / "phase4_eventstudy_quarterly.csv", mode="a", header=False, index=False)
    # quick read: average post-treatment coefficient
    for nm, es in [("employment", es_emp), ("real wage", es_wage)]:
        post = es[es["t"] >= TREAT_Q]["coef"].mean()
        pre = es[es["t"] < CHATGPT_Q]["coef"]
        print(f"  {nm:11}: mean post-ChatGPT coef={post:+.4f}; "
              f"pre-trend spans {pre.min():+.3f}..{pre.max():+.3f}")

    print("\nB. Solow growth accounting ...")
    g, era_tab = growth_accounting()
    chart_tfp(g); chart_growth_eras(era_tab)
    era_tab.to_csv(OUT / "phase4_growth_accounting.csv", index=False)
    print(era_tab.to_string(index=False))

    print("\nC. ICT / IP capital deepening ...")
    a = ict_investment()
    chart_ict(a)
    a.reset_index().rename(columns={"index": "year"}).to_csv(
        OUT / "phase4_ict_investment.csv", index=False)
    print(a[["info_proc_equip_sw", "software", "rd", "ict_ip_share"]].loc[2019:].round(1).to_string())

    print(f"\nCharts written to {CHARTS}")
    print("Tables: phase4_eventstudy_quarterly.csv, phase4_growth_accounting.csv,")
    print("        phase4_ict_investment.csv")


if __name__ == "__main__":
    main()
