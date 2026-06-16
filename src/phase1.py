"""
Phase 1 — Descriptive macro pattern.

Builds the four headline-fact panels and a summary table:
  1. Productivity (output per hour, both nonfarm business and manufacturing)
  2. GDP per capita and its five-term decomposition
  3. Real wages vs. compensation with multiple deflators
  4. Labor share and corporate profit share

Outputs go to outputs/charts/ and outputs/summary_table.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fetch import fetch_panel  # noqa: E402

CHARTS = ROOT / "outputs" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "outputs"

plt.rcParams.update({
    "figure.figsize": (10, 5.5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def yoy(s: pd.Series) -> pd.Series:
    """Year-over-year percent change for a quarterly or monthly series."""
    freq = pd.infer_freq(s.dropna().index)
    periods = 4 if (freq and freq.startswith("Q")) else 12
    return 100 * (s / s.shift(periods) - 1)


def rebase(s: pd.Series, when: str) -> pd.Series:
    """Rebase a series to 100 at the given date (or the nearest available)."""
    when = pd.to_datetime(when)
    idx = s.dropna().index
    nearest = idx[idx.get_indexer([when], method="nearest")[0]]
    return s / s.loc[nearest] * 100


def zscore_latest(s: pd.Series, lookback_years: int = 20) -> float:
    """Z-score of the latest non-null observation against a 20y window of YoY changes."""
    g = yoy(s).dropna()
    if g.empty:
        return np.nan
    latest = g.iloc[-1]
    freq = pd.infer_freq(g.index)
    periods = 4 * lookback_years if (freq and freq.startswith("Q")) else 12 * lookback_years
    window = g.iloc[-periods:-1]
    if len(window) < 8:
        return np.nan
    return (latest - window.mean()) / window.std(ddof=1)


def summary_row(s: pd.Series, label: str) -> dict:
    """Build one row of the summary table."""
    g = yoy(s).dropna()
    if g.empty:
        return {"series": label, "latest": np.nan}
    latest_g = g.iloc[-1]
    avg_5y = g.iloc[-min(20, len(g)):].mean()  # 5y in quarters
    avg_20y = g.iloc[-min(80, len(g)):].mean()
    z = zscore_latest(s)
    last_ts = g.index[-1]
    is_q = bool(g.index.freqstr) and g.index.freqstr.startswith("Q")
    as_of = f"{last_ts.year}-Q{((last_ts.month - 1) // 3) + 1}" if is_q else last_ts.strftime("%Y-%m")
    return {
        "series": label,
        "as_of": as_of,
        "level": round(float(s.dropna().iloc[-1]), 2),
        "yoy_pct": round(float(latest_g), 2),
        "avg5y_pct": round(float(avg_5y), 2),
        "avg20y_pct": round(float(avg_20y), 2),
        "z_vs_20y": round(float(z), 2),
    }


# ----------------------------------------------------------------------------
# Section 2.1 — Productivity
# ----------------------------------------------------------------------------
def productivity_analysis(start="1990-01-01"):
    df = fetch_panel(["OPHNFB", "OPHMFG", "OUTNFB", "HOANBS"]).loc[start:]
    g = pd.DataFrame({col: yoy(df[col]) for col in df.columns})

    fig, ax = plt.subplots()
    ax.plot(g.index, g["OPHNFB"], lw=1.2, label="Nonfarm business: output/hour, YoY")
    ax.plot(g.index, g["OPHNFB"].rolling(20).mean(), lw=2, color="C3",
            label="5-year rolling mean")
    ax.plot(g.index, g["OPHNFB"].rolling(80).mean(), lw=2, color="k", alpha=0.6,
            label="20-year rolling mean")
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_title("U.S. Labor Productivity (Nonfarm Business), YoY %")
    ax.set_ylabel("Percent")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS / "01_productivity_yoy.png", dpi=140)
    plt.close(fig)

    # Manufacturing vs nonfarm productivity, levels rebased
    fig, ax = plt.subplots()
    rebased = pd.DataFrame({
        "Nonfarm business":  rebase(df["OPHNFB"], "2000-01-01"),
        "Manufacturing":     rebase(df["OPHMFG"], "2000-01-01"),
    })
    rebased.plot(ax=ax, lw=2)
    ax.set_title("Labor Productivity Levels, 2000 Q1 = 100")
    ax.set_ylabel("Index")
    fig.tight_layout()
    fig.savefig(CHARTS / "02_productivity_levels.png", dpi=140)
    plt.close(fig)

    return [
        summary_row(df["OPHNFB"], "Nonfarm business output per hour"),
        summary_row(df["OPHMFG"], "Manufacturing output per hour"),
    ]


# ----------------------------------------------------------------------------
# Section 2.2 — GDP per capita, with 5-term decomposition
# ----------------------------------------------------------------------------
def gdp_per_capita_analysis(start="1990-01-01"):
    sids = ["GDPC1", "A939RX0Q048SBEA", "CNP16OV", "PAYEMS", "CE16OV",
            "CIVPART", "AWHAETP"]
    df = fetch_panel(sids).loc[start:]
    # Resample monthly series to quarterly mean to align with GDPC1
    df_q = df.resample("QS").mean()

    # Five-term identity:
    #   Y/Pop = (Y/H) * (H/E) * (E/LF) * (LF/Pop16) * (Pop16/Pop)
    # We don't have separate Pop and Pop16+ — use Pop16+ as Pop proxy.
    Y = df_q["GDPC1"] * 1e9                          # $ (annualized)
    pop = df_q["CNP16OV"] * 1e3                      # persons
    emp = df_q["CE16OV"] * 1e3
    lf  = emp / (df_q["CIVPART"] / 100)              # labor force from CE16OV / LFPR
    hrs_per_emp_wk = df_q["AWHAETP"]                 # weekly
    H = hrs_per_emp_wk * emp * 52                    # annual hours

    decomp = pd.DataFrame({
        "Y_per_pop":       Y / pop,
        "Y_per_H":         Y / H,
        "H_per_emp":       H / emp,
        "emp_per_LF":      emp / lf,
        "LFPR":            lf / pop,
    })

    # Log differences (YoY) → additive decomposition
    ld = 100 * np.log(decomp).diff(4)
    # check identity: sum of components ≈ Y_per_pop
    ld["residual"] = ld["Y_per_pop"] - ld[["Y_per_H", "H_per_emp", "emp_per_LF", "LFPR"]].sum(axis=1)

    # Plot: GDP per capita growth and component contributions for the last 6y
    recent = ld.dropna().iloc[-24:]
    fig, ax = plt.subplots()
    components = ["Y_per_H", "H_per_emp", "emp_per_LF", "LFPR"]
    labels = ["Productivity (Y/H)", "Hours per worker", "Employment rate", "LFPR"]
    bottom_pos = np.zeros(len(recent))
    bottom_neg = np.zeros(len(recent))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for c, lab, col in zip(components, labels, colors):
        vals = recent[c].values
        # split positive and negative for clean stacking
        pos = np.where(vals >= 0, vals, 0)
        neg = np.where(vals < 0, vals, 0)
        ax.bar(recent.index, pos, width=70, bottom=bottom_pos, label=lab, color=col)
        ax.bar(recent.index, neg, width=70, bottom=bottom_neg, color=col)
        bottom_pos += pos
        bottom_neg += neg
    ax.plot(recent.index, recent["Y_per_pop"], "k-", lw=2, label="Real GDP per capita (YoY %)")
    ax.axhline(2.5, color="red", ls="--", lw=1, label="2.5% threshold")
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_title("Decomposition of Real GDP per Capita Growth (last 6 years)")
    ax.set_ylabel("YoY %, log-difference")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(CHARTS / "03_gdp_per_capita_decomp.png", dpi=140)
    plt.close(fig)

    return [
        summary_row(df_q["A939RX0Q048SBEA"], "Real GDP per capita"),
        summary_row(df_q["GDPC1"],           "Real GDP"),
        summary_row(df_q["CIVPART"],         "LFPR"),
    ]


# ----------------------------------------------------------------------------
# Section 2.3 — Real wages and compensation
# ----------------------------------------------------------------------------
def wages_analysis(start="1990-01-01"):
    sids = ["OPHNFB", "COMPRNFB", "CES0500000003", "LES1252881600Q",
            "CPIAUCSL", "PCEPI", "GDPDEF"]
    df = fetch_panel(sids).loc[start:]
    dfq = df.resample("QS").mean()

    # Productivity-pay chart with consistent (output) deflator: COMPRNFB is
    # already deflated by the nonfarm business output deflator, matching OPHNFB.
    base = "2000-01-01"
    fig, ax = plt.subplots()
    ax.plot(dfq.index, rebase(dfq["OPHNFB"], base), lw=2, label="Productivity (output/hr)")
    ax.plot(dfq.index, rebase(dfq["COMPRNFB"], base), lw=2,
            label="Real hourly compensation (output-deflated)")
    # CPI-deflated AHE for contrast
    ahe_cpi = (dfq["CES0500000003"] / dfq["CPIAUCSL"]) * 100
    ax.plot(dfq.index, rebase(ahe_cpi, base), lw=2, ls="--",
            label="AHE deflated by CPI-U (production-worker style)")
    # Median real weekly earnings
    ax.plot(dfq.index, rebase(dfq["LES1252881600Q"], base), lw=2, ls=":",
            label="Median real weekly earnings (CPI-deflated)")
    ax.set_title("Productivity vs. Real Pay, 2000 Q1 = 100")
    ax.set_ylabel("Index")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS / "04_productivity_pay_gap.png", dpi=140)
    plt.close(fig)

    # Three-deflator robustness panel for compensation growth
    nominal_comp = dfq["COMPRNFB"] * dfq["GDPDEF"] / 100  # back out a nominal
    fig, ax = plt.subplots()
    for defl, name in [("CPIAUCSL", "CPI-U"), ("PCEPI", "PCE"), ("GDPDEF", "GDP deflator")]:
        real = nominal_comp / dfq[defl] * 100
        ax.plot(real.index, rebase(real, base), lw=1.8, label=f"Real comp / {name}")
    ax.set_title("Compensation Deflator Sensitivity, 2000 Q1 = 100")
    ax.set_ylabel("Index")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS / "05_deflator_sensitivity.png", dpi=140)
    plt.close(fig)

    return [
        summary_row(dfq["COMPRNFB"],       "Real hourly compensation (output-defl.)"),
        summary_row(ahe_cpi,               "Real AHE (CPI-deflated)"),
        summary_row(dfq["LES1252881600Q"], "Median real weekly earnings"),
    ]


# ----------------------------------------------------------------------------
# Section 2.4 — Labor share and corporate profits
# ----------------------------------------------------------------------------
def factor_shares_analysis(start="1990-01-01"):
    sids = ["PRS85006173", "COE", "CP", "GDP",
            "A455RC1Q027SBEA", "W328RC1Q027SBEA"]
    df = fetch_panel(sids).loc[start:]
    dfq = df.resample("QS").mean()

    profit_share = 100 * dfq["CP"] / dfq["GDP"]
    nfc_profit_share = 100 * dfq["W328RC1Q027SBEA"] / dfq["A455RC1Q027SBEA"]

    fig, ax = plt.subplots()
    ax.plot(dfq.index, dfq["PRS85006173"], lw=2, color="C0",
            label="Labor share, nonfarm business (index, 2017=100)")
    ax2 = ax.twinx()
    ax2.plot(dfq.index, profit_share, lw=2, color="C3",
             label="Corporate profits / GDP (%)")
    ax2.plot(dfq.index, nfc_profit_share, lw=1.5, color="C3", ls="--", alpha=0.7,
             label="Nonfin. corp net operating surplus / GVA (%)")
    ax.set_ylabel("Labor share (index)", color="C0")
    ax2.set_ylabel("Profit share (%)", color="C3")
    ax.set_title("Labor Share vs. Profit Share")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS / "06_labor_vs_profit_share.png", dpi=140)
    plt.close(fig)

    return [
        summary_row(dfq["PRS85006173"], "Labor share (NFB, index)"),
        summary_row(profit_share,       "Corporate profits / GDP (%)"),
        summary_row(nfc_profit_share,   "NFC net op. surplus / GVA (%)"),
    ]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    rows = []
    print("Section 2.1: productivity …")
    rows += productivity_analysis()
    print("Section 2.2: GDP per capita …")
    rows += gdp_per_capita_analysis()
    print("Section 2.3: wages and compensation …")
    rows += wages_analysis()
    print("Section 2.4: factor shares and profits …")
    rows += factor_shares_analysis()

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary_table.csv", index=False)
    print("\nSummary table:")
    print(summary.to_string(index=False))
    print(f"\nCharts written to {CHARTS}")
    print(f"Summary table:    {OUT / 'summary_table.csv'}")


if __name__ == "__main__":
    main()
