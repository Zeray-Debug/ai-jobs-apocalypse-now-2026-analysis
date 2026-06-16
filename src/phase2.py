"""
Phase 2 — The productivity-pay gap, carefully.

Two jobs, per research-plan.md §3:

  1. Build the headline productivity-pay gap with consistent measurement, then
     DECOMPOSE it into five named wedges (Bivens-Mishel 2015 style):
        (a) deflator wedge      — consumer prices rose faster than output prices
        (b) benefits wedge      — total compensation grew faster than wages
        (c) inequality wedge    — the average pulled ahead of the median
        (d) depreciation wedge  — gross productivity overstates net productivity
        (e) labor-share wedge   — labor's slice of output shrank
     ...the residual is what's left and is the only part that could plausibly be
     a "new" (e.g. AI) phenomenon rather than a long-running measurement story.

  2. Trend-break tests on productivity and the labor share (research-plan §3.3):
        - Chow test at pre-specified dates (2020 Q1 COVID, 2022 Q4 ChatGPT)
        - Bai-Perron-style change points via `ruptures` (unknown dates)
        - Hamilton (2018) regression filter — trend vs. cycle

Outputs: outputs/charts/07..12_*.png, outputs/phase2_wedge_decomposition.csv,
         outputs/phase2_trendbreaks.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
import ruptures as rpt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fetch import fetch_panel  # noqa: E402

CHARTS = ROOT / "outputs" / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "outputs"

BASE = "2000-01-01"   # base quarter: before the candidate (AI) break, matches Phase 1
COVID = pd.Timestamp("2020-01-01")
CHATGPT = pd.Timestamp("2022-10-01")  # 2022 Q4

plt.rcParams.update({
    "figure.figsize": (10, 5.5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})

NBER = [("1990-07", "1991-03"), ("2001-03", "2001-11"),
        ("2007-12", "2009-06"), ("2020-02", "2020-04")]


def recession_shade(ax):
    for peak, trough in NBER:
        ax.axvspan(pd.to_datetime(peak), pd.to_datetime(trough),
                   color="gray", alpha=0.15, lw=0)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def to_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample any mix of monthly/quarterly series to quarter-start means."""
    return df.resample("QS").mean()


def nearest(s: pd.Series, when) -> pd.Timestamp:
    idx = s.dropna().index
    return idx[idx.get_indexer([pd.to_datetime(when)], method="nearest")[0]]


def cum_log(s: pd.Series, base=BASE) -> pd.Series:
    """Cumulative log growth (x100, i.e. ~percent) from the base quarter."""
    s = s.dropna()
    b = s.loc[nearest(s, base)]
    return 100 * (np.log(s) - np.log(b))


def rebase(s: pd.Series, base=BASE) -> pd.Series:
    """Index to 100 at base, preserving the original index (NaNs kept aligned)."""
    b = s.dropna().loc[nearest(s, base)]
    return s / b * 100


# ----------------------------------------------------------------------------
# Section 3.1 — load the building blocks and assemble the gap
# ----------------------------------------------------------------------------
def load_blocks(start="1979-01-01") -> pd.DataFrame:
    sids = [
        "OPHNFB",          # gross labor productivity, output-deflated (index)
        "COMPNFB",         # nominal hourly compensation, nonfarm business (index)
        "COMPRNFB",        # real hourly compensation, output-deflated (index)
        "AHETPI",          # nominal avg hourly earnings, production/nonsupervisory ($, since 1964)
        "LES1252881600Q",  # median real weekly earnings, CPI-deflated ($)
        "IPDNBS",          # nonfarm business output deflator (index)
        "CPIAUCSL",        # consumer deflator (index)
        "PCEPI",           # alt consumer deflator (index)
        "PRS85006173",     # labor share, nonfarm business (index)
        "A024RC1Q027SBEA", # consumption of fixed capital ($bn SAAR)
        "GDP",             # nominal GDP ($bn SAAR)
    ]
    df = to_quarterly(fetch_panel(sids).loc[start:])
    return df


def build_wedges(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cumulative-wedge time series, latest-snapshot decomposition table).

    The accounting chain walks from gross productivity down to the typical
    worker's real take-home pay; each step is one wedge. All terms are
    cumulative log growth (x100) from BASE, so they add up.
    """
    # Real series, consumer-deflated, for the headline two-line chart
    avg_wage_real = df["AHETPI"] / df["CPIAUCSL"]      # mean real hourly wage
    median_real = df["LES1252881600Q"]                       # already CPI-deflated (weekly)

    # Depreciation: net factor = 1 - CFC/GDP
    depr_share = df["A024RC1Q027SBEA"] / df["GDP"]
    net_factor = 1.0 - depr_share

    g_prod = cum_log(df["OPHNFB"])              # gross productivity, output-deflated
    g_typ = cum_log(median_real)               # typical worker real pay (median, consumer-defl)

    wedges = pd.DataFrame({
        # (a) consumer prices rose faster than output prices
        "deflator":   cum_log(df["CPIAUCSL"]) - cum_log(df["IPDNBS"]),
        # (b) total compensation grew faster than money wages (benefits)
        "benefits":   cum_log(df["COMPNFB"]) - cum_log(df["AHETPI"]),
        # (c) the mean real wage pulled ahead of the median (within-labor inequality)
        "inequality": cum_log(avg_wage_real) - cum_log(median_real),
        # (d) gross productivity overstates net (depreciation eats a bigger slice)
        "depreciation": -cum_log(net_factor),
        # (e) labor's share of output fell
        "labor_share": -cum_log(df["PRS85006173"]),
    })
    # The five wedges form the accounting chain from gross productivity down to
    # the typical worker's real wage, so BY CONSTRUCTION the gap = their sum.
    # We then validate that constructed pay line against the OBSERVED median.
    wedges["gap"] = wedges[["deflator", "benefits", "inequality",
                            "depreciation", "labor_share"]].sum(axis=1)
    wedges["constructed_typical"] = g_prod - wedges["gap"]  # implied typical real pay
    wedges["observed_median"] = g_typ
    # Validation residual: how far the observed median sits from the chain's
    # prediction (series/universe mismatch, median hours, full-time selection).
    wedges["validation_residual"] = wedges["observed_median"] - wedges["constructed_typical"]

    # Latest snapshot decomposition (drop quarters where any block is missing)
    full = wedges.dropna()
    last = full.iloc[-1]
    gap = last["gap"]
    rows = []
    for name, pretty in [("deflator", "Deflator (consumer vs output prices)"),
                         ("benefits", "Benefits (compensation vs wages)"),
                         ("inequality", "Within-labor inequality (mean vs median)"),
                         ("depreciation", "Depreciation (gross vs net productivity)"),
                         ("labor_share", "Labor-share decline")]:
        rows.append({
            "wedge": pretty,
            "cumulative_pp": round(float(last[name]), 1),
            "share_of_gap_pct": round(float(100 * last[name] / gap), 1),
        })
    table = pd.DataFrame(rows)
    table.loc[len(table)] = {"wedge": "TOTAL GAP (gross prod − constructed typical pay)",
                             "cumulative_pp": round(float(gap), 1),
                             "share_of_gap_pct": 100.0}
    # Separate validation line (not part of the 100% — an honesty check)
    table.loc[len(table)] = {
        "wedge": "Validation: observed median − constructed (memo, not in 100%)",
        "cumulative_pp": round(float(last["validation_residual"]), 1),
        "share_of_gap_pct": np.nan}
    return wedges, table


def plot_gap_and_wedges(df: pd.DataFrame, wedges: pd.DataFrame):
    # --- Chart 07: the two-line headline gap -------------------------------
    avg_wage_real = df["AHETPI"] / df["CPIAUCSL"]
    fig, ax = plt.subplots()
    recession_shade(ax)
    ax.plot(df.index, rebase(df["OPHNFB"]), lw=2.2, color="C0",
            label="Gross productivity (output/hr, output-deflated)")
    ax.plot(df.index, rebase(df["COMPRNFB"]), lw=1.6, color="C2",
            label="Avg real hourly compensation (output-deflated)")
    ax.plot(df.index, rebase(avg_wage_real), lw=1.6, ls="--", color="C1",
            label="Avg real hourly wage (CPI-deflated)")
    ax.plot(df.index, rebase(df["LES1252881600Q"]), lw=2.0, ls=":", color="C3",
            label="Median real weekly earnings, observed (CPI-deflated)")
    constructed = 100 * np.exp(wedges["constructed_typical"] / 100)
    ax.plot(constructed.index, constructed.values, lw=1.4, ls="-.", color="k",
            label="Typical pay implied by the five wedges")
    ax.set_xlim(pd.Timestamp(BASE), df.index.max())
    ax.set_title("Productivity vs. pay, measured four ways (2000 Q1 = 100)")
    ax.set_ylabel("Index")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS / "07_gap_two_line.png", dpi=140)
    plt.close(fig)

    # --- Chart 08: cumulative wedge contributions over time ----------------
    w = wedges.dropna()
    w = w.loc[pd.Timestamp(BASE):]
    fig, ax = plt.subplots()
    comps = ["deflator", "benefits", "inequality", "depreciation", "labor_share"]
    labels = ["Deflator", "Benefits", "Inequality (mean−median)",
              "Depreciation", "Labor-share decline"]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
    base_pos = np.zeros(len(w)); base_neg = np.zeros(len(w))
    for c, lab, col in zip(comps, labels, colors):
        v = w[c].values
        pos = np.where(v >= 0, v, 0.0); neg = np.where(v < 0, v, 0.0)
        ax.fill_between(w.index, base_pos, base_pos + pos, color=col, label=lab, alpha=0.9, lw=0)
        ax.fill_between(w.index, base_neg, base_neg + neg, color=col, alpha=0.9, lw=0)
        base_pos += pos; base_neg += neg
    ax.plot(w.index, w["gap"], color="k", lw=2.4, label="Total gap (= sum of wedges)")
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_title("Decomposing the productivity–pay gap into five wedges (cumulative since 2000)")
    ax.set_ylabel("Cumulative log growth, percentage points")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(CHARTS / "08_wedge_decomposition.png", dpi=140)
    plt.close(fig)

    # --- Chart 09: share-of-gap bar ----------------------------------------
    last = w.iloc[-1]
    comps2 = ["deflator", "benefits", "inequality", "depreciation", "labor_share"]
    vals = [100 * last[c] / last["gap"] for c in comps2]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    y = np.arange(len(comps2))
    bars = ax.barh(y, vals, color=colors)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(0, color="gray", lw=0.7)
    ax.set_xlabel("Share of the latest headline gap (%)")
    ax.set_title("What explains the productivity–pay gap? (% of total gap)")
    for b, val in zip(bars, vals):
        ax.text(val + (1 if val >= 0 else -1), b.get_y() + b.get_height() / 2,
                f"{val:.0f}%", va="center", ha="left" if val >= 0 else "right", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS / "09_wedge_shares_bar.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Section 3.3 — trend-break tests
# ----------------------------------------------------------------------------
def chow_test(y: pd.Series, break_date) -> dict:
    """Chow test for a structural break in a linear time-trend regression.

    Regresses y on a constant + linear time. Splits at break_date and compares
    pooled SSR to the sum of the two segment SSRs.
    """
    y = y.dropna()
    t = np.arange(len(y), dtype=float)
    X = sm.add_constant(t)
    bidx = y.index.get_indexer([pd.to_datetime(break_date)], method="nearest")[0]
    if bidx < 5 or bidx > len(y) - 5:
        return {"break": str(break_date), "F": np.nan, "p": np.nan}
    pooled = sm.OLS(y.values, X).fit()
    m1 = sm.OLS(y.values[:bidx], X[:bidx]).fit()
    m2 = sm.OLS(y.values[bidx:], X[bidx:]).fit()
    k = X.shape[1]
    n = len(y)
    ssr_p, ssr_1, ssr_2 = pooled.ssr, m1.ssr, m2.ssr
    F = ((ssr_p - (ssr_1 + ssr_2)) / k) / ((ssr_1 + ssr_2) / (n - 2 * k))
    p = stats.f.sf(F, k, n - 2 * k)
    # slopes on annualized basis: y is log*1? we pass log-levels → slope per quarter
    return {"break": pd.to_datetime(break_date).strftime("%Y-Q%q") if False
            else str(pd.to_datetime(break_date).date()),
            "F": round(float(F), 2), "p": round(float(p), 4),
            "pre_slope_ann": round(float(m1.params[1] * 4), 3),
            "post_slope_ann": round(float(m2.params[1] * 4), 3)}


def bai_perron(y: pd.Series, n_bkps=2) -> list:
    """Unknown-date change points on the level via ruptures (Dynp + l2)."""
    y = y.dropna()
    algo = rpt.Dynp(model="l2", min_size=8).fit(y.values)
    bkps = algo.predict(n_bkps=n_bkps)  # includes the endpoint
    dates = [y.index[b - 1] for b in bkps[:-1]]
    return [d.strftime("%Y-Q%q") if False else str(d.date()) for d in dates]


def hamilton_filter(y: pd.Series, h=8, p=4):
    """Hamilton (2018) regression filter. Returns (trend, cycle).

    Regress y_t on a constant and y_{t-h}, ..., y_{t-h-p+1}; fitted = trend,
    residual = cycle. h=8 quarters (2y), p=4 lags as in Hamilton's default.
    """
    y = y.dropna()
    cols = {f"lag{h+i}": y.shift(h + i) for i in range(p)}
    X = pd.DataFrame(cols)
    data = pd.concat([y.rename("y"), X], axis=1).dropna()
    Xm = sm.add_constant(data.drop(columns="y"))
    res = sm.OLS(data["y"], Xm).fit()
    trend = res.fittedvalues
    cycle = data["y"] - trend
    return trend, cycle


def trendbreak_analysis(df: pd.DataFrame) -> pd.DataFrame:
    log_prod = np.log(df["OPHNFB"]).dropna()
    labor_share = df["PRS85006173"].dropna()        # index level, for chart 11
    log_lshare = np.log(labor_share)                # log, for slope tests in %/yr terms

    rows = []
    for name, series in [("log productivity", log_prod),
                         ("log labor share", log_lshare)]:
        for bd in [COVID, CHATGPT]:
            r = chow_test(series, bd)
            rows.append({"series": name, "method": f"Chow @ {r['break']}",
                         "detail": f"F={r['F']}, p={r['p']}",
                         "pre_slope_ann": r.get("pre_slope_ann"),
                         "post_slope_ann": r.get("post_slope_ann")})
        bp = bai_perron(series, n_bkps=2)
        rows.append({"series": name, "method": "Bai-Perron (2 breaks, ruptures)",
                     "detail": "; ".join(bp), "pre_slope_ann": None,
                     "post_slope_ann": None})
    tb = pd.DataFrame(rows)

    # --- Chart 10: productivity with Bai-Perron segments -------------------
    bkps_prod = bai_perron(log_prod, n_bkps=2)
    fig, ax = plt.subplots()
    recession_shade(ax)
    ax.plot(log_prod.index, log_prod.values, color="C0", lw=1.6, label="log productivity")
    seg_dates = [log_prod.index.min()] + [pd.to_datetime(d) for d in bkps_prod] + [log_prod.index.max()]
    for a, b in zip(seg_dates[:-1], seg_dates[1:]):
        seg = log_prod.loc[a:b]
        if len(seg) < 3:
            continue
        tt = np.arange(len(seg))
        coef = np.polyfit(tt, seg.values, 1)
        ax.plot(seg.index, np.polyval(coef, tt), color="C3", lw=2.4)
        ax.text(seg.index[len(seg)//2], np.polyval(coef, len(seg)//2),
                f"{coef[0]*4*100:.1f}%/yr", color="C3", fontsize=8.5,
                ha="center", va="bottom")
    for d in bkps_prod:
        ax.axvline(pd.to_datetime(d), color="k", ls=":", lw=1)
    ax.axvline(CHATGPT, color="green", ls="--", lw=1, label="ChatGPT (2022 Q4)")
    ax.set_title("Productivity trend breaks (Bai-Perron segments, slopes annualized)")
    ax.set_ylabel("log index")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS / "10_trendbreak_productivity.png", dpi=140)
    plt.close(fig)

    # --- Chart 11: labor share with break points ---------------------------
    bkps_ls = bai_perron(labor_share, n_bkps=2)
    fig, ax = plt.subplots()
    recession_shade(ax)
    ax.plot(labor_share.index, labor_share.values, color="C0", lw=1.8,
            label="Labor share (NFB, 2017=100)")
    for d in bkps_ls:
        ax.axvline(pd.to_datetime(d), color="k", ls=":", lw=1.2)
        ax.text(pd.to_datetime(d), labor_share.max(), f" {d}", rotation=90,
                va="top", ha="left", fontsize=8)
    ax.axvline(CHATGPT, color="green", ls="--", lw=1, label="ChatGPT (2022 Q4)")
    ax.set_title("Labor-share break points (Bai-Perron)")
    ax.set_ylabel("Index")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS / "11_trendbreak_laborshare.png", dpi=140)
    plt.close(fig)

    # --- Chart 12: Hamilton filter on productivity -------------------------
    trend, cycle = hamilton_filter(log_prod)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    recession_shade(a1)
    a1.plot(log_prod.index, log_prod.values, color="C0", lw=1.4, label="log productivity")
    a1.plot(trend.index, trend.values, color="C3", lw=2, label="Hamilton trend")
    a1.set_title("Hamilton (2018) regression filter — productivity")
    a1.legend(loc="upper left", fontsize=9); a1.set_ylabel("log index")
    recession_shade(a2)
    a2.fill_between(cycle.index, 0, cycle.values * 100, color="C2", alpha=0.5)
    a2.axhline(0, color="gray", lw=0.7)
    a2.axvline(CHATGPT, color="green", ls="--", lw=1)
    a2.set_title("Cyclical component (deviation from trend, %)")
    a2.set_ylabel("Percent")
    fig.tight_layout()
    fig.savefig(CHARTS / "12_hamilton_filter.png", dpi=140)
    plt.close(fig)

    return tb


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    print("Loading building blocks ...")
    df = load_blocks()
    print("Building five-wedge decomposition ...")
    wedges, table = build_wedges(df)
    plot_gap_and_wedges(df, wedges)
    table.to_csv(OUT / "phase2_wedge_decomposition.csv", index=False)
    print("\nWedge decomposition (latest):")
    print(table.to_string(index=False))

    print("\nRunning trend-break tests ...")
    tb = trendbreak_analysis(df)
    tb.to_csv(OUT / "phase2_trendbreaks.csv", index=False)
    print("\nTrend-break results:")
    print(tb.to_string(index=False))

    print(f"\nCharts written to {CHARTS}")
    print(f"Tables:  {OUT / 'phase2_wedge_decomposition.csv'}")
    print(f"         {OUT / 'phase2_trendbreaks.csv'}")


if __name__ == "__main__":
    main()
