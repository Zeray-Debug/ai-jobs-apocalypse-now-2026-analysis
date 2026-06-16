# AGENTS.md

Empirical macro study asking: *is an AI-driven "jobs apocalypse" already visible in U.S. data?* The honest answer the code defends is **"pattern partially visible; not attributable to AI yet."** Don't write code that overstates the AI signal — the project's whole value is careful measurement.

## Architecture & data flow

Four sequential **phases**, each a standalone script in `src/` plus a companion notebook in `notebooks/`. Phases build on each other conceptually (aggregate → gap decomposition → sector panel → causal) but run independently:

- `src/fetch.py` — the one shared dependency. Pulls FRED series via the public `fredgraph.csv` endpoint (**no API key**), caches to `data/raw/{series_id}.csv`. Reruns are offline/fast. The `SERIES` dict is the authoritative catalog of every series ID + human description.
- `src/phase1.py` → `phase4.py` — each reads via `fetch_panel(...)`, computes, writes PNGs to `outputs/charts/NN_*.png` (numbered 01–20, sequential across phases) and CSV tables to `outputs/`.
- `notebooks/` — narrative walkthroughs that mirror the scripts; `src/` scripts are the source of truth for logic.
- `research-plan.md` is the spec: each phase's docstring cites its section (`research-plan.md §3`, `§4.3.1`). **Read the relevant § before changing analysis logic** — methods (Bivens-Mishel five-wedge, Bai-Perron, two-way FE DiD, Solow residual) are deliberate.

Phase 3 also loads Felten-Raj-Seamans AI exposure from Excel files in `data/raw/aioe/` (not FRED). Phase 4 imports phase 3 (`from src import phase3 as P3`) to reuse `SUPERSECTORS` and `load_exposure`.

## Conventions (follow these exactly)

- **Path anchoring:** every script does `ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))` then `from src.fetch import fetch_panel  # noqa: E402`. Keep this pattern in new scripts.
- **Shared matplotlib rcParams block** is copy-pasted at the top of each phase (top/right spines off, grid alpha 0.3). Preserve it for visual consistency.
- Charts: `fig.savefig(CHARTS / "NN_name.png", dpi=140)` then `plt.close(fig)`. Continue the global 01–20 numbering.
- **Measurement discipline is the point** (see `research-plan.md §6 checklist`): deflate productivity and pay with the *same* index, use compensation not wages, hourly not per-worker, base year *before* a candidate break. `phase1.py` already uses `COMPRNFB` (output-deflated) to match `OPHNFB`.
- Key dated constants are module-level: `CHATGPT = 2022Q4`, `COVID = 2020Q1`, `BASE = "2000-01-01"`. Reuse them; don't hardcode dates inline.
- Panel models use `linearmodels.PanelOLS.from_formula("y ~ 1 + treat + EntityEffects + TimeEffects", ...)` with `cov_type="clustered", cluster_entity=True` — **SEs are always clustered by industry**.
- Each script has a `main()` that prints progress (`print("Section 2.1: ...")`) and is guarded by `if __name__ == "__main__"`.

## Workflows

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -e .
# pyproject declares NO deps; you must also install the runtime stack:
pip install pandas numpy matplotlib statsmodels scipy linearmodels openpyxl ruptures requests

python src\phase1.py   # writes outputs/charts/*.png + outputs/summary_table.csv
python src\fetch.py     # smoke test: prints tail of a 3-series panel
```

Run a phase to validate changes — there is **no test suite**. Inspect the regenerated CSVs/PNGs in `outputs/`. `pyproject.toml` deps list is empty (known gap); the imports above are what scripts actually require. Python ≥ 3.12.

## Gotchas

- New FRED series must be added to `fetch.py`'s `SERIES` dict with a description before use.
- Phase 3/4 need the `data/raw/aioe/*.xlsx` files (FRS exposure) — not auto-downloaded; reads them with `openpyxl`.
- The 10 `SUPERSECTORS` dict in `phase3.py` maps CES supersector → (name, AHE series, employment series, NAICS-2 list); it's the join key for the whole sector panel.

