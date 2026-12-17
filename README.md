# WTI realized variance forecasting

The baseline uses past WTI realized variance and OVX. The second specification adds two GDELT graph features. Both forecast mean daily realized variance over the next 1, 5, 10, 15 or 22 trading sessions.

## Reproduce from GDELT events

From the repository root, save the [GDELT DuckDB download](https://drive.google.com/file/d/1aHdinkBJgZTBLAobJ2Q_15RwJQyR1U8Z/view?usp=sharing) (1.60 GB) as `inputs/gdelt_daily_bilateral_by_eventcode_add.duckdb`. Use the [mappings](data/gdelt_mappings.pkl) and [market data](data/market.csv) in `data/`.

```sh
python -m pip install -e ".[training]"
wti-forecast --db inputs/gdelt_daily_bilateral_by_eventcode_add.duckdb --mapping data/gdelt_mappings.pkl --market data/market.csv --output outputs/retrained --reference reference/metrics.csv
```

The run writes graph vectors, daily forecasts and metrics to `outputs/retrained/`. The reference environment uses Python 3.9.13 and PyTorch 2.8.0+cpu.

### Reproduce forecasts from saved graph vectors

```sh
python -m pip install -e .
wti-forecast --reference reference/metrics.csv
```

This run uses the saved graph vectors and compares metrics with [the reference table](reference/metrics.csv). Outputs go to `outputs/`.

## Results

The table reports mean QLIKE across seeds 42 and 123 for 17,502 out-of-sample forecasts. Improvement is the percentage reduction in QLIKE.

| Horizon | Baseline | With graph features | Improvement |
| --- | ---: | ---: | ---: |
| 1 day | 0.134839 | 0.135435 | −0.44% |
| 1 week | 0.159511 | 0.153624 | 3.69% |
| 2 weeks | 0.194430 | 0.183976 | 5.38% |
| 3 weeks | 0.221938 | 0.204823 | 7.71% |
| 1 month | 0.269361 | 0.240642 | 10.66% |

The one-month one-sided HLN p-values are 0.1383 and 0.1793 for seeds 42 and 123.

## Method and inputs

- **Market data.** [market.csv](data/market.csv) joins CL_c1 realized variance and the OVX close by date from `rv_with_gpr.csv`. Five missing OVX values use the previous available close.
- **Graph inputs.** The GNN uses CAMEO root codes of at least 10. It runs five warmup passes from 2015-04-01 through 2017-12-31, then updates by snapshot. Each market session uses the latest graph snapshot available as of the preceding WTI session.
- **Forecasts.** The baseline uses log daily, weekly and monthly realized variance and log OVX. The two additional features are PC1 of the standardized mean node vectors and the Euclidean norm of the unscaled mean vector. Both regressions fit the log target with Ridge (`alpha=1`). The window starts on 2018-04-05 with 250 matured targets per horizon. Scaling and PC1 are refitted within each training window.

## Compare or modify

- Change feature extraction or Ridge in [model.py](src/wti_forecast/model.py), the GNN in [gnn.py](src/wti_forecast/gnn.py), or the expanding-window evaluation in [evaluation.py](src/wti_forecast/evaluation.py).
- Write modified runs to a separate directory with `--output outputs/my-run`. Omit `--reference` when changing the specification.
- Join daily forecast files on `Date`, `Seed` and `Horizon` to compare losses on the same observations. `metrics.csv` reports QLIKE and one-sided HLN by period, seed and horizon.

## Explore the input data

Run these examples from the repository root. The graph example uses the DuckDB download and mappings above. The market example uses the included `data/market.csv`.

```sh
python -m pip install -e ".[examples]"
python examples/plot_tkg.py --date 2020-01-08
python examples/plot_tkg.py --date 2022-02-24
python examples/summarize_market.py
```

- [plot_tkg.py](examples/plot_tkg.py) reads `training_ready_data` with the same CAMEO root-code filter as training. It writes a daily activity chart, a world map, a directed network and a source-to-target heatmap to `outputs/eda/tkg/`, together with the underlying CSV tables. The map shades countries by combined incoming and outgoing counts and connects the six mapped pairs with the largest combined counts. The network shows both directions of the six strongest pairs across all entities. Heatmap rows are sources and columns are targets. The world outlines come from [Natural Earth 1:110m](https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-0-countries/) v5.1.1. Specify `--db` to use a different DuckDB path or `--month YYYY-MM` for monthly figures.
- [summarize_market.py](examples/summarize_market.py) writes three figures and three CSV tables to `outputs/eda/finance/`. It plots WTI realized variance and OVX, summarizes the two event sessions against their prior 20-session medians, and compares how OVX and trailing 22-session RV correlate with same-session RV and future RV over 1, 5 or 22 sessions. Trailing RV includes the current session. The correlation table uses matched dates and reports the full sample, 2020 only and the sample excluding 2020. For the last two groups, the entire trailing and target window must fall within the relevant period. Repeat `--event YYYY-MM-DD` to compare other WTI sessions.

The two date examples cover [Iran's strikes on bases housing U.S. troops in Iraq](https://missilethreat.csis.org/when-iran-attacks/) and [Russia's full-scale invasion of Ukraine](https://www.un.org/sg/en/content/sg/statements/2022-02-24/statement-the-secretary-general-ukraine). Daily figures weight edges by GDELT event records recovered from the stored log weights. The pair CSV also reports the CAMEO 19 count and the pair's median daily event count over up to 20 preceding available snapshots, with absent pairs counted as zero. Monthly figures use relation-edge rows.
