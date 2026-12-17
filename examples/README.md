# Data exploration examples

Run the examples from the repository root after installing the example dependencies.

```sh
python -m pip install -e ".[examples]"
```

## Financial data

[summarize_market.py](summarize_market.py) reads the included [market.csv](../data/market.csv). Its columns are `date`, daily WTI realized variance (`rv`), and the OVX close (`ovx`).

```sh
python examples/summarize_market.py
```

| Output in `outputs/eda/finance/` | What it shows |
| --- | --- |
| `market_history.png`, `annual_market_summary.csv` | Daily RV, its trailing 22-session mean, OVX, and annual distribution summaries. |
| `event_market_windows.png`, `event_market_summary.csv` | Each event session and its surrounding window. Each series is scaled by its own median over the preceding 20 WTI sessions. The CSV also reports the mean RV over the next five sessions. |
| `volatility_correlations.png`, `ovx_rv_correlations.csv` | How the OVX close and trailing 22-session RV correlate with same-session RV and mean RV over the next 1, 5, or 22 sessions. Both signals use the same dates for each comparison. The CSV reports Pearson and Spearman correlations for the full sample, 2020 only, and the sample excluding 2020. |

The January 8, 2020 session had the larger same-day RV spike, at 8.26 times its preceding median versus 4.87 on February 24, 2022. The five-session average that followed was higher relative to its own baseline in the February case, at 5.89 times versus 1.46. This comparison describes the observed market windows.

To compare other trading sessions, repeat `--event` and choose a separate output directory.

```sh
python examples/summarize_market.py --event 2019-09-16 --event 2022-02-24 --output outputs/eda/finance-custom
```

## Temporal knowledge graph

[plot_tkg.py](plot_tkg.py) reads `training_ready_data` from the [GDELT DuckDB download](https://drive.google.com/file/d/1aHdinkBJgZTBLAobJ2Q_15RwJQyR1U8Z/view?usp=sharing) and decodes snapshot dates and IDs with the included [mappings](../data/gdelt_mappings.pkl). Save the DuckDB file as `inputs/gdelt_daily_bilateral_by_eventcode_add.duckdb` or pass its location with `--db`.

```sh
python examples/plot_tkg.py --date 2020-01-08 --output outputs/eda/tkg/2020-01-08
python examples/plot_tkg.py --date 2022-02-24 --output outputs/eda/tkg/2022-02-24
```

| Output | What it shows |
| --- | --- |
| `world_map_<date>.png` | Incoming and outgoing counts by country, with lines for the six strongest geographical pairs. The outlines come from [Natural Earth 1:110m](https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-0-countries/). |
| `directed_network_<date>.png` | The six strongest pairs by combined counts, with separate arrows for each direction. |
| `pair_matrix_<date>.png` | A heatmap with source entities as rows and targets as columns. |
| `directed_pairs_<date>.csv` | Counts by directed pair, including the CAMEO root 19 count and, for daily runs with earlier data, the median across up to 20 preceding snapshots. A pair missing from a preceding snapshot contributes zero. |
| `graph_activity.png`, `daily_graph.csv`, `annual_graph.csv`, `relation_roots.csv` | Snapshot activity and relation summaries across the available dataset. |

The graph uses CAMEO root codes of at least 10 and excludes self-loops from pair counts. Daily figures use GDELT event counts recovered from the stored log weights. For a monthly view, replace `--date YYYY-MM-DD` with `--month YYYY-MM`. Monthly figures count relation-edge rows.

On January 8, 2020, Iran → Iraq rose from a preceding median of 17 to 1,674 GDELT event records. On February 24, 2022, Russia → Ukraine rose from 390 to 2,458. The dates correspond to [Iran's strikes on bases housing U.S. troops in Iraq](https://missilethreat.csis.org/when-iran-attacks/) and [Russia's full-scale invasion of Ukraine](https://www.un.org/sg/en/content/sg/statements/2022-02-24/statement-the-secretary-general-ukraine).
