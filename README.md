# WTI volatility forecasting with PC1 and mean norm

This project reproduces an expanding-window comparison of HAR-OVX and HAR-OVX augmented with two features derived from a pretrained graph neural network (GNN). Both models forecast average daily realized variance over the next 1, 5, 10, 15 or 22 WTI trading sessions.

## Reproduce from GDELT events

Download the [prepared GDELT DuckDB from Google Drive](https://drive.google.com/file/d/1aHdinkBJgZTBLAobJ2Q_15RwJQyR1U8Z/view?usp=sharing) (about 1.60 GB). From the repository root, create the `inputs/` directory and save the download as `inputs/gdelt_daily_bilateral_by_eventcode_add.duckdb`. The database provides the `training_ready_data` table. The matching [GDELT mappings](data/gdelt_mappings.pkl) and [market data with RV and OVX](data/market.csv) are included in the repository.

```sh
python -m pip install -e ".[training]"
wti-forecast --db inputs/gdelt_daily_bilateral_by_eventcode_add.duckdb --mapping data/gdelt_mappings.pkl --market data/market.csv --output outputs/retrained
```

Add `--reference reference/metrics.csv` to verify the regenerated forecasts against the published table. The command trains both seeds on CPU with one PyTorch thread, writes the new graph mean vectors, then fits PC1 and the forecasting regressions. This route reads the event database, mappings, and market data. It was verified with Python 3.9.13 and PyTorch 2.8.0+cpu.

The GNN runs five warmup passes over snapshots from 2015-04-01 through 2017-12-31, then updates sequentially on the graph calendar. Each update uses directed edges, CAMEO root codes at least 10, and a Poisson loss on observed pair counts. The GCN, GRU and Transformer consume graph data only.

### Reproduce forecasts from saved graph vectors

```sh
python -m pip install -e .
wti-forecast
```

This shorter run uses [the saved CSVs](data), checks per-seed metrics against [the reference table](reference/metrics.csv), and writes forecasts and metrics to `outputs/`.

## Results

The reproduction yields 17,502 out-of-sample forecasts across two GNN seeds (42 and 123). The table averages losses across seeds. Positive improvement means lower QLIKE than HAR-OVX.

| Horizon | HAR-OVX | PC1 + Mean norm | Improvement |
| --- | ---: | ---: | ---: |
| 1 day | 0.134839 | 0.135435 | −0.44% |
| 1 week | 0.159511 | 0.153624 | 3.69% |
| 2 weeks | 0.194430 | 0.183976 | 5.38% |
| 3 weeks | 0.221938 | 0.204823 | 7.71% |
| 1 month | 0.269361 | 0.240642 | 10.66% |

The one-month one-sided HLN p-values are 0.1383 and 0.1793 for seeds 42 and 123. With 2020 excluded, one-month QLIKE is 0.155834 for PC1 + Mean norm versus 0.151636 for HAR-OVX.

## Method and inputs

For each graph snapshot, the input is the 32-dimensional mean of the GNN states across 45 oil-related entities. PC1 is fitted to the coordinate-standardized mean vectors in the current training window. Mean norm is the Euclidean norm of the original mean vector, computed before coordinate standardization. The two scores are scaled using training-window statistics and appended to log daily, weekly and monthly realized variance and log OVX. Both forecast models use Ridge with `alpha=1` and an unpenalized intercept on the log target.

Each market session uses the latest graph snapshot as of the previous WTI trading session. The fixed training start is 2018-04-05. Each horizon begins with 250 matured training labels and expands as new labels become available. Forecast dates run from April–May 2019 through March 2026.

[market.csv](data/market.csv) contains three columns: `date`, `rv` and `ovx`. It was made from the project's combined source file `rv_with_gpr.csv`. In that file, `rv` is a generic value column: rows with `symbol=CL_c1` provide realized variance, and rows with `symbol=OVX` provide the OVX closing level. The export joins those two series by date on the CL_c1 session calendar and carries the previous available OVX level forward on the five sessions without a matching OVX observation. The exported file has 2,158 sessions from 2017-10-02 through 2026-04-29. Use this included file as the market input to both commands. The two `graph_mean_seed_*.csv` inputs contain dated GDELT-based GNN mean vectors for the forecast-only route.

The Python package lives in [src/wti_forecast](src/wti_forecast). The modules `graph_data.py`, `gnn.py`, and `replay.py` handle graph inputs, the model and its online updates, and the chronological training and extraction run. The remaining modules handle market alignment, feature extraction, forecasting, and evaluation.
