# WTI volatility forecasting with PC1 and mean norm

This project reproduces an expanding-window comparison of HAR-OVX and HAR-OVX augmented with two features derived from a pretrained graph neural network (GNN). Both models forecast average daily realized variance over the next 1, 5, 10, 15 or 22 WTI trading sessions.

## Reproduce the results

Run these commands from the repository root with Python 3.9 or later.

```sh
python -m pip install -e .
wti-forecast
```

The command uses the frozen CSVs in [data](data), checks the per-seed metrics against [the reference table](reference/metrics.csv), and writes daily forecasts and metrics to `outputs/`. Use `wti-forecast --help` to change the input or output location.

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

`market.csv` contains session-level CL_c1 realized variance and OVX aligned to those sessions. The two `graph_mean_seed_*.csv` inputs contain dated GDELT-based GNN mean vectors. These frozen inputs make the forecast results reproducible without a GDELT database or GNN training. The reproducibility scope starts at the saved graph vectors.

The Python package lives in [src/wti_forecast](src/wti_forecast). Its modules handle data alignment, feature extraction and model fitting, and out-of-sample evaluation.
