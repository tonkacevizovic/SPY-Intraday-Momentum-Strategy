# SPY Intraday Momentum: Empirical Replication, Robustness Analysis, and Strategy Extensions

This study asks whether SPY intraday breakouts remain profitable after trading costs and whether adaptive thresholds or delayed entry improve risk-adjusted returns. Over 330 out-of-sample sessions, the replicated dynamic strategy returned **50.11%** with a **2.41 Sharpe ratio**. Neither extension improved on it in the period used to evaluate that extension.

## Published strategy

Carlo Zarattini, Andrew Aziz and Andrea Barbon (2024). [Beat the Market: An Effective Intraday Momentum Strategy for S&P500 ETF (SPY)](https://www.sfi.ch/en/publications/n-24-97-beat-the-market-an-effective-intraday-momentum-strategy-for-s-p500-etf-spy), working paper 24-97.

The paper defines a time-specific noise area. At each decision minute, the strategy estimates the mean absolute return from the session open to that minute’s close over the preceding 14 sessions. It expands the higher of today’s open and yesterday’s close upward by this percentage and the lower of the two downward. This accounts for overnight gaps.

The replication compares three published variants. The first uses the opposite band as a stop. The second uses the tighter of the current band and session volume-weighted average price (VWAP). Both use fixed exposure. The third, **Paper Dynamic**, adds volatility-based sizing.

## Data and implementation

The sample contains 613,470 one-minute Alpaca SPY bars across 1,573 complete sessions from January 2, 2018 through April 30, 2024. Each session has 390 bars from 09:30 through 15:59 New York time. The shorter sample overlaps the paper’s 2007–2024 period.

- **Execution.** Every 30 minutes from 10:00 through 15:30, the engine uses the minute open to enter long above the upper band or short below the lower band. It checks stops at the same times, using VWAP through the previous minute. Remaining positions close at the last bar’s close.
- **Sizing.** Each run starts with $100,000. Whole shares are sized from opening equity and the session open. Fixed exposure uses 1× equity. Dynamic leverage divides a 2% daily volatility target by the standard deviation of the previous 14 daily SPY returns, capped at 4×.
- **Costs.** Each fill incurs $0.0035 commission and $0.001 adverse slippage per share. The SPY benchmark uses close-to-close price returns without trading costs.
- **Validation.** Development ends December 31, 2022. The frozen specifications use January 2023 through April 2024 for testing. Rolling estimates carry prior history across the split. The comparison resets capital for each period and excludes warm-up days.

## Results

The [continuous replication](output/results/paper_strategy_comparison.csv) produced full-sample Sharpe ratios of 0.66 for the opposite-band stop, 1.23 for the band and VWAP stop, and 1.69 with dynamic sizing. Dynamic sizing raised annualized volatility from 7.41% to 14.66%.

The [train and test comparison](output/results/final_train_test_comparison.csv) uses compounded total returns, 252 trading days per year, a zero risk-free rate and end-of-day drawdowns. Volatility is annualized.

| Period | Strategy | Total return | Volatility | Sharpe | Max drawdown | Trades |
|---|---|---:|---:|---:|---:|---:|
| 2018–2022 | Paper Dynamic | 187.83% | 15.01% | 1.52 | −11.32% | 1,071 |
| 2018–2022 | Confirmed breakout | 135.99% | 12.40% | 1.48 | −10.05% | 685 |
| 2018–2022 | SPY buy and hold | 42.28% | 19.88% | 0.46 | −34.23% | — |
| 2023–Apr 2024 | Paper Dynamic | 50.11% | 13.27% | 2.41 | −6.28% | 312 |
| 2023–Apr 2024 | Confirmed breakout | 16.11% | 10.81% | 1.11 | −9.06% | 202 |
| 2023–Apr 2024 | SPY buy and hold | 31.27% | 12.86% | 1.68 | −10.28% | — |

The [continuous run](output/results/train_test_metrics.csv) reports 50.13% for Paper Dynamic over the same test dates. Carrying the larger training balance into 2023 changes whole-share rounding.

[Out-of-sample equity curves](output/figures/final_oos_equity_curves.png) · [Drawdowns](output/figures/final_oos_drawdowns.png) · [Trade statistics](output/results/final_oos_trade_comparison.csv)

## Robustness and original extensions

The independent analysis combines a backtesting framework, sensitivity tests and two entry-rule experiments.

- **Sensitivity.** The training Sharpe peaked at 1.52 for the published 14-day lookback and 1.0 band multiplier in separate sweeps. It ranged from 1.11 to 1.52 across [5–90 sessions](output/results/robustness_lookback.csv) and fell to 0.39 at a [2.0 multiplier](output/results/robustness_vol_multiplier.csv). Longer lookbacks reduce the number of eligible sessions.
- **Adaptive bands.** The multiplier changed to 0.75 or 1.25 when recent volatility fell below 80% or exceeded 120% of its trailing 60-session median. The [training Sharpe fell to 1.37](output/results/adaptive_vm_v1_train_results.csv) and drawdown deepened to −14.32%. The rule was rejected before testing.
- **Confirmed breakout.** Two consecutive same-direction breakouts within one session were required for entry. Lower training volatility and a Sharpe of 1.48 justified testing the frozen rule. It reduced test trades by 35%, but [short positions lost $6,774](output/results/confirmed_breakout_v2_oos_long_short.csv) and the strategy lagged SPY. Waiting for confirmation may have sacrificed part of the move.

The dynamic specification performed best on test Sharpe and total return. The 16-month holdout is short and falls within the published sample. Fixed execution costs omit market impact, financing and borrow fees. The results support the baseline on these data and leave performance in other regimes uncertain.

## Reproduction

Run from the repository root with Python 3.12. The [notebook](research.ipynb) reads the saved results without credentials or market data.

```bash
python -m pip install -r requirements.txt
jupyter lab research.ipynb
```

For a backtest, supply either `data/processed/SPY_1min_clean.csv` or the seven annual Alpaca minute-bar exports `data/raw/SPY_2018.csv` through `SPY_2024.csv`. The loader prefers the cleaned file. For annual files, use UTC timestamps and columns `symbol, timestamp, open, high, low, close, volume, trade_count, vwap`. The final export must include April 30, 2024. The cleaned file may use New York timestamps with explicit UTC offsets. The original feed and adjustment settings were implicit in the Alpaca client defaults, so fresh exports may differ.

```bash
python run_pipeline.py
python run_pipeline.py --full
```

Choose the first command for the split comparison and diagnostics or the second to include the continuous replication, parameter sweeps and adaptive extension. Each command replaces its corresponding results and figures. Earlier tables use Hit Ratio for the fraction of profitable days. Regenerated tables label this measure Positive Day Ratio.

| Path | Contents |
|---|---|
| [src/](src/) | Configuration, feature construction, backtesting, metrics, sensitivity and extensions |
| [run_pipeline.py](run_pipeline.py) | Data loading, experiments, tables and plots |
| [output/results/](output/results/) | Daily equity, trade logs, performance summaries and diagnostics |
| [output/figures/](output/figures/) | Equity curves, drawdowns and sensitivity plots |
