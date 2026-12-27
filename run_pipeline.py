"""Reproduce the SPY replication and frozen out-of-sample comparison."""

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import run_momentum_backtest
from src.config import (
    COMMISSION_PER_SHARE,
    FIGURES_DIR,
    INITIAL_CAPITAL,
    LOOKBACK,
    MAX_LEVERAGE,
    RESULTS_DIR,
    SLIPPAGE_PER_SHARE,
    TARGET_DAILY_VOL,
    TRAIN_END,
    VOL_MULTIPLIER,
)
from src.extensions import add_confirmation_signal, build_adaptive_vm_features
from src.features import build_features, load_bars
from src.metrics import performance_metrics, trade_metrics
from src.robustness import add_dynamic_leverage, evaluate_parameter_set


def backtest(features, stop="band_vwap", sizing="dynamic", signal=None):
    return run_momentum_backtest(
        features,
        initial_capital=INITIAL_CAPITAL,
        commission_per_share=COMMISSION_PER_SHARE,
        slippage_per_share=SLIPPAGE_PER_SHARE,
        stop_mode=stop,
        sizing_mode=sizing,
        entry_signal_col=signal,
    )


def save_run(name, daily, trades):
    daily.to_csv(RESULTS_DIR / f"{name}_daily.csv", index=False)
    trades.to_csv(RESULTS_DIR / f"{name}_trades.csv", index=False)


def yearly_returns(daily):
    """Compound daily returns within each calendar year."""
    years = pd.to_datetime(daily["date"]).dt.year.rename("year")
    return (1 + daily["return"]).groupby(years).prod() - 1


def build_drawdown(daily):
    """Measure drawdown from the running peak of end-of-day equity."""
    x = daily.copy()
    x["date"] = pd.to_datetime(x["date"])
    x["growth"] = (1 + x["return"]).cumprod()
    x["running_max"] = x["growth"].cummax()
    x["drawdown"] = x["growth"] / x["running_max"] - 1
    return x


def plot_performance(series, oos):
    for drawdown in (False, True):
        fig, ax = plt.subplots(figsize=(12 if oos else 14, 5 if drawdown else 6))
        for name, daily in series.items():
            if drawdown and (
                name == "SPY Buy & Hold" or not oos and name != "Paper Dynamic"
            ):
                continue
            curve = build_drawdown(daily)
            values = curve["drawdown"] if drawdown else curve["growth"]
            ax.plot(curve["date"], values, label=name)

        if oos:
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
            title = (
                "Out-of-sample drawdowns" if drawdown else "Out-of-sample performance"
            )
            ax.set_title(f"{title} (January 2023 to April 2024)")
            filename = (
                "final_oos_drawdowns.png" if drawdown else "final_oos_equity_curves.png"
            )
        else:
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            if drawdown:
                ax.set_title("Dynamic intraday momentum drawdown")
                filename = "dynamic_strategy_drawdown.png"
            else:
                ax.axvline(TRAIN_END, linestyle="--", label="Train / test split")
                ax.set_title("SPY intraday momentum replication")
                filename = "paper_strategy_equity_curves.png"
        ax.set_xlabel("Date")
        ax.set_ylabel("Drawdown" if drawdown else "Growth of $1")
        ax.grid(alpha=0.2)
        if oos or not drawdown:
            ax.legend()
        fig.autofmt_xdate(rotation=45 if oos else 0)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)


def save_diagnostics(daily, trades):
    holding = {}
    frequency = {}
    for name, log in trades.items():
        side = log.groupby("side")["net_pnl"].agg(
            Trades="count",
            Total_PnL="sum",
            Average_PnL="mean",
            Median_PnL="median",
            Win_Rate=lambda pnl: 100 * (pnl > 0).mean(),
        )
        prefix = "paper_dynamic" if name == "Paper Dynamic" else "confirmed_breakout_v2"
        side.to_csv(RESULTS_DIR / f"{prefix}_oos_long_short.csv")
        minutes = (log["exit_time"] - log["entry_time"]).dt.total_seconds() / 60
        holding[name] = {
            "Average Holding Minutes": minutes.mean(),
            "Median Holding Minutes": minutes.median(),
            "Maximum Holding Minutes": minutes.max(),
        }
        frequency[name] = {
            "Total Trades": len(log),
            "Trades / Backtest Day": len(log) / len(daily[name]),
            "Trading Days": len(daily[name]),
        }
    pd.DataFrame(holding).T.to_csv(RESULTS_DIR / "oos_holding_period_comparison.csv")
    pd.DataFrame(frequency).T.to_csv(RESULTS_DIR / "oos_trade_frequency_comparison.csv")
    pd.DataFrame({name: yearly_returns(d) for name, d in daily.items()}).to_csv(
        RESULTS_DIR / "oos_yearly_returns.csv"
    )


def compare_samples(features, spy):
    """Start each sample at the same capital, retaining prior feature history."""
    rows = []
    yearly = {}
    for period, mask, label in [
        ("train", features["date"] <= TRAIN_END, "Train 2018-2022"),
        ("oos", features["date"] > TRAIN_END, "Test 2023-Apr 2024"),
    ]:
        sample = features.loc[mask]
        benchmark = spy.loc[
            spy["date"] <= TRAIN_END if period == "train" else spy["date"] > TRAIN_END
        ]
        daily = {}
        trades = {}
        for name, prefix, signal in [
            ("Paper Dynamic", "paper_dynamic", None),
            ("Confirmed Breakout v2", "confirmed_breakout_v2", "confirmed_signal"),
        ]:
            daily[name], trades[name] = backtest(sample, signal=signal)
            save_run(f"{prefix}_{period}", daily[name], trades[name])
            returns = yearly_returns(daily[name])
            yearly[name] = (
                pd.concat([yearly[name], returns]) if name in yearly else returns
            )
        daily["SPY Buy & Hold"] = benchmark
        for name, data in daily.items():
            rows.append(
                {
                    "Strategy": name,
                    "Sample": label,
                    **performance_metrics(data["return"]),
                    "Trades": len(trades[name]) if name in trades else None,
                }
            )
        if period == "oos":
            comparison = pd.DataFrame(
                {name: trade_metrics(t) for name, t in trades.items()}
            )
            comparison.T.to_csv(RESULTS_DIR / "final_oos_trade_comparison.csv")
            save_diagnostics(daily, trades)
            plot_performance(daily, oos=True)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "final_train_test_comparison.csv", index=False)
    yearly["SPY Buy & Hold"] = yearly_returns(spy)
    pd.DataFrame(yearly).to_csv(RESULTS_DIR / "yearly_strategy_comparison.csv")
    return results


def replicate_variants(features, spy):
    """Run the three published variants with continuous equity across the split."""
    series = {}
    for name, prefix, stop, sizing in [
        ("Opposite Band", "baseline", "opposite_band", "fixed"),
        ("Band + VWAP", "vwap", "band_vwap", "fixed"),
        ("Band + VWAP + Dynamic", "dynamic", "band_vwap", "dynamic"),
    ]:
        daily, trades = backtest(features, stop, sizing)
        save_run(prefix, daily, trades)
        series[name] = daily
    series["SPY Buy & Hold"] = spy
    summary = pd.DataFrame(
        {name: performance_metrics(d["return"]) for name, d in series.items()}
    )
    summary.T.to_csv(RESULTS_DIR / "paper_strategy_comparison.csv")
    rows = []
    for name, data in series.items():
        for label, mask in [
            ("Train", data["date"] <= TRAIN_END),
            ("Test", data["date"] > TRAIN_END),
        ]:
            rows.append(
                {
                    "Strategy": "SPY" if name == "SPY Buy & Hold" else name,
                    "Sample": label,
                    **performance_metrics(data.loc[mask, "return"]),
                }
            )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "train_test_metrics.csv", index=False)
    series["Paper Dynamic"] = series.pop("Band + VWAP + Dynamic")
    plot_performance(series, oos=False)


def sensitivity(raw):
    """Vary one parameter at a time using only development-period returns."""
    for column, values, filename, reference, plots in [
        (
            "Lookback",
            [5, 10, 14, 20, 30, 60, 90],
            "lookback",
            LOOKBACK,
            [("Sharpe Ratio", "sharpe"), ("Annualized Return", "return")],
        ),
        (
            "Volatility Multiplier",
            [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2],
            "vol_multiplier",
            VOL_MULTIPLIER,
            [("Sharpe Ratio", "sharpe"), ("Trades", "trades")],
        ),
    ]:
        rows = []
        for value in values:
            metrics = evaluate_parameter_set(
                raw,
                performance_metrics,
                TRAIN_END,
                lookback=value if column == "Lookback" else LOOKBACK,
                vol_multiplier=(
                    value if column == "Volatility Multiplier" else VOL_MULTIPLIER
                ),
                initial_capital=INITIAL_CAPITAL,
                commission_per_share=COMMISSION_PER_SHARE,
                slippage_per_share=SLIPPAGE_PER_SHARE,
                target_vol=TARGET_DAILY_VOL,
                max_leverage=MAX_LEVERAGE,
            )
            rows.append({column: value, **metrics})
        results = pd.DataFrame(rows)
        results.to_csv(RESULTS_DIR / f"robustness_{filename}.csv", index=False)
        for metric, suffix in plots:
            fig, ax = plt.subplots(figsize=(10, 6))
            scale = 100 if metric == "Annualized Return" else 1
            ax.plot(results[column], results[metric] * scale, marker="o")
            ax.axvline(reference, linestyle="--", label=f"Paper value = {reference}")
            ax.set_title(f"{column} sensitivity (2018–2022)")
            ax.set_xlabel("Lookback (trading days)" if column == "Lookback" else column)
            ax.set_ylabel("Annualized return (%)" if scale == 100 else metric)
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(
                FIGURES_DIR / f"robustness_{filename}_{suffix}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)


def main(full=False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_bars()
    features = build_features(raw, lookback=LOOKBACK, vol_multiplier=VOL_MULTIPLIER)
    features = add_dynamic_leverage(
        features, target_vol=TARGET_DAILY_VOL, max_leverage=MAX_LEVERAGE
    )
    spy = features.groupby("date", as_index=False).agg(close=("close", "last"))
    spy["return"] = spy["close"].pct_change()
    spy = spy.dropna()

    if full:
        replicate_variants(features, spy)
        sensitivity(raw)
        adaptive = build_adaptive_vm_features(
            raw,
            lookback=LOOKBACK,
            target_vol=TARGET_DAILY_VOL,
            max_leverage=MAX_LEVERAGE,
        )
        daily, trades = backtest(adaptive.loc[adaptive["date"] <= TRAIN_END])
        adaptive_metrics = {
            **performance_metrics(daily["return"]),
            "Trades": len(trades),
        }

    results = compare_samples(add_confirmation_signal(features), spy)
    if full:
        paper = results.iloc[0].drop(["Strategy", "Sample"]).to_dict()
        comparison = pd.DataFrame(
            {"Paper Dynamic": paper, "Adaptive VM": adaptive_metrics}
        )
        comparison.T.to_csv(RESULTS_DIR / "adaptive_vm_v1_train_results.csv")
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include the continuous replication, sensitivity sweeps and adaptive extension.",
    )
    main(full=parser.parse_args().full)
