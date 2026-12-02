from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from rebalance_lab.backtest import CONTROL_TICKERS, MonthlyBacktester, evaluate_strategies, save_result_artifacts
from rebalance_lab.data import fetch_sp500_snapshot, load_or_refresh_price_cache, persist_universe_snapshot
from rebalance_lab.strategies import build_strategy_library


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare monthly stock rebalancing strategies and generate latest recommendations."
    )
    parser.add_argument("--start", default="2014-01-01", help="Backtest start date, YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="Optional end date, YYYY-MM-DD")
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Run only a single top-N value instead of a sweep",
    )
    parser.add_argument(
        "--top-n-values",
        default="5,10,15,20,25,30",
        help="Comma-separated top-N values to compare",
    )
    parser.add_argument(
        "--rebalance-frequency",
        default=None,
        help="Run a single rebalance frequency: weekly, monthly, bimonthly, quarterly, semiannual, annual",
    )
    parser.add_argument(
        "--rebalance-frequencies",
        default="monthly",
        help="Comma-separated rebalance frequencies to compare",
    )
    parser.add_argument(
        "--strategies",
        default=None,
        help="Comma-separated strategy names to compare. Defaults to all strategies.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=10_000.0,
        help="Initial capital for the integer-share simulation",
    )
    parser.add_argument(
        "--rebalance-contribution",
        type=float,
        default=0.0,
        help="Cash contribution added immediately before every scheduled rebalance",
    )
    parser.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=7.0,
        help="One-way cost applied on traded notional in basis points",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore cached price data and download again",
    )
    parser.add_argument(
        "--rebalance-shift-days",
        type=int,
        default=30,
        help="Number of days to shift rebalance date earlier (default: 30)",
    )
    parser.add_argument(
        "--allocation-override",
        default=None,
        choices=["equal_weight", "inverse_volatility", "risk_parity", "mean_variance"],
        help="Override all strategies' asset allocation method",
    )
    parser.add_argument(
        "--hybrid-weights",
        default=None,
        help="Comma-separated strategy:weight values for hybrid_strategy, e.g. 'momentum_12m:0.5,risk_adjusted_momentum:0.5'",
    )
    return parser.parse_args()


def parse_top_n_values(args: argparse.Namespace) -> list[int]:
    if args.top_n is not None:
        return [args.top_n]
    values = []
    for raw in args.top_n_values.split(","):
        raw = raw.strip()
        if raw:
            values.append(int(raw))
    unique_values = sorted(set(values))
    if not unique_values:
        raise ValueError("At least one top-N value must be provided.")
    return unique_values


def parse_rebalance_frequencies(args: argparse.Namespace) -> list[str]:
    supported = ["weekly", "monthly", "bimonthly", "quarterly", "semiannual", "annual"]
    if args.rebalance_frequency is not None:
        values = [args.rebalance_frequency.strip().lower()]
    else:
        values = [value.strip().lower() for value in args.rebalance_frequencies.split(",") if value.strip()]
    unique_values = []
    for value in values:
        if value not in supported:
            raise ValueError(f"Unsupported rebalance frequency: {value}")
        if value not in unique_values:
            unique_values.append(value)
    if not unique_values:
        raise ValueError("At least one rebalance frequency must be provided.")
    return unique_values


def parse_hybrid_weights(raw: str | None) -> dict[str, float]:
    weights: dict[str, float] = {}
    if not raw:
        return weights
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            continue
        key, val = part.split(":", 1)
        try:
            weights[key.strip()] = float(val.strip())
        except ValueError:
            pass
    return weights


def parse_strategy_names(args: argparse.Namespace) -> list[str] | None:
    if args.strategies is None:
        return None
    supported = {strategy.name for strategy in build_strategy_library()}
    supported.add("hybrid_strategy")
    values = [value.strip() for value in args.strategies.split(",") if value.strip()]
    unique_values = []
    for value in values:
        if value not in supported:
            raise ValueError(f"Unsupported strategy: {value}")
        if value not in unique_values:
            unique_values.append(value)
    if not unique_values:
        raise ValueError("At least one strategy must be provided.")
    return unique_values


def main() -> None:
    args = parse_args()
    top_n_values = parse_top_n_values(args)
    rebalance_frequencies = parse_rebalance_frequencies(args)
    strategy_names = parse_strategy_names(args)
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / "outputs"
    cache_dir = output_dir / "cache"

    universe_snapshot = fetch_sp500_snapshot()
    persist_universe_snapshot(universe_snapshot, output_dir / "sp500_snapshot.csv")
    print(f"S&P 500 list: {universe_snapshot.source}, verified at {universe_snapshot.verified_at or 'unknown'}")
    if universe_snapshot.warning:
        print(f"Universe warning: {universe_snapshot.warning}")

    tickers = sorted(set(universe_snapshot.tickers + CONTROL_TICKERS))
    price_bundle = load_or_refresh_price_cache(
        tickers=tickers,
        start=args.start,
        end=args.end,
        cache_path=cache_dir / "price_history.parquet",
        force_refresh=args.force_refresh,
    )
    if price_bundle.warning:
        print(f"Price data warning: {price_bundle.warning}")
    if price_bundle.refresh_notice:
        print(f"Price refresh notice: {price_bundle.refresh_notice}")
    if price_bundle.recovered_quotes:
        print(f"Recovered latest closes from regular-session closing quotes: {price_bundle.recovered_quotes}")
    open_prices = price_bundle.open_prices
    close_prices = price_bundle.close_prices
    volume_prices = price_bundle.volume_prices

    available_universe = [ticker for ticker in universe_snapshot.tickers if ticker in close_prices.columns]
    if len(close_prices) < 2 or not available_universe or any(ticker not in close_prices.columns for ticker in CONTROL_TICKERS):
        raise ValueError("Insufficient valid market closing data for the requested period.")
    open_prices = open_prices.loc[:, available_universe + CONTROL_TICKERS]
    close_prices = close_prices.loc[:, available_universe + CONTROL_TICKERS]
    volume_prices = volume_prices.loc[:, available_universe + CONTROL_TICKERS]
    eligible_from = build_eligibility_map(universe_snapshot.metadata, available_universe)

    backtester = MonthlyBacktester(
        open_prices=open_prices,
        close_prices=close_prices,
        volume_prices=volume_prices,
        universe=available_universe,
        transaction_cost_bps=args.transaction_cost_bps,
        eligible_from=eligible_from,
        initial_capital=args.initial_capital,
        rebalance_frequency=rebalance_frequencies[0],
        rebalance_contribution=args.rebalance_contribution,
        rebalance_shift_days=args.rebalance_shift_days,
        non_trading_day_adjustment="prior",
        allocation_mode_override=args.allocation_override,
        hybrid_weights=parse_hybrid_weights(args.hybrid_weights),
    )
    runs = evaluate_strategies(
        backtester,
        top_n_values=top_n_values,
        rebalance_frequencies=rebalance_frequencies,
        strategy_names=strategy_names,
    )
    summary, top_n_summary, best_run = save_result_artifacts(
        backtester, runs, output_dir,
        price_warning=price_bundle.warning, recovered_quotes=price_bundle.recovered_quotes,
        refresh_notice=price_bundle.refresh_notice,
        universe_status=universe_snapshot.status(),
    )

    latest_market_date = close_prices.index[-1].strftime("%Y-%m-%d")
    best_row = summary.iloc[0]
    current_holdings = pd.read_csv(output_dir / "current_model_portfolio.csv")
    latest_recommendations = pd.read_csv(output_dir / "latest_recommendations.csv")
    write_report(
        output_dir=output_dir,
        latest_market_date=latest_market_date,
        universe_size=len(available_universe),
        best_row=best_row,
        top_n_summary=top_n_summary,
        rebalance_frequencies=rebalance_frequencies,
        strategy_names=strategy_names,
        rebalance_contribution=args.rebalance_contribution,
        current_holdings=current_holdings,
        latest_recommendations=latest_recommendations,
    )

    print(f"Latest market data: {latest_market_date}")
    print(f"Universe size used: {len(available_universe)} stocks")
    print(f"Top-N values tested: {', '.join(str(value) for value in top_n_values)}")
    print(f"Rebalance frequencies tested: {', '.join(rebalance_frequencies)}")
    print(f"Strategies tested: {', '.join(strategy_names or [strategy.name for strategy in build_strategy_library()])}")
    print(f"Best strategy: {best_row['strategy']} ({best_row['description']})")
    print(f"Best Frequency: {best_row['rebalance_frequency']}")
    print(f"Best Top N: {int(best_row['top_n'])}")
    print("Execution assumption: signal on scheduled close, trade on next trading day open")
    print(f"Initial capital: {best_row['initial_capital']:.2f}")
    print(f"Total contributions: {best_row.get('total_contributions', 0.0):.2f}")
    print(f"Total invested capital: {best_row.get('total_invested_capital', best_row['initial_capital']):.2f}")
    print(f"Total return: {best_row['total_return']:.2%}")
    print(f"CAGR: {best_row['cagr']:.2%}")
    print(f"Max drawdown: {best_row['max_drawdown']:.2%}")
    print()
    print("Best result by Top N:")
    for row in top_n_summary.itertuples(index=False):
        print(
            f"  freq={row.rebalance_frequency}, N={row.top_n}: strategy={row.strategy}, "
            f"total_return={row.total_return:.2%}, CAGR={row.cagr:.2%}"
        )
    print()
    print("Current model portfolio:")
    if current_holdings.empty:
        print("  No active holdings.")
    else:
        for row in current_holdings.itertuples(index=False):
            if row.ticker == "CASH":
                print(f"  CASH: value={row.market_value:.2f}, weight={row.weight:.2%}")
            else:
                print(
                    f"  {row.ticker}: shares={int(row.shares)}, weight={row.weight:.2%}, "
                    f"latest_price={row.latest_price:.2f}, value={row.market_value:.2f}"
                )
    print()
    print("Latest ranking snapshot for the best strategy:")
    for row in latest_recommendations.itertuples(index=False):
        print(
            "  "
            f"{row.ticker}: score={row.score:.4f}, price={row.latest_price:.2f}, "
            f"1m={row.ret_1m:.2%}, 3m={row.ret_3m:.2%}, 6m={row.ret_6m:.2%}, 12m={row.ret_12m:.2%}"
        )
    print()
    print("Saved files:")
    print("  outputs/backtest_summary.csv")
    print("  outputs/top_n_summary.csv")
    print("  outputs/current_model_portfolio.csv")
    print("  outputs/latest_recommendations.csv")
    print("  outputs/monthly_portfolio_history.csv")
    print("  outputs/trade_log.csv")
    print("  outputs/rebalance_summary.csv")
    print("  outputs/latest_report.md")


def write_report(
    output_dir: Path,
    latest_market_date: str,
    universe_size: int,
    best_row: pd.Series,
    top_n_summary: pd.DataFrame,
    rebalance_frequencies: list[str],
    strategy_names: list[str] | None,
    rebalance_contribution: float,
    current_holdings: pd.DataFrame,
    latest_recommendations: pd.DataFrame,
) -> None:
    tested_strategy_names = strategy_names or [strategy.name for strategy in build_strategy_library()]
    lines = [
        "# Monthly Rebalancing Report",
        "",
        f"- Latest completed market close used: {latest_market_date}",
        f"- Universe size used: {universe_size} stocks",
        f"- Rebalance frequencies tested: {', '.join(rebalance_frequencies)}",
        f"- Strategies tested: {', '.join(tested_strategy_names)}",
        "- Execution assumption: signal on scheduled close, trade on next trading day open",
        f"- Best strategy: {best_row['strategy']}",
        f"- Description: {best_row['description']}",
        f"- Best rebalance frequency: {best_row['rebalance_frequency']}",
        f"- Best top N: {int(best_row['top_n'])}",
        f"- Initial capital: {best_row['initial_capital']:.2f}",
        f"- Rebalance contribution: {rebalance_contribution:.2f}",
        f"- Total contributions: {best_row.get('total_contributions', 0.0):.2f}",
        f"- Total invested capital: {best_row.get('total_invested_capital', best_row['initial_capital']):.2f}",
        f"- Total return: {best_row['total_return']:.2%}",
        f"- CAGR: {best_row['cagr']:.2%}",
        f"- Annual volatility: {best_row['annual_volatility']:.2%}",
        f"- Sharpe: {best_row['sharpe']:.2f}",
        f"- Max drawdown: {best_row['max_drawdown']:.2%}",
        f"- Final equity: {best_row['final_equity']:.2f}",
        "",
        "## Best Result By Top N",
        "",
    ]
    for row in top_n_summary.itertuples(index=False):
        lines.append(
            f"- freq={row.rebalance_frequency}, N={row.top_n}: {row.strategy}, "
            f"total return {row.total_return:.2%}, CAGR {row.cagr:.2%}"
        )
    lines.extend(["", "## Current Model Portfolio", ""])
    if current_holdings.empty:
        lines.append("- No active holdings")
    else:
        for row in current_holdings.itertuples(index=False):
            if row.ticker == "CASH":
                lines.append(f"- CASH: value {row.market_value:.2f}, weight {row.weight:.2%}")
            else:
                lines.append(
                    f"- {row.ticker}: shares {int(row.shares)}, latest price {row.latest_price:.2f}, "
                    f"value {row.market_value:.2f}, weight {row.weight:.2%}"
                )
    lines.extend(["", "## Latest Ranking Snapshot", ""])
    for row in latest_recommendations.itertuples(index=False):
        lines.append(
            f"- {row.ticker}: score {row.score:.4f}, price {row.latest_price:.2f}, "
            f"1m {row.ret_1m:.2%}, 3m {row.ret_3m:.2%}, 6m {row.ret_6m:.2%}, 12m {row.ret_12m:.2%}"
        )
    lines.extend(
        [
            "",
            "## Exported Files",
            "",
            "- outputs/backtest_summary.csv: all strategy x top-N combinations",
            "- outputs/top_n_summary.csv: best result for each top-N",
            "- outputs/current_model_portfolio.csv: current integer-share portfolio plus cash",
            "- outputs/latest_recommendations.csv: ranked candidates for the best strategy",
            "- outputs/monthly_portfolio_history.csv: portfolio after each rebalance",
            "- outputs/trade_log.csv: every buy and sell with prices",
            "- outputs/rebalance_summary.csv: one row per rebalance event",
        ]
    )
    report_path = output_dir / "latest_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_eligibility_map(metadata: pd.DataFrame, universe: list[str]) -> dict[str, pd.Timestamp]:
    eligible_from: dict[str, pd.Timestamp] = {}
    columns = {column.lower(): column for column in metadata.columns}
    symbol_column = columns.get("symbol")
    date_added_column = columns.get("date added")
    if symbol_column is None or date_added_column is None:
        return eligible_from

    reduced = metadata[[symbol_column, date_added_column]].copy()
    reduced[date_added_column] = pd.to_datetime(reduced[date_added_column], errors="coerce")
    reduced = reduced.dropna(subset=[symbol_column]).drop_duplicates(subset=[symbol_column], keep="last")
    for _, row in reduced.iterrows():
        symbol = row[symbol_column]
        date_added = row[date_added_column]
        if symbol in universe and pd.notna(date_added):
            eligible_from[symbol] = pd.Timestamp(date_added).tz_localize(None)
    return eligible_from


if __name__ == "__main__":
    main()
