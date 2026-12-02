from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from quant_tools import render_asset_comparison, render_contribution_simulator
from rebalance_lab.backtest import (
    CONTROL_TICKERS,
    RECOMMENDATION_COLUMNS,
    RESULT_DATA_STATUS_FILE,
    RESULT_SCHEMA_VERSION,
    SIGNAL_RECOMMENDATIONS_FILE,
    MonthlyBacktester,
    build_equity_curves,
    evaluate_strategies,
    save_result_artifacts,
)
from rebalance_lab.data import fetch_sp500_snapshot, load_or_refresh_price_cache, persist_universe_snapshot
from rebalance_lab.planner import build_purchase_plan
from rebalance_lab.schedule import latest_completed_session
from rebalance_lab.strategies import build_strategy_library
from run_pipeline import build_eligibility_map


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"


@st.cache_resource(show_spinner="S&P 500 종목 구성을 분석하고 있습니다...", ttl=3600)
def cached_fetch_sp500_snapshot():
    return fetch_sp500_snapshot()


# Keep the existing callable name. Only the on-disk parquet is cached, not
# the outcome of a Streamlit refresh attempt.
cached_load_or_refresh_price_cache = load_or_refresh_price_cache


def ensure_rebalance_frequency_column(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    if "rebalance_frequency" not in normalized.columns:
        normalized["rebalance_frequency"] = "monthly"
    normalized["rebalance_frequency"] = normalized["rebalance_frequency"].fillna("monthly").astype(str)
    return normalized


def parse_top_n_text(raw: str) -> list[int]:
    try:
        values = sorted({int(part.strip()) for part in raw.split(",") if part.strip()})
    except ValueError:
        raise ValueError("Top N에는 1 이상의 정수를 쉼표로 구분해 입력하세요.") from None
    if not values:
        raise ValueError("Top N 값을 하나 이상 입력해야 합니다.")
    if values[0] < 1:
        raise ValueError("Top N은 1 이상의 정수여야 합니다.")
    return values


def parse_frequency_text(raw: str) -> list[str]:
    supported = ["weekly", "monthly", "bimonthly", "quarterly", "semiannual", "annual"]
    values = []
    for part in raw.split(","):
        value = part.strip().lower()
        if not value:
            continue
        if value not in supported:
            raise ValueError(f"지원하지 않는 리밸런싱 주기입니다: {value}")
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("리밸런싱 주기를 하나 이상 입력해야 합니다.")
    return values


def selected_strategy_names_from_checkboxes() -> list[str]:
    selected = []
    with st.expander("전략 선택", expanded=True):
        st.caption("체크한 전략만 백테스트에 포함합니다.")
        for strategy in build_strategy_library():
            enabled = st.checkbox(
                strategy.name,
                value=True,
                help=strategy.description,
                key=f"strategy_checkbox_{strategy.name}",
            )
            if enabled:
                selected.append(strategy.name)
    return selected


def render_backtest_period(today: date) -> tuple[date, date]:
    periods = {"최근 1년": 1, "최근 3년": 3, "최근 5년": 5, "최근 10년": 10, "직접 지정": None}
    period = st.selectbox("백테스트 기간", list(periods), index=3)
    if st.checkbox("종료일 지정", value=False):
        end = st.date_input("종료일", value=today, min_value=date(1900, 1, 1), max_value=today)
    else:
        end = today
    years = periods[period]
    if years is None:
        start = st.date_input("시작일", value=date(2014, 1, 1), min_value=date(1900, 1, 1), max_value=today)
    else:
        start = (pd.Timestamp(end) - pd.DateOffset(years=years)).date()
    st.caption(f"다음 실행 기간 · {start:%Y-%m-%d} ~ {end:%Y-%m-%d}")
    return start, end


def run_backtest(
    *,
    start: str,
    end: str | None,
    top_n_values: list[int],
    rebalance_frequencies: list[str],
    strategy_names: list[str],
    initial_capital: float,
    rebalance_contribution: float,
    transaction_cost_bps: float,
    force_refresh: bool,
    rebalance_shift_days: int,
    allocation_override: str | None = None,
    hybrid_weights: dict[str, float] | None = None,
) -> dict[str, object]:
    last_day = date.fromisoformat(end) if end else pd.Timestamp.now(tz="Asia/Seoul").date()
    if date.fromisoformat(start) >= last_day:
        raise ValueError("시작일은 종료일보다 앞서야 합니다.")
    if force_refresh:
        # A deliberate refresh also checks for newly added/removed members.
        cached_fetch_sp500_snapshot.clear()
    universe_snapshot = cached_fetch_sp500_snapshot()
    persist_universe_snapshot(universe_snapshot, OUTPUT_DIR / "sp500_snapshot.csv")
    universe_status = universe_snapshot.status()

    tickers = sorted(set(universe_snapshot.tickers + CONTROL_TICKERS))
    # Parquet is the persistent price cache; don't memoize refresh failures.
    price_bundle = cached_load_or_refresh_price_cache(
        tickers=tickers,
        start=start,
        # The UI's end date is inclusive. The price layer resolves the last
        # completed NYSE session from this exclusive download boundary.
        end=(last_day + timedelta(days=1)).isoformat(),
        cache_path=CACHE_DIR / "price_history.parquet",
        force_refresh=force_refresh,
    )
    open_prices = price_bundle.open_prices
    close_prices = price_bundle.close_prices
    volume_prices = price_bundle.volume_prices
    if len(close_prices) < 2 or close_prices.empty:
        raise ValueError(price_bundle.warning or "선택한 기간에 가격 데이터가 있는 거래일이 부족합니다. 기간을 변경해 주세요.")
    available_universe = [ticker for ticker in universe_snapshot.tickers if ticker in close_prices.columns]
    if not available_universe or any(ticker not in close_prices.columns for ticker in CONTROL_TICKERS):
        raise ValueError("S&P 500 종목 또는 SPY의 유효한 장 마감 가격 데이터가 부족합니다.")
    open_prices = open_prices.loc[:, available_universe + CONTROL_TICKERS]
    close_prices = close_prices.loc[:, available_universe + CONTROL_TICKERS]
    volume_prices = volume_prices.loc[:, available_universe + CONTROL_TICKERS]
    eligible_from = build_eligibility_map(universe_snapshot.metadata, available_universe)

    backtester = MonthlyBacktester(
        open_prices=open_prices,
        close_prices=close_prices,
        volume_prices=volume_prices,
        universe=available_universe,
        transaction_cost_bps=transaction_cost_bps,
        eligible_from=eligible_from,
        initial_capital=initial_capital,
        rebalance_frequency=rebalance_frequencies[0],
        rebalance_contribution=rebalance_contribution,
        rebalance_shift_days=rebalance_shift_days,
        non_trading_day_adjustment="prior",
        allocation_mode_override=allocation_override,
        hybrid_weights=hybrid_weights,
    )
    runs = evaluate_strategies(
        backtester,
        top_n_values=top_n_values,
        rebalance_frequencies=rebalance_frequencies,
        strategy_names=strategy_names,
    )
    summary, top_n_summary, best_run = save_result_artifacts(
        backtester, runs, OUTPUT_DIR,
        price_warning=price_bundle.warning, recovered_quotes=price_bundle.recovered_quotes,
        refresh_notice=price_bundle.refresh_notice,
        universe_status=universe_status,
    )

    results = {
        "requested_start": start,
        "requested_end": end,
        "rebalance_frequencies": rebalance_frequencies,
        "strategy_names": strategy_names,
        "rebalance_contribution": rebalance_contribution,
        "latest_market_date": close_prices.index[-1].strftime("%Y-%m-%d"),
        "price_warning": price_bundle.warning,
        "refresh_notice": price_bundle.refresh_notice,
        "recovered_quotes": price_bundle.recovered_quotes,
        "requires_recalculation": False,
        "universe_status": universe_status,
        "universe_size": len(available_universe),
        "backtester": backtester,
        "runs": runs,
        "summary": summary,
        "top_n_summary": top_n_summary,
        "best_run": best_run,
        "best_row": summary.iloc[0],
        "equity_curves": build_equity_curves(backtester, runs),
    }
    return materialize_selected_results(results, summary.iloc[0], best_run)


def _read_result_data_status(latest_market_date: str) -> dict:
    try:
        status = json.loads((OUTPUT_DIR / RESULT_DATA_STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if (
        isinstance(status, dict)
        and status.get("latest_market_date") == latest_market_date
        and status.get("schema_version") == RESULT_SCHEMA_VERSION
    ):
        return status
    return {}


def _valid_recommendations(frame: pd.DataFrame, as_of: str) -> bool:
    return set(RECOMMENDATION_COLUMNS).issubset(frame.columns) and (
        frame.empty or frame["as_of"].eq(as_of).all()
    )


def _read_confirmed_recommendations(
    confirmed_dates: tuple[pd.Timestamp, pd.Timestamp] | None,
    latest_recommendations: pd.DataFrame,
) -> pd.DataFrame | None:
    if confirmed_dates is None:
        return None
    as_of = confirmed_dates[0].date().isoformat()
    try:
        saved = pd.read_csv(OUTPUT_DIR / SIGNAL_RECOMMENDATIONS_FILE)
        if _valid_recommendations(saved, as_of):
            return saved
    except (OSError, ValueError):
        pass
    # Older saved results can still contain the exact pending signal.
    if not latest_recommendations.empty and _valid_recommendations(latest_recommendations, as_of):
        return latest_recommendations.copy()
    return None


def load_existing_outputs() -> dict[str, object] | None:
    required = [
        OUTPUT_DIR / "backtest_summary.csv",
        OUTPUT_DIR / "top_n_summary.csv",
        OUTPUT_DIR / "equity_curves.csv",
        OUTPUT_DIR / "current_model_portfolio.csv",
        OUTPUT_DIR / "latest_recommendations.csv",
        OUTPUT_DIR / "monthly_portfolio_history.csv",
        OUTPUT_DIR / "trade_log.csv",
        OUTPUT_DIR / "rebalance_summary.csv",
    ]
    if not all(path.exists() for path in required):
        return None

    try:
        summary = ensure_rebalance_frequency_column(pd.read_csv(OUTPUT_DIR / "backtest_summary.csv"))
        top_n_summary = ensure_rebalance_frequency_column(pd.read_csv(OUTPUT_DIR / "top_n_summary.csv"))
        equity_curves = pd.read_csv(OUTPUT_DIR / "equity_curves.csv", index_col=0, parse_dates=True)
        current_holdings = pd.read_csv(OUTPUT_DIR / "current_model_portfolio.csv")
        latest_recommendations = pd.read_csv(OUTPUT_DIR / "latest_recommendations.csv")
        monthly_portfolio_history = ensure_rebalance_frequency_column(
            pd.read_csv(OUTPUT_DIR / "monthly_portfolio_history.csv")
        )
        trade_log = ensure_rebalance_frequency_column(pd.read_csv(OUTPUT_DIR / "trade_log.csv"))
        rebalance_summary = ensure_rebalance_frequency_column(pd.read_csv(OUTPUT_DIR / "rebalance_summary.csv"))
    except (OSError, ValueError):
        return None
    if summary.empty or "end_date" not in summary:
        return None
    best_row = summary.iloc[0]
    latest_market_date = str(best_row["end_date"])
    data_status = _read_result_data_status(latest_market_date)
    confirmed_dates = get_saved_confirmed_signal_dates(best_row, rebalance_summary)
    signal_recommendations = _read_confirmed_recommendations(confirmed_dates, latest_recommendations)
    requires_recalculation = (
        not data_status
        or not (OUTPUT_DIR / SIGNAL_RECOMMENDATIONS_FILE).exists()
        or (confirmed_dates is not None and signal_recommendations is None)
        or not _valid_recommendations(latest_recommendations, latest_market_date)
    )

    return {
        "requested_start": "",
        "requested_end": None,
        "rebalance_frequencies": sorted(summary["rebalance_frequency"].dropna().astype(str).unique().tolist())
        if "rebalance_frequency" in summary.columns
        else ["monthly"],
        "strategy_names": sorted(summary["strategy"].dropna().astype(str).unique().tolist())
        if "strategy" in summary.columns
        else [],
        "latest_market_date": latest_market_date,
        "price_warning": data_status.get("price_warning"),
        "refresh_notice": data_status.get("refresh_notice"),
        "universe_status": data_status.get("universe_status"),
        "recovered_quotes": data_status.get("recovered_quotes", 0),
        "requires_recalculation": requires_recalculation,
        "universe_size": None,
        "backtester": None,
        "runs": None,
        "summary": summary,
        "top_n_summary": top_n_summary,
        "best_row": best_row,
        "equity_curves": equity_curves,
        "current_holdings": current_holdings,
        "latest_recommendations": latest_recommendations,
        "signal_recommendations": signal_recommendations,
        "confirmed_signal_dates": confirmed_dates,
        "monthly_portfolio_history": monthly_portfolio_history,
        "trade_log": trade_log,
        "rebalance_summary": rebalance_summary,
    }


def _next_rebalance_dates(row: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if pd.notna(row.get("next_signal_date")) and pd.notna(row.get("next_effective_date")):
        return pd.Timestamp(row["next_signal_date"]), pd.Timestamp(row["next_effective_date"])
    return None


def get_saved_confirmed_signal_dates(
    row: pd.Series, rebalance_summary: pd.DataFrame
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    pending = _next_rebalance_dates(row)
    if pending is not None and pending[0] <= pd.Timestamp(row["end_date"]):
        return pending
    if not rebalance_summary.empty and {"signal_date", "effective_date"}.issubset(rebalance_summary.columns):
        last = rebalance_summary.iloc[-1]
        return pd.Timestamp(last["signal_date"]), pd.Timestamp(last["effective_date"])
    return None


def pct(value: float) -> str:
    return f"{value:.2%}"


def num(value: float) -> str:
    return f"{value:,.2f}"


def frequency_label(value: str) -> str:
    mapping = {
        "weekly": "주간",
        "monthly": "월간",
        "bimonthly": "격월",
        "quarterly": "분기",
        "semiannual": "반기",
        "annual": "연간",
    }
    return mapping.get(value, value)


def build_run_label(strategy: str, rebalance_frequency: str, top_n: int) -> str:
    return f"{strategy} | {frequency_label(rebalance_frequency)} | Top N {int(top_n)}"


def resolve_selected_run(results: dict[str, object], selection_label: str | None) -> tuple[pd.Series, object | None]:
    summary = results["summary"]
    runs = results.get("runs")
    if runs is None or results.get("backtester") is None:
        return summary.iloc[0], None

    for row in summary.itertuples(index=False):
        label = build_run_label(row.strategy, row.rebalance_frequency, row.top_n)
        if label == selection_label:
            selected_row = summary[
                (summary["strategy"] == row.strategy)
                & (summary["rebalance_frequency"] == row.rebalance_frequency)
                & (summary["top_n"] == row.top_n)
            ].iloc[0]
            selected_run = next(
                run
                for run in runs
                if run.strategy.name == row.strategy
                and run.rebalance_frequency == row.rebalance_frequency
                and run.top_n == row.top_n
            )
            return selected_row, selected_run
    return summary.iloc[0], results.get("best_run")


def materialize_selected_results(results: dict[str, object], selected_row: pd.Series, selected_run: object | None) -> dict[str, object]:
    if selected_run is None or results.get("backtester") is None:
        selected = results.copy()
        selected["selected_row"] = selected_row
        return selected

    backtester = results["backtester"]
    current_holdings = backtester.latest_holdings(selected_run)
    latest, confirmed_dates, signal = backtester.recommendation_snapshots(selected_run)

    selected = results.copy()
    selected["selected_row"] = selected_row
    selected["current_holdings"] = current_holdings
    selected["latest_recommendations"] = latest
    selected["confirmed_signal_dates"] = confirmed_dates
    selected["signal_recommendations"] = signal
    selected["monthly_portfolio_history"] = selected_run.portfolio_history
    selected["trade_log"] = selected_run.trade_log
    selected["rebalance_summary"] = selected_run.rebalance_summary
    return selected


def render_metric_strip(
    best_row: pd.Series,
    latest_market_date: str,
    universe_size: int | None,
    next_rebalance_dates: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    expected_market_date: pd.Timestamp | None = None,
) -> None:
    next_rebal_html = ""
    if next_rebalance_dates is not None:
        signal, execution = next_rebalance_dates
        actual_market_date = pd.Timestamp(latest_market_date)
        if actual_market_date >= signal:
            schedule_label = "📌 신호 확정 · 실행일 일봉 대기"
        elif expected_market_date is not None and signal <= expected_market_date:
            schedule_label = "⚠️ 신호일 경과 · 종가 데이터 갱신 필요"
        else:
            schedule_label = "📅 예정된 다음 리밸런싱"
        next_rebal_html = f"""
        <div style="
            font-size: 0.95rem;
            color: #0e6a75;
            font-weight: 600;
            margin-top: 0.55rem;
            background: rgba(18, 106, 117, 0.08);
            padding: 0.45rem 0.75rem;
            border-radius: 10px;
            display: inline-block;
            border: 1px solid rgba(18, 106, 117, 0.15);
        ">
            {schedule_label}: 신호일 <strong>{signal:%Y-%m-%d}</strong> ➔ 실행일 <strong>{execution:%Y-%m-%d}</strong> (미국 거래일)
        </div>
        """

    st.markdown(
        f"""
        <div style="
            background: rgba(255,255,255,0.86);
            border: 1px solid rgba(19,38,47,0.08);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 14px 30px rgba(19,38,47,0.06);
            margin-bottom: 0.8rem;
        ">
            <div style="font-size:0.9rem; color:#47606a; margin-bottom:0.35rem;">선택한 조합</div>
            <div style="font-size:1.25rem; font-weight:700; color:#13262f; word-break:break-word;">
                전략: {best_row["strategy"]}
            </div>
            <div style="font-size:1rem; color:#2f4a54; margin-top:0.35rem;">
                주기: {frequency_label(str(best_row["rebalance_frequency"]))} | Top N: {int(best_row["top_n"])}
            </div>
            <div style="font-size:0.92rem; color:#5d727a; margin-top:0.35rem; word-break:break-word;">
                설명: {best_row["description"]}
            </div>
            {next_rebal_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("총수익률", pct(float(best_row["total_return"])))
    col2.metric("CAGR", pct(float(best_row["cagr"])))
    col3.metric("최대낙폭", pct(float(best_row["max_drawdown"])))
    col4.metric("최종자산", num(float(best_row["final_equity"])))

    meta_parts = []
    if latest_market_date:
        meta_parts.append(f"최신 장 마감 데이터 기준일: {latest_market_date}")
    if universe_size is not None:
        meta_parts.append(f"유니버스 수: {universe_size}개 종목")
    if "total_contributions" in best_row and float(best_row["total_contributions"]) > 0:
        meta_parts.append(f"총 추가 납입: {num(float(best_row['total_contributions']))}")
    meta_parts.append(f"실제 성과 집계 구간: {best_row['start_date']} ~ {best_row['end_date']}")
    if pd.notna(best_row.get("rebalance_shift_days")):
        meta_parts.append(f"주기 마지막 거래일에서 {int(best_row['rebalance_shift_days'])}일 앞당김")
    meta_parts.append("신호일 종가로 종목과 비중을 결정")
    meta_parts.append("실행 시점: 다음 거래일 시가 (매도/매수 동시 집행)")
    st.caption(" | ".join(meta_parts))


def render_equity_chart(equity_curves: pd.DataFrame, summary: pd.DataFrame) -> None:
    top_labels = [
        f"{row.strategy}_{row.rebalance_frequency}_n{int(row.top_n)}"
        for row in summary.head(8).itertuples(index=False)
    ]
    selected_columns = [column for column in top_labels if column in equity_curves.columns]
    if "spy_buy_and_hold" in equity_curves.columns:
        selected_columns.append("spy_buy_and_hold")
    chart_df = equity_curves[selected_columns].reset_index()
    date_column = chart_df.columns[0]
    chart_df = chart_df.rename(columns={date_column: "date"})
    melted = chart_df.melt(id_vars="date", var_name="series", value_name="equity")
    fig = px.line(
        melted,
        x="date",
        y="equity",
        color="series",
        log_y=True,
        template="plotly_white",
    )
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True, key="plotly_equity_curve")


def render_holdings(current_holdings: pd.DataFrame) -> None:
    stocks = current_holdings[current_holdings["ticker"] != "CASH"].copy()
    if stocks.empty:
        st.info("현재 보유 종목이 없습니다.")
        return
    fig = px.bar(
        stocks.sort_values("market_value", ascending=False),
        x="ticker",
        y="market_value",
        color="weight",
        color_continuous_scale="Tealgrn",
        template="plotly_white",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True, key="plotly_holdings_bar")

    display = stocks[["ticker", "shares", "latest_price", "market_value", "weight"]].copy()
    display.columns = ["종목", "보유주수", "최신종가", "평가금액", "비중"]
    display["최신종가"] = display["최신종가"].map(lambda x: f"{x:,.2f}")
    display["평가금액"] = display["평가금액"].map(num)
    display["비중"] = display["비중"].map(pct)
    st.dataframe(display, use_container_width=True, hide_index=True)

    cash_row = current_holdings[current_holdings["ticker"] == "CASH"]
    if not cash_row.empty:
        row = cash_row.iloc[0]
        st.caption(f"남은 현금: {num(float(row['market_value']))} ({pct(float(row['weight']))})")


def render_rebalance_explorer(
    monthly_portfolio_history: pd.DataFrame,
    trade_log: pd.DataFrame,
    rebalance_summary: pd.DataFrame,
    key_suffix: str = "",
) -> None:
    if rebalance_summary.empty:
        st.info("리밸런싱 내역이 없습니다.")
        return

    choices = (
        rebalance_summary[["rebalance_no", "effective_date", "signal_date"]]
        .assign(label=lambda df: df["rebalance_no"].astype(str) + " | " + df["effective_date"])
    )
    selected_label = st.selectbox(
        "리밸런싱 회차",
        choices["label"].tolist(),
        index=len(choices) - 1,
        key=f"rebalance_no_selectbox_{key_suffix}",
    )
    selected_no = int(choices.loc[choices["label"] == selected_label, "rebalance_no"].iloc[0])

    summary_row = rebalance_summary[rebalance_summary["rebalance_no"] == selected_no].iloc[0]
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("실행일", str(summary_row["effective_date"]))
    
    prev_no = selected_no - 1
    prev_rows = rebalance_summary[rebalance_summary["rebalance_no"] == prev_no]
    if not prev_rows.empty:
        val_before = float(prev_rows.iloc[0]["portfolio_value_after"])
    else:
        val_before = float(summary_row["portfolio_value_before_contribution"])
        
    col2.metric("이전 회차 자산", num(val_before))
    
    contribution = float(summary_row["cash_contribution"]) if "cash_contribution" in summary_row.index else 0.0
    col3.metric("추가 납입금", num(contribution))
    
    val_after = float(summary_row["portfolio_value_after"])
    net_profit = val_after - val_before - contribution
    net_pct = net_profit / (val_before + contribution) if (val_before + contribution) > 0 else 0.0
    
    col4.metric(
        "이번 회차 자산",
        num(val_after),
        delta=f"{net_profit:+,.2f} ({net_pct:+.2%}) (순수익)"
    )
    col5.metric("수수료", num(float(summary_row["fees"])))
    
    tax_val = float(summary_row["tax"]) if "tax" in summary_row.index else 0.0
    col6.metric(
        "양도소득세",
        num(tax_val),
        delta=f"-{num(tax_val)}" if tax_val > 0 else None,
        delta_color="inverse"
    )
    st.caption("신호 기준일 종가로 어떤 종목을 교체할지 계산한 뒤, 실제 매매(기존 종목 매도 및 신규 종목 매수)는 그다음 영업일(실행일) 시가에 동시에 체결됩니다. (회전율: " + pct(float(summary_row["turnover"])) + ")")

    portfolio = monthly_portfolio_history[monthly_portfolio_history["rebalance_no"] == selected_no].copy()
    trades = trade_log[trade_log["rebalance_no"] == selected_no].copy()
    if "execution_price" not in portfolio.columns:
        portfolio["execution_price"] = pd.NA

    left, right = st.columns([1.1, 1.1])
    with left:
        display_portfolio = portfolio.copy()
        display_portfolio["price"] = display_portfolio["price"].map(lambda x: f"{x:,.2f}")
        display_portfolio["execution_price"] = display_portfolio["execution_price"].map(
            lambda x: "" if pd.isna(x) else f"{float(x):,.2f}"
        )
        display_portfolio["market_value"] = display_portfolio["market_value"].map(num)
        display_portfolio["weight"] = display_portfolio["weight"].map(pct)
        display_portfolio["target_weight"] = display_portfolio["target_weight"].map(
            lambda x: "" if pd.isna(x) else pct(float(x))
        )
        display_portfolio = display_portfolio.rename(
            columns={
                "ticker": "종목",
                "shares": "보유주수",
                "execution_price": "실행시가",
                "price": "당일종가",
                "market_value": "평가금액",
                "weight": "실제비중",
                "target_weight": "목표비중",
                "rank_on_signal": "신호순위",
            }
        )
        st.dataframe(
            display_portfolio[
                ["종목", "보유주수", "실행시가", "당일종가", "평가금액", "실제비중", "목표비중", "신호순위"]
            ],
            use_container_width=True,
            hide_index=True,
        )
    with right:
        if trades.empty:
            st.info("이 회차에는 거래가 없습니다.")
        else:
            display_trades = trades.copy()
            if "purchase_price" not in display_trades.columns:
                display_trades["purchase_price"] = float("nan")
            if "realized_pnl" not in display_trades.columns:
                display_trades["realized_pnl"] = float("nan")
            if "realized_pnl_pct" not in display_trades.columns:
                display_trades["realized_pnl_pct"] = float("nan")

            display_trades["purchase_price"] = display_trades["purchase_price"].map(
                lambda x: "" if pd.isna(x) else f"{float(x):,.2f}"
            )
            display_trades["realized_pnl"] = display_trades["realized_pnl"].map(
                lambda x: "" if pd.isna(x) else f"{float(x):+,.2f}"
            )
            display_trades["realized_pnl_pct"] = display_trades["realized_pnl_pct"].map(
                lambda x: "" if pd.isna(x) else f"{float(x):+.2%}"
            )

            display_trades["price"] = display_trades["price"].map(lambda x: f"{x:,.2f}")
            display_trades["notional"] = display_trades["notional"].map(num)
            display_trades["fee"] = display_trades["fee"].map(num)
            display_trades = display_trades.rename(
                columns={
                    "action": "구분",
                    "ticker": "종목",
                    "shares": "주수",
                    "price": "체결시가",
                    "purchase_price": "매수단가",
                    "notional": "거래금액",
                    "realized_pnl": "실현손익",
                    "realized_pnl_pct": "수익률",
                    "fee": "수수료",
                    "pre_shares": "이전보유",
                    "post_shares": "변경후보유",
                    "rank_on_signal": "신호순위",
                }
            )

            def style_pnl(val):
                if pd.isna(val) or val == "":
                    return ""
                try:
                    val_str = str(val).replace(",", "").replace("+", "").replace("%", "")
                    val_float = float(val_str)
                    if val_float > 0:
                        return "color: #d93838; font-weight: bold;"  # 빨간색
                    elif val_float < 0:
                        return "color: #1c62b9; font-weight: bold;"  # 파란색
                except ValueError:
                    pass
                return ""

            styled_trades = display_trades[
                ["구분", "종목", "주수", "체결시가", "매수단가", "거래금액", "실현손익", "수익률", "수수료"]
            ].style.map(style_pnl, subset=["실현손익", "수익률"])

            st.dataframe(
                styled_trades,
                use_container_width=True,
                hide_index=True,
            )


def render_recommendations(
    latest_recommendations: pd.DataFrame,
    as_of: str | None = None,
    confirmed: bool = False,
) -> None:
    recommendations = latest_recommendations
    if as_of is None and "as_of" in recommendations.columns and not recommendations.empty:
        as_of = str(recommendations["as_of"].iloc[0])
    if as_of:
        st.caption(
            f"기준일: {as_of} 미국 장 마감 종가. "
            + ("예정된 신호일에 확정된 종목과 목표 비중입니다." if confirmed else
               "최신 종가 기준 예상 순위이며 실제 리밸런싱 신호일의 선정 결과와 다를 수 있습니다.")
        )
    if recommendations.empty:
        st.info("해당 기준일의 전략 조건을 만족하는 종목이 없습니다. "
                "전략의 현금 보유 조건 또는 지표 계산에 필요한 과거 데이터 기간을 확인하세요.")
        return
    columns = ["ticker", "score", "latest_price", "ret_1m", "ret_3m", "ret_6m", "ret_12m", "selected"]
    if not set(columns).issubset(recommendations.columns):
        st.info("이전 저장 결과의 추천 항목이 부족합니다. 백테스트를 다시 실행하세요.")
        return
    display = recommendations[columns].copy()
    if "target_weight" in recommendations:
        display["target_weight"] = recommendations["target_weight"].map(pct)
    display["score"] = display["score"].map(lambda x: f"{x:,.4f}")
    display["latest_price"] = display["latest_price"].map(lambda x: f"{x:,.2f}")
    for column in ["ret_1m", "ret_3m", "ret_6m", "ret_12m"]:
        display[column] = display[column].map(pct)
    display = display.rename(
        columns={
            "ticker": "종목",
            "score": "점수",
            "latest_price": "기준종가",
            "ret_1m": "1개월",
            "ret_3m": "3개월",
            "ret_6m": "6개월",
            "ret_12m": "12개월",
            "selected": "현재선정",
            "target_weight": "목표비중",
        }
    )
    st.dataframe(display, use_container_width=True, hide_index=True)


def build_signal_target_holdings(latest_recommendations: pd.DataFrame, top_n: int) -> pd.DataFrame:
    recommendations = latest_recommendations
    required = {"ticker", "latest_price", "target_weight", "selected"}
    if recommendations.empty or not required.issubset(recommendations.columns):
        return pd.DataFrame(columns=["ticker", "weight", "latest_price", "market_value"])
    selected = recommendations.loc[recommendations["selected"] & (recommendations["target_weight"] > 0)].head(top_n).copy()
    selected = selected.dropna(subset=["ticker", "latest_price"])
    selected["weight"] = selected["target_weight"]
    selected["market_value"] = selected["latest_price"]
    base = selected[["ticker", "weight", "latest_price", "market_value"]].reset_index(drop=True)
    cash_row = pd.DataFrame([{"ticker": "CASH", "weight": 0.0, "latest_price": 1.0, "market_value": 0.0}])
    return pd.concat([base, cash_row], ignore_index=True)


def render_buy_plan_section(
    holdings_frame: pd.DataFrame,
    budget: float,
    title: str,
    caption: str,
    key_suffix: str,
) -> None:
    st.markdown(f"**{title}**")
    st.caption(caption)
    plan, cash_left = build_purchase_plan(current_holdings=holdings_frame, budget=budget)

    if plan.empty:
        st.info(f"매수 대상 종목이 없거나 예산이 0입니다. 남는 현금: {num(cash_left)}")
        return

    invested = float(plan["actual_value"].sum())
    col1, col2, col3 = st.columns(3)
    col1.metric("예산", num(budget))
    col2.metric("투입금액", num(invested))
    col3.metric("남는현금", num(cash_left))

    fig = px.bar(
        plan,
        x="ticker",
        y="actual_value",
        color="actual_weight",
        color_continuous_scale="YlGnBu",
        template="plotly_white",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True, key=f"plotly_rebalance_plan_bar_{key_suffix}")

    display = plan.copy()
    for column in ["target_weight", "actual_weight", "weight_gap"]:
        display[column] = display[column].map(pct)
    for column in ["latest_price", "target_value", "actual_value"]:
        display[column] = display[column].map(num)
    display = display.rename(
        columns={
            "ticker": "종목",
            "target_weight": "목표비중",
            "latest_price": "기준가격",
            "target_value": "목표금액",
            "shares_to_buy": "매수주수",
            "actual_value": "실제금액",
            "actual_weight": "실제비중",
            "weight_gap": "비중오차",
        }
    )
    st.dataframe(
        display[
            ["종목", "목표비중", "기준가격", "목표금액", "매수주수", "실제금액", "실제비중", "비중오차"]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.caption("소수점 주식은 허용하지 않으므로 정수 주수로만 계산합니다. 남는 현금은 깔끔하게 배분되지 않은 금액입니다.")





def render_recommendation_tab(
    results: dict[str, object],
    selected_row: pd.Series,
    next_dates: tuple[pd.Timestamp, pd.Timestamp] | None,
    expected_market_date: pd.Timestamp,
    stale_prices: bool,
) -> None:
    latest_date = str(results["latest_market_date"])
    latest_recommendations = results["latest_recommendations"]
    confirmed_dates = results.get("confirmed_signal_dates")
    confirmed_recommendations = results.get("signal_recommendations")
    awaiting_signal = (
        next_dates is not None
        and pd.Timestamp(latest_date) < next_dates[0] <= expected_market_date
    )
    if awaiting_signal:
        st.warning(f"{next_dates[0]:%Y-%m-%d} 신호일은 지났지만 해당일 종가가 아직 확보되지 않았습니다. "
                   "이전 순위를 이번 확정 신호로 표시하지 않습니다.")

    options = ["최신 종가 기준 예상"]
    if confirmed_dates is not None and confirmed_recommendations is not None and not awaiting_signal:
        options.insert(0, "최근 확정 리밸런싱 신호")
    basis = st.radio("추천 기준", options, horizontal=True, key="recommendation_basis")
    confirmed = basis == "최근 확정 리밸런싱 신호"
    recommendations = confirmed_recommendations if confirmed else latest_recommendations
    signal_as_of = confirmed_dates[0].date().isoformat() if confirmed else latest_date
    if confirmed:
        execution = confirmed_dates[1]
        status = (
            "실행일 일봉 반영 전이므로 모델 매매 로그는 아직 이전 체결까지 표시됩니다."
            if execution > pd.Timestamp(latest_date)
            else "실행일 이후에도 이 신호일의 종목과 비중을 그대로 확인할 수 있습니다."
        )
        st.caption(f"확정 신호일: {signal_as_of} · 예정 체결일: {execution:%Y-%m-%d} 미국 장 시가. {status}")
    elif confirmed_dates is not None and confirmed_recommendations is None and not awaiting_signal:
        st.caption("이전 저장 결과에는 신호일별 확정 순위가 없습니다. 백테스트를 새로 실행하면 확인할 수 있습니다.")

    left, right = st.columns([1.1, 1.0])
    with left:
        st.subheader("확정 신호 종목" if confirmed else "최신 종가 기준 예상 추천")
        render_recommendations(recommendations, as_of=signal_as_of, confirmed=confirmed)
    with right:
        st.subheader("매수 계획")
        if stale_prices or results.get("requires_recalculation"):
            st.info("최신 장 마감 가격을 확보하기 전에는 현재 매수 계획을 표시하지 않습니다.")
            return
        budget = st.number_input("현재 보유 금액", min_value=0.0, value=10_000.0, step=1000.0)
        rebalance_summary = results["rebalance_summary"]
        last_trade_date = (
            str(rebalance_summary["effective_date"].iloc[-1])
            if not rebalance_summary.empty and "effective_date" in rebalance_summary.columns
            else "N/A"
        )
        render_buy_plan_section(
            holdings_frame=results["current_holdings"],
            budget=budget,
            title="마지막 실제 체결 포트폴리오 기준",
            caption=f"마지막 실행일은 {last_trade_date} 입니다. 실제로 마지막 리밸런싱이 체결된 포트폴리오를 기준으로 계산합니다.",
            key_suffix="actual",
        )
        if "target_weight" not in recommendations:
            st.info("이전 결과에는 전략의 목표 비중이 없습니다. 백테스트를 다시 실행하면 추천 매수 계획을 계산합니다.")
            return
        signal_holdings = build_signal_target_holdings(recommendations, top_n=int(selected_row["top_n"]))
        render_buy_plan_section(
            holdings_frame=signal_holdings,
            budget=budget,
            title="확정 신호 기준 전략 매수 계획" if confirmed else "최신 종가 기준 예상 매수 계획",
            caption=(
                f"기준일: {signal_as_of} 종가 및 전략 목표 비중. "
                + ("실제 매매는 다음 거래일 시가이므로 실제 주수와 가격은 달라질 수 있습니다."
                   if confirmed else "다음 예정 신호일에는 선정 종목과 비중이 달라질 수 있습니다.")
            ),
            key_suffix="recommended",
        )


def render_downloads(results: dict[str, object]) -> None:
    st.subheader("파일 내려받기")
    st.caption("전체 결과와 Top N 요약은 모든 조합을 포함합니다. 포트폴리오·추천·거래 내역은 화면에서 선택한 조합 기준입니다.")
    download_specs = [
        ("backtest_summary.csv", "summary", "전체 결과 CSV"),
        ("top_n_summary.csv", "top_n_summary", "Top N 요약 CSV"),
        ("current_model_portfolio.csv", "current_holdings", "현재 포트폴리오 CSV"),
        ("latest_recommendations.csv", "latest_recommendations", "최신 추천 CSV"),
        ("monthly_portfolio_history.csv", "monthly_portfolio_history", "월별 포트폴리오 CSV"),
        ("trade_log.csv", "trade_log", "매매 로그 CSV"),
        ("rebalance_summary.csv", "rebalance_summary", "리밸런싱 요약 CSV"),
    ]
    cols = st.columns(3)
    for index, (filename, result_key, label) in enumerate(download_specs):
        with cols[index % 3]:
            st.download_button(
                label=label,
                data=results[result_key].to_csv(index=False).encode("utf-8-sig"),
                file_name=filename,
                mime="text/csv",
                use_container_width=True,
            )


def needs_price_update(results: dict[str, object] | None, expected: pd.Timestamp) -> bool:
    latest = pd.to_datetime(results.get("latest_market_date"), errors="coerce") if results is not None else pd.NaT
    return pd.isna(latest) or latest < expected


def render_price_status(results: dict[str, object], expected: pd.Timestamp) -> bool:
    stale = needs_price_update(results, expected)
    if stale:
        st.warning(
            f"가격/결과 갱신 필요 · 마지막 유효 데이터: {results.get('latest_market_date', '')} / "
            f"필요한 장 마감 기준일: {expected:%Y-%m-%d}. "
            "현재 결과는 과거 참고용입니다. 왼쪽의 백테스트 실행으로 갱신하세요."
        )
    elif results.get("requires_recalculation"):
        st.warning("현재는 가격 유효성 검사가 추가되기 전에 저장한 결과입니다. "
                   "백테스트를 다시 실행해 장 마감 데이터와 신호를 확인하세요.")
    warning = results.get("price_warning")
    notice = results.get("refresh_notice")
    # Compatibility with an already loaded/saved result from the old status
    # format: a standalone failed re-download message did not mean the cached
    # prices were stale. Additional coverage warnings still remain warnings.
    if (
        isinstance(warning, str) and not stale and not results.get("requires_recalculation")
        and warning.startswith("가격 데이터 갱신 실패 (")
        and warning.endswith("기존 캐시를 사용합니다.")
    ):
        notice = (
            f"요청 기준일({expected:%Y-%m-%d})까지 유효한 데이터가 확보되어 계산은 정상입니다. 추가 조회 안내: {warning}"
        )
        warning = None
    if warning:
        st.warning(warning)
    if notice:
        st.info(notice)
    if results.get("recovered_quotes"):
        st.caption(f"일봉 종가가 누락된 {results['recovered_quotes']}개 종목은 "
                   "Yahoo Finance의 해당 정규장 마감 시각 시세로 보완했습니다.")
    universe_status = results.get("universe_status")
    if isinstance(universe_status, dict) and universe_status:
        verified_at = universe_status.get("verified_at") or "마지막 온라인 확인 시각 기록 없음"
        st.caption(
            f"S&P 500 목록 · {universe_status.get('count')}개 종목 · "
            f"출처: {'Wikipedia' if universe_status.get('source') == 'wikipedia' else '저장된 목록'} · 확인: {verified_at}"
        )
        if universe_status.get("warning"):
            st.warning(universe_status["warning"])
    return stale


def _consume_force_refresh() -> None:
    # A force refresh is a one-time request, not a setting to re-download all
    # ten years of prices each time the user changes a backtest parameter.
    st.session_state["force_refresh_once"] = bool(st.session_state.get("force_price_refresh", False))
    st.session_state["force_price_refresh"] = False


def render_rebalance_lab() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(247, 201, 72, 0.20), transparent 28%),
                radial-gradient(circle at top right, rgba(18, 106, 117, 0.18), transparent 24%),
                linear-gradient(180deg, #f6f1e7 0%, #edf3ef 100%);
            color: #13262f;
        }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.82);
            border: 1px solid rgba(19,38,47,0.08);
            border-radius: 18px;
            padding: 0.8rem 1rem;
            box-shadow: 0 14px 30px rgba(19,38,47,0.06);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("월별 리밸런싱 연구실")
    st.caption(
        "여러 리밸런싱 전략과 주기를 백테스트하고, 현재 추천 종목과 실제 매매 로그, 예산별 매수 계획까지 한 화면에서 확인합니다."
    )

    today = pd.Timestamp.now(tz="Asia/Seoul").date()
    with st.sidebar:
        st.subheader("실행 설정")
        start_value, end_value = render_backtest_period(today)
        expected_market_date = latest_completed_session(end_value)
        st.caption(f"미국 증시의 완료된 장 마감 기준일: {expected_market_date:%Y-%m-%d}")
        top_n_text = st.text_input(
            "Top N 목록",
            value="5",
            help="1 이상의 정수를 입력하세요. 여러 값을 비교하려면 쉼표로 구분하세요(예: 5, 10, 15, 20, 25, 30). "
                 "각 리밸런싱에서 조건을 충족한 종목 중 상위 N개까지 선정합니다.",
        )
        frequency_text = st.text_input(
            "리밸런싱 주기 목록",
            value="quarterly",
            help="입력 가능: weekly, monthly, bimonthly, quarterly, semiannual, annual",
        )
        strategy_names = selected_strategy_names_from_checkboxes()
        initial_capital = st.number_input("초기 자본", min_value=10000.0, value=10_000.0, step=10000.0)
        rebalance_contribution = st.number_input(
            "리밸런싱마다 추가 납입금",
            min_value=0.0,
            value=0.0,
            step=10000.0,
            help="각 리밸런싱 체결 직전에 현금으로 추가 투입되는 금액입니다.",
        )
        transaction_cost_bps = st.number_input("거래 비용 bps", min_value=0.0, value=7.0, step=1.0)
        allocation_override = st.selectbox(
            "자산 배분 방식 (일괄 변경)",
            options=[None, "equal_weight", "inverse_volatility", "risk_parity", "mean_variance"],
            format_func=lambda x: {
                None: "전략 기본값 적용",
                "equal_weight": "동일 비중 (Equal)",
                "inverse_volatility": "역변동성 비중 (Inverse Vol)",
                "risk_parity": "리스크 패리티 (Risk Parity)",
                "mean_variance": "평균-분산 최적화 (MVO)"
            }.get(x, str(x)),
            help="백테스트할 모든 전략의 자산 배분 방식을 일괄적으로 오버라이드합니다."
        )

        with st.expander("커스텀 하이브리드 빌더"):
            st.caption("여러 팩터의 비중을 믹스하여 '하이브리드 전략'을 백테스트에 포함합니다.")
            hybrid_weights = {}
            factors = {
                "momentum_3m": "3개월 모멘텀",
                "momentum_6m": "6개월 모멘텀",
                "momentum_12m": "12개월 모멘텀",
                "risk_adjusted_momentum": "위험조정 모멘텀",
                "breakout_52w": "52주 신고가 근접도",
                "low_vol_momentum": "저변동성 모멘텀"
            }
            for name, label in factors.items():
                w = st.slider(f"{label} 비중", min_value=0.0, max_value=1.0, value=0.0, step=0.1, key=f"hybrid_w_{name}")
                if w > 0:
                    hybrid_weights[name] = w

        rebalance_shift_days = st.slider(
            "리밸런싱 일수 앞당김 (시프트 데이)",
            min_value=0,
            max_value=30,
            value=30,
            help="주기의 마지막 뉴욕증시 거래일에서 달력 기준으로 앞당길 일수입니다. 휴장일이면 직전 거래일을 신호일로 사용합니다.",
        )
        st.checkbox(
            "가격 캐시 강제 새로고침", value=False, key="force_price_refresh",
            help="다음 실행에 한 번만 적용합니다. 구성 종목 목록과 가격을 다시 조회하며, 평소에는 체크하지 않아도 됩니다.",
        )
        run_clicked = st.button(
            "백테스트 실행", use_container_width=True, type="primary",
            key="run_backtest_button", on_click=_consume_force_refresh,
        )
        force_refresh = bool(st.session_state.pop("force_refresh_once", False)) and run_clicked
        load_clicked = st.button("기존 결과 불러오기", use_container_width=True)
        st.caption("종료일이 오늘이면 오래된 결과를 현재 실행 설정으로 최신 장 마감 기준까지 자동 갱신합니다. "
                   "갱신 실패 시 백테스트 실행 버튼으로 다시 시도할 수 있습니다.")

    if "results" not in st.session_state:
        existing = load_existing_outputs()
        if existing is not None:
            st.session_state["results"] = existing

    # Only attempt one automatic refresh per completed market date, so a failed
    # download does not repeat on every tab, budget or strategy widget change.
    # Explicitly loaded snapshots and historical backtests remain historical.
    refresh_key = expected_market_date.date().isoformat()
    automatic_refresh = (
        not run_clicked and not load_clicked and end_value == today
        and st.session_state.get("results_live", True)
        and (needs_price_update(st.session_state.get("results"), expected_market_date)
             or st.session_state.get("results", {}).get("requires_recalculation", False))
        and st.session_state.get("price_refresh_attempted") != refresh_key
    )
    if run_clicked or automatic_refresh:
        if run_clicked and "selected_combination_label" in st.session_state:
            del st.session_state["selected_combination_label"]
        st.session_state["price_refresh_attempted"] = refresh_key
        if automatic_refresh:
            st.info(f"{refresh_key} 미국 장 마감 기준으로 오래된 결과를 자동 갱신합니다.")
        try:
            top_n_values = parse_top_n_text(top_n_text)
            rebalance_frequencies = parse_frequency_text(frequency_text)
            if hybrid_weights:
                if "hybrid_strategy" not in strategy_names:
                    strategy_names.append("hybrid_strategy")
            with st.spinner("백테스트를 실행 중입니다. 조합이 많으면 몇 분 정도 걸릴 수 있습니다."):
                st.session_state["results"] = run_backtest(
                    start=start_value.isoformat(),
                    end=end_value.isoformat(),
                    top_n_values=top_n_values,
                    rebalance_frequencies=rebalance_frequencies,
                    strategy_names=strategy_names,
                    initial_capital=initial_capital,
                    rebalance_contribution=rebalance_contribution,
                    transaction_cost_bps=transaction_cost_bps,
                    force_refresh=force_refresh,
                    rebalance_shift_days=rebalance_shift_days,
                    allocation_override=allocation_override,
                    hybrid_weights=hybrid_weights,
                )
            st.session_state["results_live"] = end_value == today
            if needs_price_update(st.session_state["results"], expected_market_date):
                st.warning("백테스트는 계산되었으나 최신 장 마감 데이터 갱신이 완료되지 않았습니다.")
            else:
                st.success("백테스트가 완료되었습니다.")
        except Exception as exc:
            st.error(f"백테스트 실행 중 오류가 발생했습니다: {exc}")

    if load_clicked:
        if "selected_combination_label" in st.session_state:
            del st.session_state["selected_combination_label"]
        existing = load_existing_outputs()
        if existing is None:
            st.warning("저장된 결과가 없습니다. 먼저 백테스트를 실행하세요.")
        else:
            st.session_state["results"] = existing
            st.session_state["results_live"] = False
            st.success("저장된 결과를 불러왔습니다.")

    results = st.session_state.get("results")
    if results is None:
        st.info("왼쪽에서 조건을 설정한 뒤 `백테스트 실행` 또는 `기존 결과 불러오기`를 선택하세요.")
        return

    results["summary"] = ensure_rebalance_frequency_column(results["summary"])
    results["top_n_summary"] = ensure_rebalance_frequency_column(results["top_n_summary"])
    results["trade_log"] = ensure_rebalance_frequency_column(results["trade_log"])
    results["monthly_portfolio_history"] = ensure_rebalance_frequency_column(results["monthly_portfolio_history"])
    results["rebalance_summary"] = ensure_rebalance_frequency_column(results["rebalance_summary"])
    if "rebalance_frequencies" not in results or not results["rebalance_frequencies"]:
        results["rebalance_frequencies"] = sorted(results["summary"]["rebalance_frequency"].unique().tolist())
    results["best_row"] = results["summary"].iloc[0]
    best_row = results["best_row"]

    runs = results.get("runs")
    if runs is not None and results.get("backtester") is not None:
        labels = [
            build_run_label(row.strategy, row.rebalance_frequency, row.top_n)
            for row in results["summary"].itertuples(index=False)
        ]
        default_label = build_run_label(best_row["strategy"], best_row["rebalance_frequency"], best_row["top_n"])
        if "selected_combination_label" not in st.session_state or st.session_state["selected_combination_label"] not in labels:
            st.session_state["selected_combination_label"] = default_label

        try:
            default_idx = labels.index(st.session_state["selected_combination_label"])
        except ValueError:
            default_idx = 0

        selected_label = st.selectbox(
            "보고 싶은 조합 선택",
            labels,
            index=default_idx,
            key="selected_combination_label_widget",
        )
        st.session_state["selected_combination_label"] = selected_label
        selected_row, selected_run = resolve_selected_run(results, selected_label)
        view_results = materialize_selected_results(results, selected_row, selected_run)
        st.caption("선택한 조합 기준으로 아래 포트폴리오, 추천, 리밸런싱 로그가 갱신됩니다.")
    else:
        selected_row, selected_run = best_row, None
        view_results = materialize_selected_results(results, selected_row, selected_run)
        if "target_weight" not in view_results["latest_recommendations"]:
            st.warning("이 결과는 이전 계산 방식으로 저장되었습니다. 수정된 성과와 목표 비중은 백테스트를 다시 실행하면 표시됩니다.")
        st.info("현재는 저장된 결과만 불러온 상태라 최고 조합 기준만 볼 수 있습니다. 조합 선택은 앱에서 백테스트를 새로 실행하면 사용할 수 있습니다.")

    latest_mkt_date_str = str(view_results.get("latest_market_date", ""))
    # A deliberately chosen past end date is not a stale live result.
    display_end = view_results.get("requested_end") if not st.session_state.get("results_live", True) else None
    display_expected = latest_completed_session(display_end)
    stale_prices = render_price_status(view_results, display_expected)
    next_rebal_dates = _next_rebalance_dates(selected_row)
    if next_rebal_dates is None:
        if view_results.get("backtester") is not None:
            next_rebal_dates = view_results["backtester"].get_next_scheduled_rebalance()
        else:
            st.caption("이전 결과에는 실행 당시의 다음 일정이 저장되어 있지 않습니다. 백테스트를 실행하면 예정일이 표시됩니다.")

    render_metric_strip(
        selected_row,
        latest_mkt_date_str,
        view_results.get("universe_size"),
        next_rebal_dates,
        display_expected,
    )
    st.caption(
        "비교한 주기: " + ", ".join(frequency_label(value) for value in results.get("rebalance_frequencies", ["monthly"]))
    )
    if results.get("strategy_names"):
        st.caption("비교한 전략: " + ", ".join(results["strategy_names"]))

    active_tab = st.radio(
        "연구실 보기",
        options=["개요", "추천 및 매수 계획", "리밸런싱 로그", "전체 결과"],
        horizontal=True,
        key="main_rebalance_active_tab",
        label_visibility="collapsed",
    )

    if active_tab == "개요":
        left, right = st.columns([1.35, 1.0])
        with left:
            st.subheader("누적 수익 곡선")
            render_equity_chart(results["equity_curves"], results["summary"])
        with right:
            st.subheader("주기별 / Top N별 최고 결과")
            top_n_summary = results["top_n_summary"].copy()
            display = top_n_summary[["rebalance_frequency", "top_n", "strategy", "total_return", "cagr", "max_drawdown"]].copy()
            display["rebalance_frequency"] = display["rebalance_frequency"].map(frequency_label)
            display["total_return"] = display["total_return"].map(pct)
            display["cagr"] = display["cagr"].map(pct)
            display["max_drawdown"] = display["max_drawdown"].map(pct)
            display.columns = ["주기", "Top N", "전략", "총수익률", "CAGR", "최대낙폭"]
            st.dataframe(display, use_container_width=True, hide_index=True)

        st.subheader("현재 모델 포트폴리오")
        render_holdings(view_results["current_holdings"])

    elif active_tab == "추천 및 매수 계획":
        render_recommendation_tab(view_results, selected_row, next_rebal_dates, display_expected, stale_prices)

    elif active_tab == "리밸런싱 로그":
        st.subheader("리밸런싱 실행 내역")
        render_rebalance_explorer(
            view_results["monthly_portfolio_history"],
            view_results["trade_log"],
            view_results["rebalance_summary"],
            key_suffix=f"{selected_row['strategy']}_{selected_row['rebalance_frequency']}_{selected_row['top_n']}",
        )

    elif active_tab == "전체 결과":
        st.subheader("전체 전략 결과")
        summary_table = results["summary"].copy()
        summary_table["rebalance_frequency"] = summary_table["rebalance_frequency"].map(frequency_label)
        for column in ["total_return", "cagr", "annual_volatility", "max_drawdown", "avg_monthly_turnover"]:
            if column in summary_table.columns:
                summary_table[column] = summary_table[column].map(pct)
        if "sharpe" in summary_table.columns:
            summary_table["sharpe"] = summary_table["sharpe"].map(lambda x: f"{x:,.2f}")
        summary_table["initial_capital"] = summary_table["initial_capital"].map(num)
        if "total_contributions" in summary_table.columns:
            summary_table["total_contributions"] = summary_table["total_contributions"].map(num)
        if "total_invested_capital" in summary_table.columns:
            summary_table["total_invested_capital"] = summary_table["total_invested_capital"].map(num)
        summary_table["final_equity"] = summary_table["final_equity"].map(num)
        summary_table = summary_table.rename(
            columns={
                "strategy": "전략",
                "description": "설명",
                "rebalance_frequency": "주기",
                "top_n": "Top N",
                "start_date": "시작일",
                "end_date": "종료일",
                "initial_capital": "초기자본",
                "total_contributions": "총추가납입",
                "total_invested_capital": "총투입원금",
                "final_equity": "최종자산",
                "total_return": "총수익률",
                "cagr": "CAGR",
                "annual_volatility": "연변동성",
                "sharpe": "샤프",
                "max_drawdown": "최대낙폭",
                "avg_monthly_turnover": "평균회전율",
                "rebalance_count": "리밸런싱횟수",
                "rebalance_shift_days": "앞당김 일수",
                "next_signal_date": "다음 신호일",
                "next_effective_date": "다음 실행일",
            }
        )
        st.dataframe(summary_table, use_container_width=True, hide_index=True)
        render_downloads(view_results)


def main() -> None:
    st.set_page_config(page_title="퀀트 투자 연구소", page_icon="📈", layout="wide")
    page = st.navigation(
        [
            st.Page(render_rebalance_lab, title="리밸런싱 연구실", default=True),
            st.Page(lambda: render_asset_comparison(CACHE_DIR / "price_history.parquet"),
                    title="종목 비교", url_path="compare"),
            st.Page(render_contribution_simulator, title="적립식 시뮬레이터", url_path="simulator"),
        ],
        position="top",
    )
    page.run()


if __name__ == "__main__":
    main()
