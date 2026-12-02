import numpy as np
import pandas as pd
import pytest

import app
from rebalance_lab import data
from rebalance_lab.backtest import MonthlyBacktester, save_result_artifacts
from rebalance_lab.schedule import latest_completed_session, session_close_time
from rebalance_lab.strategies import Strategy


SIGNAL = pd.Timestamp("2026-12-01")
EXECUTION = pd.Timestamp("2026-12-02")


def test_completed_market_session_uses_actual_close_and_holidays():
    assert latest_completed_session(now=pd.Timestamp("2026-12-02 10:30", tz="Asia/Seoul")) == SIGNAL
    assert latest_completed_session(now=pd.Timestamp("2026-12-01 15:59", tz="America/New_York")) == pd.Timestamp("2026-11-30")
    assert latest_completed_session(now=pd.Timestamp("2026-11-27 12:59", tz="America/New_York")) == pd.Timestamp("2026-11-25")
    assert latest_completed_session(now=pd.Timestamp("2026-11-27 13:01", tz="America/New_York")) == pd.Timestamp("2026-11-27")
    assert latest_completed_session("2026-11-26", now=pd.Timestamp("2026-12-02", tz="UTC")) == pd.Timestamp("2026-11-25")


@pytest.fixture
def frozen_market(monkeypatch):
    now = pd.Timestamp("2026-12-02 10:30", tz="Asia/Seoul")
    monkeypatch.setattr(data, "latest_completed_session",
                        lambda end=None: latest_completed_session(end, now=now))


def test_missing_adjusted_close_recovers_only_verified_regular_market_quotes(frozen_market, monkeypatch, tmp_path):
    dates = pd.DatetimeIndex(["2026-11-30", "2026-12-01"])
    symbols = ["AAA", "BBB", "CCC", "SPY"]
    raw = pd.DataFrame({
        (field, symbol): values
        for symbol in symbols
        for field, values in {
            "Open": [100., 120.],
            "Close": [110., np.nan],
            "Adj Close": [55., np.nan],
            "High": [115., 130.],
            "Low": [98., 118.],
            "Volume": [1000., 1500.],
        }.items()
    }, index=dates)
    requests = []

    def download(**kwargs):
        requests.append(kwargs)
        return raw

    close_stamp = int(session_close_time(SIGNAL).timestamp())
    quotes = {
        "AAA": (close_stamp + 240, 126.),  # delayed NYSE closing auction
        "BBB": (close_stamp - 1800, 126.),  # intraday, not a closing quote
        "CCC": (close_stamp, 140.),  # inconsistent with the daily range
        "SPY": (close_stamp + 1, 125.),
    }

    class Quote:
        def __init__(self, symbol):
            self.symbol = symbol

        def get_history_metadata(self):
            timestamp, price = quotes[self.symbol]
            return {"regularMarketTime": timestamp, "regularMarketPrice": price,
                    "currentTradingPeriod": {"regular": {"end": close_stamp}}}

    monkeypatch.setattr(data.yf, "download", download)
    monkeypatch.setattr(data.yf, "Ticker", Quote)
    bundle = data.download_price_history(symbols, "2026-11-30", "2026-12-03")
    assert requests[0]["auto_adjust"] is False
    assert requests[0]["end"] == "2026-12-02"
    assert bundle.recovered_quotes == 2
    assert bundle.close_prices.loc[dates[0], "AAA"] == 55.
    assert bundle.open_prices.loc[dates[0], "AAA"] == 50.
    assert bundle.open_prices.loc[SIGNAL, "AAA"] == 120.
    assert bundle.close_prices.loc[SIGNAL, "AAA"] == 126.
    assert bundle.close_prices.loc[SIGNAL, "SPY"] == 125.
    assert bundle.close_prices.loc[SIGNAL, ["BBB", "CCC"]].isna().all()
    cache_path = tmp_path / "quotes.parquet"
    data._save_price_cache(bundle, cache_path)
    restored = data._cache_frame_to_bundle(pd.read_parquet(cache_path))
    assert restored.recovered_quotes == 2
    assert restored.recovered_quote_date == "2026-12-01"
    earlier_period = restored.in_period("2026-11-30", "2026-12-01")
    assert earlier_period.recovered_quotes == 0
    data._save_price_cache(earlier_period, tmp_path / "earlier.parquet")
    earlier = data._cache_frame_to_bundle(pd.read_parquet(tmp_path / "earlier.parquet"))
    assert earlier.recovered_quotes == 0 and earlier.recovered_quote_date is None

    # The latest quote is not a repair for an earlier historical request.
    older = data.download_price_history(symbols, "2026-11-30", "2026-12-01")
    assert older.recovered_quotes == 0


def test_failed_refresh_does_not_treat_volume_only_row_as_latest(frozen_market, tmp_path, monkeypatch):
    index = pd.DatetimeIndex(["2026-11-27", "2026-11-30", "2026-12-01"])
    prices = pd.DataFrame({"AAA": [100., 101., np.nan], "SPY": [90., 91., np.nan]}, index=index)
    volumes = pd.DataFrame(1000., index=index, columns=prices.columns)
    path = tmp_path / "prices.parquet"
    data._bundle_to_cache_frame(data.PriceBundle(prices, prices, volumes)).to_parquet(path)
    original = path.read_bytes()

    def download(**kwargs):
        raise RuntimeError("test network error")

    monkeypatch.setattr(data, "download_price_history", download)
    result = data.load_or_refresh_price_cache(["AAA", "SPY"], "2026-11-27", None, path)
    assert result.close_prices.index[-1] == pd.Timestamp("2026-11-30")
    assert result.open_prices.index.equals(result.close_prices.index)
    assert result.volume_prices.index.equals(result.close_prices.index)
    assert "갱신 실패" in result.warning and "2026-12-01" in result.warning
    assert path.read_bytes() == original


def test_download_retries_only_missing_series_and_checks_spy_first(frozen_market, monkeypatch):
    dates = pd.DatetimeIndex(["2026-11-30", "2026-12-01"])
    calls = []

    def download(**kwargs):
        symbols = kwargs["tickers"]
        calls.append(symbols)
        if calls == [["SPY"]]:
            return pd.DataFrame()
        available = [symbol for symbol in symbols if symbol != "BBB" or symbols == ["BBB"]]
        return pd.DataFrame({
            (field, symbol): [100., 101.]
            for symbol in available
            for field in ("Open", "Close", "Adj Close", "High", "Low", "Volume")
        }, index=dates)

    monkeypatch.setattr(data.yf, "download", download)
    bundle = data.download_price_history(["AAA", "BBB", "SPY"], "2026-11-30", None)
    assert calls == [["SPY"], ["SPY"], ["AAA", "BBB"], ["BBB"]]
    assert bundle.close_prices.columns.tolist() == ["AAA", "BBB", "SPY"]
    assert bundle.close_prices.loc[SIGNAL].notna().all()


def test_optional_failed_redownload_with_current_cache_is_not_stale(frozen_market, tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2026-11-27", "2026-11-30", "2026-12-01"])
    prices = pd.DataFrame({"AAA": [100., 101., 102.], "SPY": [90., 91., 92.]}, index=dates)
    path = tmp_path / "prices.parquet"
    data._bundle_to_cache_frame(data.PriceBundle(prices, prices, prices)).to_parquet(path)
    original = path.read_bytes()
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("temporary Yahoo failure")

    monkeypatch.setattr(data, "download_price_history", download)
    result = data.load_or_refresh_price_cache(["AAA", "SPY"], "2026-11-27", None, path, force_refresh=True)
    assert result.close_prices.index[-1] == SIGNAL
    assert result.warning is None
    assert "계산은 정상" in result.refresh_notice
    assert "temporary Yahoo failure" in result.refresh_notice
    assert path.read_bytes() == original
    # Normal backtesting reuses the complete data; no further provider request.
    result = data.load_or_refresh_price_cache(["AAA", "SPY"], "2026-11-27", None, path)
    assert len(calls) == 1
    assert result.warning is None and result.refresh_notice is None


def test_parallel_sessions_share_one_price_refresh(frozen_market, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import time

    dates = pd.DatetimeIndex(["2026-11-30", "2026-12-01"])
    prices = pd.DataFrame({"AAA": [100., 101.], "SPY": [90., 91.]}, index=dates)
    path = tmp_path / "prices.parquet"
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        time.sleep(0.05)
        return data.PriceBundle(prices, prices, prices)

    monkeypatch.setattr(data, "download_price_history", download)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(
            lambda _: data.load_or_refresh_price_cache(["AAA", "SPY"], "2026-11-30", None, path),
            range(2),
        ))
    assert len(calls) == 1
    assert all(result.close_prices.index[-1] == SIGNAL for result in results)
    assert all(result.warning is None for result in results)


def test_new_index_member_downloads_only_its_history(frozen_market, tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2026-11-27", "2026-11-30", "2026-12-01"])
    existing = pd.DataFrame({
        "AAA": [100., 101., 102.], "OLD": [80., 81., 82.], "SPY": [90., 91., 92.],
    }, index=dates)
    added = pd.DataFrame({"NEW": [200., 201., 202.]}, index=dates)
    path = tmp_path / "prices.parquet"
    data._bundle_to_cache_frame(data.PriceBundle(existing, existing, existing)).to_parquet(path)
    calls = []

    def download(tickers, start, end):
        calls.append(tickers)
        return data.PriceBundle(added, added, added)

    monkeypatch.setattr(data, "download_price_history", download)
    result = data.load_or_refresh_price_cache(["AAA", "NEW", "SPY"], "2026-11-27", None, path)
    assert calls == [["NEW"]]
    assert result.close_prices.index[-1] == SIGNAL
    assert result.close_prices.at[SIGNAL, "NEW"] == 202.
    assert result.warning is None
    pd.testing.assert_frame_equal(result.close_prices[existing.columns], existing, check_freq=False)
    data.load_or_refresh_price_cache(["AAA", "NEW", "SPY"], "2026-11-27", None, path)
    assert len(calls) == 1


def test_failed_new_member_lookup_reports_missing_symbol(frozen_market, tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2026-11-30", "2026-12-01"])
    symbols = [f"S{i}" for i in range(30)] + ["SPY"]
    existing = pd.DataFrame(100., index=dates, columns=symbols)
    path = tmp_path / "prices.parquet"
    data._bundle_to_cache_frame(data.PriceBundle(existing, existing, existing)).to_parquet(path)
    original = path.read_bytes()

    def download(tickers, start, end):
        assert tickers == ["NEW"]
        raise RuntimeError("temporary unavailable")

    monkeypatch.setattr(data, "download_price_history", download)
    result = data.load_or_refresh_price_cache(symbols + ["NEW"], "2026-11-30", None, path)
    assert result.close_prices.index[-1] == SIGNAL
    assert "NEW" in result.warning
    assert result.refresh_notice is None
    assert path.read_bytes() == original


def test_universe_fallback_never_marks_old_membership_as_new(tmp_path, monkeypatch):
    class Response:
        text = "<html>mock</html>"

        def raise_for_status(self):
            pass

    constituents = pd.DataFrame({"Symbol": [f"S{i}" for i in range(503)], "Date added": "2020-01-01"})
    monkeypatch.setattr(data.requests, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr(data.pd, "read_html", lambda *args, **kwargs: [constituents])
    path = tmp_path / "sp500_snapshot.csv"
    live = data.fetch_sp500_snapshot(path)
    assert live.source == "wikipedia" and live.verified_at is not None and live.warning is None
    data.persist_universe_snapshot(live, path)
    saved_csv = path.read_bytes()
    saved_status = path.with_suffix(".json").read_bytes()

    def failed_request(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(data.requests, "get", failed_request)
    fallback = data.fetch_sp500_snapshot(path)
    assert fallback.source == "cache"
    assert fallback.verified_at == live.verified_at
    assert fallback.tickers == live.tickers
    assert "offline" in fallback.warning
    data.persist_universe_snapshot(fallback, path)
    assert path.read_bytes() == saved_csv
    assert path.with_suffix(".json").read_bytes() == saved_status


def test_refresh_preserves_good_cache_when_download_loses_most_symbols(frozen_market, tmp_path, monkeypatch):
    index = pd.DatetimeIndex(["2026-11-25", "2026-11-27", "2026-11-30", "2026-12-01"])
    prices = pd.DataFrame(100., index=index, columns=["AAA", "BBB", "CCC", "SPY"])
    old = prices.iloc[:-1]
    path = tmp_path / "prices.parquet"
    data._bundle_to_cache_frame(data.PriceBundle(old, old, old)).to_parquet(path)
    original = path.read_bytes()
    partial = prices[["SPY"]]
    monkeypatch.setattr(data, "download_price_history", lambda **kw: data.PriceBundle(partial, partial, partial))
    result = data.load_or_refresh_price_cache(list(prices.columns), "2026-11-25", None, path)
    assert result.close_prices.index[-1] == old.index[-1]
    assert set(result.close_prices.columns) == set(prices.columns)
    assert result.warning and "보존" in result.warning
    assert path.read_bytes() == original


def test_refresh_preserves_previous_signal_day_even_if_new_latest_is_valid(frozen_market, tmp_path, monkeypatch):
    index = pd.bdate_range("2025-10-01", "2026-12-01")
    prices = pd.DataFrame(100., index=index, columns=["AAA", "BBB", "SPY"])
    cached = prices.iloc[:-1]
    path = tmp_path / "prices.parquet"
    data._bundle_to_cache_frame(data.PriceBundle(cached, cached, cached)).to_parquet(path)
    original = path.read_bytes()
    damaged = prices.copy()
    damaged.loc["2026-08-31"] = np.nan
    monkeypatch.setattr(data, "download_price_history",
                        lambda **kw: data.PriceBundle(damaged, damaged, prices))
    result = data.load_or_refresh_price_cache(list(prices.columns), "2025-10-01", None, path)
    assert result.close_prices.index[-1] == cached.index[-1]
    assert result.close_prices.loc["2026-08-31"].notna().all()
    assert path.read_bytes() == original


def test_holiday_cache_coverage_does_not_trigger_spurious_refresh(frozen_market, tmp_path, monkeypatch):
    dates = pd.DatetimeIndex(["2026-11-24", "2026-11-25"])
    prices = pd.DataFrame({"AAA": [100., 101.]}, index=dates)
    path = tmp_path / "prices.parquet"
    data._bundle_to_cache_frame(data.PriceBundle(prices, prices, prices)).to_parquet(path)

    def unexpected_download(**kwargs):
        pytest.fail("Thanksgiving is not a trading session")

    monkeypatch.setattr(data, "download_price_history", unexpected_download)
    result = data.load_or_refresh_price_cache(["AAA"], "2026-11-24", "2026-11-27", path)
    assert result.close_prices.index[-1] == pd.Timestamp("2026-11-25")
    assert result.warning is None


def test_december_confirmed_signal_and_buy_plan_survive_execution_and_reload(tmp_path, monkeypatch):
    index = pd.bdate_range("2026-07-01", EXECUTION)
    prices = pd.DataFrame({"AAA": np.linspace(100, 200, len(index)),
                           "BBB": np.linspace(100, 110, len(index)), "SPY": 100.}, index=index)
    prices.loc[EXECUTION, "BBB"] = 400.
    strategy = Strategy("momentum_3m", "test")

    def run_until(cutoff):
        bars = prices.loc[:cutoff]
        engine = MonthlyBacktester(bars, bars, bars * 1000, ["AAA", "BBB"],
                                   rebalance_frequency="quarterly", rebalance_shift_days=30)
        run = engine.run(strategy, 1)
        return engine, run

    pending, pending_run = run_until(SIGNAL)
    assert pending.get_next_scheduled_rebalance() == (SIGNAL, EXECUTION)
    assert pending.get_latest_confirmed_rebalance() == (SIGNAL, EXECUTION)
    assert not (pending_run.rebalance_summary.get("effective_date", pd.Series(dtype=str)) == "2026-12-02").any()
    ranking = pending.ranking_snapshot(strategy, 1, SIGNAL)
    assert ranking.loc[ranking.selected, "ticker"].tolist() == ["AAA"]
    holdings = app.build_signal_target_holdings(ranking, 1)
    assert holdings.loc[holdings.ticker != "CASH", "weight"].tolist() == [1.]

    completed, completed_run = run_until(EXECUTION)
    assert completed.get_latest_confirmed_rebalance() == (SIGNAL, EXECUTION)
    assert completed.get_next_scheduled_rebalance()[0] > EXECUTION
    assert completed.latest_ranking_snapshot(strategy, 1)[1].query("selected").ticker.tolist() == ["BBB"]
    assert completed_run.rebalance_summary.iloc[-1].signal_date == "2026-12-01"
    assert completed_run.rebalance_summary.iloc[-1].effective_date == "2026-12-02"
    save_result_artifacts(completed, [completed_run], tmp_path)
    monkeypatch.setattr(app, "OUTPUT_DIR", tmp_path)
    restored = app.load_existing_outputs()
    assert restored["latest_market_date"] == "2026-12-02"
    assert restored["confirmed_signal_dates"] == (SIGNAL, EXECUTION)
    pd.testing.assert_frame_equal(restored["signal_recommendations"], ranking, check_dtype=False)
    assert not app.needs_price_update(restored, EXECUTION)


def test_empty_signal_exports_all_columns(tmp_path, monkeypatch):
    dates = pd.bdate_range("2026-11-23", SIGNAL)
    prices = pd.DataFrame({"AAA": 100., "SPY": 100.}, index=dates)
    engine = MonthlyBacktester(prices, prices, prices, ["AAA"], rebalance_frequency="quarterly",
                               rebalance_shift_days=30)
    strategy = Strategy("momentum_12m", "needs history")
    run = engine.run(strategy, 1)
    assert engine.get_latest_confirmed_rebalance() == (SIGNAL, EXECUTION)
    save_result_artifacts(engine, [run], tmp_path)
    monkeypatch.setattr(app, "OUTPUT_DIR", tmp_path)
    restored = app.load_existing_outputs()
    for name in ("latest_recommendations", "signal_recommendations"):
        assert restored[name].empty
        assert {"ticker", "selected", "target_weight", "latest_price"}.issubset(restored[name])


def test_streamlit_refreshes_old_result_once_and_does_not_offer_stale_buy_plan(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    index = pd.bdate_range("2026-07-01", SIGNAL)
    prices = pd.DataFrame({"AAA": np.linspace(100, 200, len(index)), "SPY": 100.}, index=index)
    strategy = Strategy("momentum_3m", "test")

    def snapshot(cutoff, folder):
        bars = prices.loc[:cutoff]
        engine = MonthlyBacktester(bars, bars, bars, ["AAA"], rebalance_frequency="quarterly")
        save_result_artifacts(engine, [engine.run(strategy, 1)], folder)
        monkeypatch.setattr(app, "OUTPUT_DIR", folder)
        return app.load_existing_outputs()

    stale = snapshot("2026-11-30", tmp_path / "stale")
    fresh = snapshot(SIGNAL, tmp_path / "fresh")
    now = pd.Timestamp("2026-12-02 10:30", tz="Asia/Seoul")
    monkeypatch.setattr(app, "latest_completed_session", lambda end=None: latest_completed_session(end, now=now))
    monkeypatch.setattr(app, "load_existing_outputs", lambda: stale)
    calls = []
    monkeypatch.setattr(app, "run_backtest", lambda **kwargs: (calls.append(kwargs) or fresh))

    def open_recommendations(at):
        tab = at.radio(key="main_rebalance_active_tab")
        tab.set_value("추천 및 매수 계획").run()
        assert not at.exception

    at = AppTest.from_string("import app; app.render_rebalance_lab()").run()
    assert not at.exception and len(calls) == 1
    open_recommendations(at)
    assert len(calls) == 1
    assert at.radio(key="recommendation_basis").value == "최근 확정 리밸런싱 신호"
    assert len(at.dataframe) >= 2

    # The force refresh checkbox applies to exactly one manual execution.
    at.checkbox(key="force_price_refresh").set_value(True).run()
    assert len(calls) == 1
    at.button(key="run_backtest_button").click().run()
    assert not at.exception and calls[-1]["force_refresh"] is True
    assert at.checkbox(key="force_price_refresh").value is False
    at.button(key="run_backtest_button").click().run()
    assert not at.exception and calls[-1]["force_refresh"] is False

    # An already saved result with the old failure message still has current
    # prices; its recommendations are valid and it is not a stale-price error.
    valid_cache_result = dict(fresh, price_warning=(
        "가격 데이터 갱신 실패 (유효한 종가 데이터를 내려받지 못했습니다.). 기존 캐시를 사용합니다."
    ))
    monkeypatch.setattr(app, "load_existing_outputs", lambda: valid_cache_result)
    valid = AppTest.from_string("import app; app.render_rebalance_lab()").run()
    assert not valid.exception
    assert not any("가격 데이터 갱신 실패" in message.value for message in valid.warning)
    assert any("계산은 정상" in message.value for message in valid.info)

    def failed_refresh(**kwargs):
        raise RuntimeError("network timeout")

    monkeypatch.setattr(app, "run_backtest", failed_refresh)
    monkeypatch.setattr(app, "load_existing_outputs", lambda: stale)
    at = AppTest.from_string("import app; app.render_rebalance_lab()").run()
    assert not at.exception
    open_recommendations(at)
    assert any("신호일은 지났지만" in message.value for message in at.warning)
    assert any("현재 매수 계획을 표시하지 않습니다" in message.value for message in at.info)


def test_fresh_checkout_creates_outputs_from_downloads(tmp_path, monkeypatch, frozen_market):
    from datetime import date
    from streamlit.testing.v1 import AppTest

    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(app, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(app, "CACHE_DIR", output_dir / "cache")
    monkeypatch.setattr(app, "render_backtest_period", lambda today: (date(2025, 1, 1), today))
    now = pd.Timestamp("2026-12-02 10:30", tz="Asia/Seoul")
    monkeypatch.setattr(app, "latest_completed_session", lambda end=None: latest_completed_session(end, now=now))

    symbols = ["AAA", "BBB"]
    snapshot = data.UniverseSnapshot(
        "2026-12-01", symbols, pd.DataFrame({"Symbol": symbols})
    )
    monkeypatch.setattr(app, "cached_fetch_sp500_snapshot", lambda: snapshot)
    index = pd.bdate_range("2025-01-02", SIGNAL)
    prices = pd.DataFrame({
        "AAA": np.linspace(100., 300., len(index)),
        "BBB": np.linspace(100., 150., len(index)),
        "SPY": np.linspace(100., 120., len(index)),
    }, index=index)
    downloads = []

    def download(**kwargs):
        downloads.append(kwargs)
        return data.PriceBundle(prices, prices, prices * 1000)

    monkeypatch.setattr(data, "download_price_history", download)
    assert not output_dir.exists()

    at = AppTest.from_string("import app; app.render_rebalance_lab()", default_timeout=60).run()
    assert not at.exception
    assert len(downloads) == 1
    assert downloads[0]["end"] == "2026-12-02"
    assert (output_dir / "sp500_snapshot.csv").is_file()
    assert (output_dir / "cache" / "price_history.parquet").is_file()
    restored = app.load_existing_outputs()
    assert restored is not None and not restored["requires_recalculation"]
    assert restored["latest_market_date"] == "2026-12-01"
    assert restored["confirmed_signal_dates"] == (SIGNAL, EXECUTION)

    tab = at.radio(key="main_rebalance_active_tab")
    tab.set_value("추천 및 매수 계획").run()
    assert not at.exception
    assert len(downloads) == 1
