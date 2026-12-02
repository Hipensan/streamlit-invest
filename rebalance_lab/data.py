from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Iterable

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from rebalance_lab.schedule import latest_completed_session, session_close_time


WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/135.0.0.0 Safari/537.36"
    )
}
DAY = pd.Timedelta(days=1)
RECENT_SESSIONS = 6
MIN_SESSION_COVERAGE = 0.95
MIN_CACHE_COVERAGE = 0.99
DOWNLOAD_THREADS = 8

# yfinance.download uses shared process-wide state internally. Two Streamlit
# sessions must not reset each other's downloads or refresh the same cache at
# the same time.
_PRICE_REFRESH_LOCK = RLock()
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class UniverseSnapshot:
    as_of: str
    tickers: list[str]
    metadata: pd.DataFrame
    source: str = "wikipedia"
    verified_at: str | None = None
    warning: str | None = None

    def status(self) -> dict[str, object]:
        return {
            "as_of": self.as_of,
            "source": self.source,
            "verified_at": self.verified_at,
            "count": len(self.tickers),
            "warning": self.warning,
        }


@dataclass(frozen=True)
class PriceBundle:
    open_prices: pd.DataFrame
    close_prices: pd.DataFrame
    volume_prices: pd.DataFrame
    warning: str | None = None
    recovered_quotes: int = 0
    recovered_quote_date: str | None = None
    refresh_notice: str | None = None

    def in_period(self, start: str, end: str | None) -> PriceBundle:
        # Daily bars follow the downloader's inclusive start and exclusive end.
        last_day = pd.Timestamp(end) - DAY if end is not None else None
        window = slice(start, last_day)
        close_prices = self.close_prices.loc[window]
        has_recovered_date = (
            self.recovered_quote_date is not None
            and pd.Timestamp(self.recovered_quote_date) in close_prices.index
        )
        return replace(
            self,
            open_prices=self.open_prices.loc[window],
            close_prices=close_prices,
            volume_prices=self.volume_prices.loc[window],
            recovered_quotes=self.recovered_quotes if has_recovered_date else 0,
            recovered_quote_date=self.recovered_quote_date if has_recovered_date else None,
        )


def normalize_ticker(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def _read_snapshot_status(path: Path) -> dict:
    try:
        status = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return status if isinstance(status, dict) else {}
    except (OSError, ValueError):
        return {}


def fetch_sp500_snapshot(cache_path: Path | None = None) -> UniverseSnapshot:
    local_path = cache_path or Path(__file__).resolve().parent.parent / "outputs" / "sp500_snapshot.csv"
    try:
        response = requests.get(WIKI_SP500_URL, headers=REQUEST_HEADERS, timeout=5)
        response.raise_for_status()
        tables = pd.read_html(StringIO(response.text))
        constituents = tables[0].copy()
        constituents["Symbol"] = constituents["Symbol"].map(normalize_ticker)
        constituents = constituents.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)
        if "Date added" not in constituents or not 490 <= len(constituents) <= 520:
            raise ValueError("S&P 500 구성 종목 표의 형식 또는 종목 수가 비정상입니다.")
        checked_at = pd.Timestamp.now(tz="Asia/Seoul")
        return UniverseSnapshot(
            as_of=checked_at.date().isoformat(),
            tickers=constituents["Symbol"].tolist(),
            metadata=constituents,
            verified_at=checked_at.isoformat(timespec="seconds"),
        )
    except Exception as e:
        if local_path.exists():
            constituents = pd.read_csv(local_path)
            constituents["Symbol"] = constituents["Symbol"].map(normalize_ticker)
            constituents = constituents.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)
            status = _read_snapshot_status(local_path)
            if status.get("count") != len(constituents):
                status = {}
            return UniverseSnapshot(
                as_of=status.get("as_of") or pd.Timestamp.fromtimestamp(local_path.stat().st_mtime).strftime("%Y-%m-%d"),
                tickers=constituents["Symbol"].tolist(),
                metadata=constituents,
                source="cache",
                verified_at=status.get("verified_at"),
                warning=f"Wikipedia 종목 목록 조회 실패 ({e}). 마지막 저장된 목록을 사용합니다.",
            )
        raise


def _extract_field_frame(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex) and field in raw.columns.get_level_values(0):
        frame = raw[field].copy()
    elif not isinstance(raw.columns, pd.MultiIndex) and field in raw.columns and len(tickers) == 1:
        frame = raw[[field]].rename(columns={field: tickers[0]})
    else:
        frame = pd.DataFrame(index=raw.index, columns=tickers, dtype=float)
    frame.columns = [normalize_ticker(str(column)) for column in frame.columns]
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    return frame.reindex(columns=tickers).sort_index()


def _valid_price(values: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return np.isfinite(values) & (values > 0)


def _request_session(end: str | None, live_session: pd.Timestamp) -> pd.Timestamp:
    return min(latest_completed_session(pd.Timestamp(end) - DAY), live_session) if end else live_session


def _end_after(session: pd.Timestamp) -> str:
    return (session + DAY).date().isoformat()


def _utc_timestamp(value) -> pd.Timestamp:
    unit = "s" if isinstance(value, (int, float, np.number)) else None
    return pd.to_datetime(value, unit=unit, utc=True)


def _regular_close_quote(ticker: str, close_time: pd.Timestamp) -> float | None:
    """Accept a regular-market quote stamped at the close (including auction reporting lag)."""
    try:
        metadata = yf.Ticker(ticker).get_history_metadata()
        quote_time = _utc_timestamp(metadata.get("regularMarketTime"))
        price = float(metadata["regularMarketPrice"])
        # NYSE's closing auction can complete several minutes after the
        # scheduled close (Listed Company Manual section 202.06). Confirm the
        # regular-session end for a delayed print; never read postMarketPrice.
        if quote_time > close_time + pd.Timedelta(minutes=1):
            regular_end = metadata.get("currentTradingPeriod", {}).get("regular", {}).get("end")
            if _utc_timestamp(regular_end) != close_time:
                return None
        if close_time <= quote_time <= close_time + pd.Timedelta(minutes=5) and np.isfinite(price) and price > 0:
            return price
    except Exception:
        pass
    return None


def _recover_latest_closes(
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    adjusted_close: pd.DataFrame,
    raw_high: pd.DataFrame,
    raw_low: pd.DataFrame,
    volume: pd.DataFrame,
    session: pd.Timestamp,
) -> int:
    # The newest daily bar may already contain open and volume but still have null
    # Close/Adj Close. Do not use the prior close or an intraday estimate. Yahoo's
    # regularMarketPrice is usable only when it belongs to the closing auction.
    if session not in raw_close.index:
        return 0
    missing_close = ~_valid_price(raw_close.loc[session]) | ~_valid_price(adjusted_close.loc[session])
    candidates = raw_close.columns[
        missing_close & _valid_price(raw_open.loc[session]) & _valid_price(raw_high.loc[session])
        & _valid_price(raw_low.loc[session]) & volume.loc[session].notna()
    ].tolist()
    if not candidates:
        return 0
    close_time = session_close_time(session)
    recovered = 0
    with ThreadPoolExecutor(max_workers=min(12, len(candidates))) as executor:
        quotes = executor.map(lambda ticker: _regular_close_quote(ticker, close_time), candidates)
        for ticker, price in zip(candidates, quotes):
            if price is None:
                continue
            # The regular-market close must also be consistent with the
            # already published regular-session range (allow quote rounding).
            low = raw_low.at[session, ticker]
            high = raw_high.at[session, ticker]
            if not low - 0.01 <= price <= high + 0.01:
                continue
            # On the latest completed regular session the adjusted close is on
            # today's price basis. If other returned values contradict that basis,
            # leave the bar missing instead of mixing incomparable prices.
            published = (raw_close.at[session, ticker], adjusted_close.at[session, ticker])
            if any(pd.notna(value) and not np.isclose(value, price, rtol=1e-5) for value in published):
                continue
            raw_close.at[session, ticker] = price
            adjusted_close.at[session, ticker] = price
            recovered += 1
    return recovered


def _download_price_group(
    tickers: list[str],
    start: str,
    end: str,
    recovery_session: pd.Timestamp | None,
    threads: int,
) -> PriceBundle:
    try:
        raw = yf.download(
            tickers=tickers,
            start=start,
            end=end,
            auto_adjust=False,
            progress=False,
            threads=min(threads, len(tickers)) if len(tickers) > 1 else False,
            timeout=15,
        )
    except Exception as exc:
        _LOG.warning("Yahoo Finance download failed for %d tickers: %s", len(tickers), exc)
        raw = pd.DataFrame()
    if raw is None:
        raw = pd.DataFrame()
    raw_open = _extract_field_frame(raw, "Open", tickers)
    raw_close = _extract_field_frame(raw, "Close", tickers)
    adjusted_close = _extract_field_frame(raw, "Adj Close", tickers)
    volume = _extract_field_frame(raw, "Volume", tickers)
    recovered = 0
    if recovery_session is not None:
        recovered = _recover_latest_closes(
            raw_open, raw_close, adjusted_close,
            _extract_field_frame(raw, "High", tickers),
            _extract_field_frame(raw, "Low", tickers),
            volume, recovery_session,
        )
    ratio = adjusted_close.where(_valid_price(adjusted_close)) / raw_close.where(_valid_price(raw_close))
    opens = raw_open * ratio
    closes = adjusted_close.where(_valid_price(adjusted_close))
    # A ticker can be absent from a batch even when the other tickers succeeded.
    # Only keep complete histories here; retry the missing tickers separately.
    has_bar = (_valid_price(opens) & _valid_price(closes) & volume.notna()).any(axis=0)
    available = has_bar.index[has_bar].tolist()
    return PriceBundle(
        opens[available], closes[available], volume[available],
        recovered_quotes=recovered,
        recovered_quote_date=recovery_session.date().isoformat() if recovered else None,
    )


def download_price_history(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
    chunk_size: int = 100,
) -> PriceBundle:
    with _PRICE_REFRESH_LOCK:
        return _download_price_history(tickers, start, end, chunk_size)


def _download_price_history(
    tickers: Iterable[str], start: str, end: str | None, chunk_size: int
) -> PriceBundle:
    ticker_list = sorted({normalize_ticker(ticker) for ticker in tickers})
    if not ticker_list:
        raise ValueError("가격을 조회할 종목이 없습니다.")
    latest_session = latest_completed_session()
    requested_session = _request_session(end, latest_session)
    end = _end_after(requested_session)
    recovery_session = latest_session if requested_session == latest_session else None
    # Check the benchmark first. A single missing SPY series must not invalidate
    # a completed download of hundreds of other stocks at the end of a request.
    remaining = [ticker for ticker in ticker_list if ticker != "SPY"]
    chunks = ([["SPY"]] if "SPY" in ticker_list else []) + [
        remaining[position : position + chunk_size]
        for position in range(0, len(remaining), chunk_size)
    ]
    bundles: list[PriceBundle] = []
    for chunk in chunks:
        first = _download_price_group(chunk, start, end, recovery_session, DOWNLOAD_THREADS)
        available = set(first.close_prices.columns)
        if available:
            bundles.append(first)
        missing = [ticker for ticker in chunk if ticker not in available]
        if missing:
            _LOG.info("Retrying %d missing Yahoo Finance price series", len(missing))
            retry = _download_price_group(missing, start, end, recovery_session, threads=4)
            if not retry.close_prices.empty:
                bundles.append(retry)
                available.update(retry.close_prices.columns)
        if "SPY" in chunk and "SPY" not in available:
            raise ValueError("Yahoo Finance에서 SPY 기준 일봉을 받지 못했습니다(재조회 실패).")

    if not bundles:
        raise ValueError("Yahoo Finance가 요청 기간에 유효한 가격 시계열을 반환하지 않았습니다.")
    combined_open, combined_close, combined_volume = (
        pd.concat([getattr(bundle, field) for bundle in bundles], axis=1).sort_index()
        for field in ("open_prices", "close_prices", "volume_prices")
    )
    common_columns = sorted(
        set(combined_open.columns).intersection(combined_close.columns).intersection(combined_volume.columns)
    )
    recovered_quotes = sum(bundle.recovered_quotes for bundle in bundles)
    return PriceBundle(
        open_prices=combined_open[common_columns],
        close_prices=combined_close[common_columns],
        volume_prices=combined_volume[common_columns],
        recovered_quotes=recovered_quotes,
        recovered_quote_date=requested_session.date().isoformat() if recovered_quotes else None,
    ).in_period(start, end)


def _bundle_to_cache_frame(bundle: PriceBundle) -> pd.DataFrame:
    combined = pd.concat([
        bundle.open_prices.add_prefix("OPEN__"),
        bundle.close_prices.add_prefix("CLOSE__"),
        bundle.volume_prices.add_prefix("VOLUME__"),
    ], axis=1).sort_index()
    # Slicing a previously loaded parquet can carry its attrs to each frame.
    # Persist only the recovery metadata applicable to this exact bundle.
    combined.attrs = {}
    if bundle.recovered_quotes:
        combined.attrs["closing_quote_recovery"] = {
            "date": bundle.recovered_quote_date,
            "count": bundle.recovered_quotes,
        }
    return combined


def _cache_frame_to_bundle(frame: pd.DataFrame) -> PriceBundle | None:
    def extract(prefix: str) -> pd.DataFrame:
        columns = [column for column in frame.columns if str(column).startswith(prefix)]
        return frame[columns].rename(columns=lambda column: str(column).removeprefix(prefix))

    open_prices, close_prices, volume_prices = (extract(prefix) for prefix in ("OPEN__", "CLOSE__", "VOLUME__"))
    common_columns = sorted(set(open_prices.columns).intersection(close_prices.columns).intersection(volume_prices.columns))
    if not common_columns:
        return None
    recovery = frame.attrs.get("closing_quote_recovery", {})
    return PriceBundle(
        open_prices=open_prices[common_columns].sort_index(),
        close_prices=close_prices[common_columns].sort_index(),
        volume_prices=volume_prices[common_columns].sort_index(),
        recovered_quotes=int(recovery.get("count", 0)),
        recovered_quote_date=recovery.get("date"),
    )


def _trim_incomplete_tail(
    bundle: PriceBundle, tickers: list[str], live_session: pd.Timestamp
) -> PriceBundle:
    """A date with only volume, a missing benchmark, or broadly missing closes is not a closing bar."""
    close = bundle.close_prices
    valid = _valid_price(close.reindex(columns=tickers))
    count = valid.sum(axis=1)
    recent_peak = count.rolling(RECENT_SESSIONS, min_periods=1).max()
    usable = (count > 0) & (count >= recent_peak * MIN_SESSION_COVERAGE)
    if "SPY" in tickers:
        usable &= valid["SPY"] & _valid_price(bundle.open_prices.reindex(
            index=close.index, columns=["SPY"]
        )["SPY"])
        if live_session in usable.index:
            # The current S&P 500 snapshot should have prices for nearly all
            # members; a newly downloaded, mostly empty universe is not fresh.
            usable.at[live_session] &= count.at[live_session] >= len(tickers) * MIN_SESSION_COVERAGE
    dates = close.index[usable]
    if dates.empty:
        return replace(
            bundle,
            open_prices=bundle.open_prices.iloc[:0],
            close_prices=close.iloc[:0],
            volume_prices=bundle.volume_prices.iloc[:0],
            recovered_quotes=0,
            recovered_quote_date=None,
        )
    # Keep all three bars aligned. Never use an unfinished last row in ranking
    # or advance the backtest schedule just because Yahoo returned its date.
    return bundle.in_period(dates[0].date().isoformat(), _end_after(dates[-1]))


def _validated_period(
    bundle: PriceBundle, start: str, end: str, tickers: list[str], live_session: pd.Timestamp
) -> PriceBundle:
    return _trim_incomplete_tail(bundle.in_period(start, end), tickers, live_session)


def _bundle_covers_request(bundle: PriceBundle, start: str, expected: pd.Timestamp) -> bool:
    dates = bundle.close_prices.index
    return (
        not bundle.close_prices.empty
        and not bundle.open_prices.empty
        and not bundle.volume_prices.empty
        and dates[0] <= pd.Timestamp(start) + pd.Timedelta(days=7)
        and dates[-1] >= expected
    )


def _read_price_cache(
    cache_path: Path, tickers: list[str], live_session: pd.Timestamp
) -> PriceBundle | None:
    if not cache_path.exists():
        return None
    try:
        bundle = _cache_frame_to_bundle(pd.read_parquet(cache_path))
        if bundle is None or bundle.close_prices.empty:
            return None
        start = bundle.close_prices.index[0].date().isoformat()
        # A changed index membership is not a broken historical cache. Validate
        # its existing series first, then fetch missing new members separately.
        available = [ticker for ticker in tickers if ticker in bundle.close_prices.columns]
        if not available or ("SPY" in tickers and "SPY" not in available):
            return None
        bundle = _validated_period(bundle, start, _end_after(live_session), available, live_session)
        return None if bundle.close_prices.empty else bundle
    except (OSError, ValueError):
        return None


def _preserves_cache_coverage(new: PriceBundle, cached: PriceBundle, tickers: list[str]) -> bool:
    old = cached.close_prices
    current = new.close_prices
    if current.empty or current.index.min() > old.index.min() or current.index.max() < old.index.max():
        return False
    columns = old.columns.intersection(tickers)
    old = old[columns]
    old_valid = _valid_price(old)
    matched = old_valid & _valid_price(current.reindex(index=old.index, columns=columns))
    # Total cell coverage alone could miss the loss of an entire historical
    # signal day or ticker. Check both dimensions before replacing the cache.
    return (
        int(matched.sum().sum()) >= MIN_CACHE_COVERAGE * int(old_valid.sum().sum())
        and bool((matched.sum(axis=1) >= MIN_SESSION_COVERAGE * old_valid.sum(axis=1)).all())
        and bool((matched.sum(axis=0) >= MIN_SESSION_COVERAGE * old_valid.sum(axis=0)).all())
    )


def _missing_price_series(
    cached: PriceBundle, tickers: list[str], expected: pd.Timestamp, live_session: pd.Timestamp
) -> list[str]:
    missing = set(tickers).difference(cached.close_prices.columns)
    if expected == live_session and expected in cached.close_prices.index:
        # Also retry a current member whose latest close was absent in an
        # otherwise usable download.
        valid = _valid_price(cached.close_prices.loc[expected].reindex(tickers))
        missing.update(valid.index[~valid])
    return sorted(missing)


def _merge_price_series(cached: PriceBundle, downloaded: PriceBundle) -> PriceBundle:
    """Replace whole ticker histories, never splice separately adjusted prices."""
    replacements = []
    for ticker in downloaded.close_prices.columns:
        if ticker in cached.close_prices:
            old_valid = _valid_price(cached.close_prices[ticker])
            new_valid = _valid_price(downloaded.close_prices[ticker].reindex(cached.close_prices.index))
            if not new_valid[old_valid].all():
                continue
        replacements.append(ticker)
    if not replacements:
        return cached
    dates = [date for date in (cached.recovered_quote_date, downloaded.recovered_quote_date) if date]
    quote_date = max(dates) if dates else None
    recovered = sum(
        bundle.recovered_quotes for bundle in (cached, downloaded)
        if bundle.recovered_quote_date == quote_date
    )
    frames = []
    for field in ("open_prices", "close_prices", "volume_prices"):
        old = getattr(cached, field).drop(columns=replacements, errors="ignore")
        new = getattr(downloaded, field)[replacements]
        frames.append(pd.concat([old, new], axis=1).sort_index().sort_index(axis=1))
    return PriceBundle(*frames, recovered_quotes=recovered, recovered_quote_date=quote_date)


def _save_price_cache(bundle: PriceBundle, cache_path: Path) -> None:
    # Replace only after a successful write; another Streamlit session may be
    # reading the shared parquet while this session refreshes.
    with NamedTemporaryFile(dir=cache_path.parent, suffix=".parquet", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        _bundle_to_cache_frame(bundle).to_parquet(temporary_path)
        temporary_path.replace(cache_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _with_price_status(
    period: PriceBundle,
    start: str,
    expected: pd.Timestamp,
    tickers: list[str],
    live_session: pd.Timestamp,
    refresh_issue: str | None = None,
) -> PriceBundle:
    notes = []
    if period.close_prices.empty:
        notes.append("요청 기간에 유효한 장 마감 가격이 없습니다.")
    else:
        actual = period.close_prices.index[-1]
        if actual < expected:
            notes.append(f"가격 데이터 지연: {expected:%Y-%m-%d} 장 마감 데이터가 필요하지만 "
                         f"마지막 유효 데이터는 {actual:%Y-%m-%d}입니다.")
        if period.close_prices.index[0] > pd.Timestamp(start) + pd.Timedelta(days=7):
            notes.append(f"요청 시작일의 과거 데이터가 부족합니다. 실제 시작일: {period.close_prices.index[0]:%Y-%m-%d}.")
        valid = _valid_price(period.close_prices.reindex(columns=tickers))
        # Stocks with recent closes but no close on the final day cannot be
        # ranked for that day. Expose this rather than hide it as a signal.
        missing = valid.tail(RECENT_SESSIONS).iloc[:-1].any(axis=0) & ~valid.iloc[-1]
        if actual == live_session:
            missing |= ~valid.iloc[-1]
        if missing.any():
            notes.append(f"{actual:%Y-%m-%d} 종가 누락 {int(missing.sum())}개 종목은 해당일 추천에서 제외됩니다.")
    notice = None
    if refresh_issue:
        if not notes and _bundle_covers_request(period, start, expected):
            # A failed optional re-download is different from stale data.
            # Leave the actual problem visible, but don't mark a valid current
            # price series or its recommendations as failed.
            notice = (
                f"요청 기준일({expected:%Y-%m-%d})까지 유효한 데이터가 확보되어 계산은 정상입니다."
                f" 추가 조회 안내: {refresh_issue}"
            )
        else:
            notes.insert(0, refresh_issue)
    return replace(period, warning=" ".join(notes) or None, refresh_notice=notice)


def load_or_refresh_price_cache(
    tickers: Iterable[str],
    start: str,
    end: str | None,
    cache_path: Path,
    force_refresh: bool = False,
) -> PriceBundle:
    with _PRICE_REFRESH_LOCK:
        return _load_or_refresh_price_cache(tickers, start, end, cache_path, force_refresh)


def _load_or_refresh_price_cache(
    tickers: Iterable[str],
    start: str,
    end: str | None,
    cache_path: Path,
    force_refresh: bool,
) -> PriceBundle:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tickers = sorted({normalize_ticker(ticker) for ticker in tickers})
    live_session = latest_completed_session()
    expected = _request_session(end, live_session)
    end = _end_after(expected)
    if pd.Timestamp(start) > expected:
        raise ValueError("선택한 기간에는 아직 장 마감된 거래일이 없습니다.")
    cached_bundle = _read_price_cache(cache_path, tickers, live_session)
    cached_period = None

    def status(period: PriceBundle, refresh_issue: str | None = None) -> PriceBundle:
        return _with_price_status(period, start, expected, tickers, live_session, refresh_issue)

    download_start, download_end = start, end
    if cached_bundle is not None:
        cached_period = _validated_period(cached_bundle, start, end, tickers, live_session)
        # Other tools share this file. Keep the existing date span when refreshing it.
        dates = cached_bundle.close_prices.index
        download_start = min(start, dates[0].date().isoformat())
        download_end = max(end, _end_after(dates[-1]))
        available = [ticker for ticker in tickers if ticker in cached_bundle.close_prices.columns]
        existing_period = _validated_period(cached_bundle, start, end, available, live_session)
        if not force_refresh and _bundle_covers_request(existing_period, start, expected):
            missing = _missing_price_series(cached_bundle, tickers, expected, live_session)
            if not missing:
                return status(cached_period)
            # Do not redownload hundreds of complete histories just because
            # S&P added one member.
            try:
                downloaded = download_price_history(missing, download_start, download_end)
                merged = _merge_price_series(cached_bundle, downloaded)
                merged_period = _validated_period(merged, start, end, tickers, live_session)
                if merged is not cached_bundle:
                    _save_price_cache(merged, cache_path)
                unresolved = _missing_price_series(merged, tickers, expected, live_session)
                issue = "종목 가격 조회 미완료: " + ", ".join(unresolved) if unresolved else None
                return status(merged_period, issue)
            except Exception as exc:
                return status(cached_period, f"새 편입/누락 종목 가격 조회 실패 ({exc}): {', '.join(missing)}")

    try:
        downloaded = download_price_history(tickers=tickers, start=download_start, end=download_end)
        if downloaded.close_prices.empty:
            raise ValueError("Yahoo Finance가 요청 기간의 가격 데이터를 반환하지 않았습니다.")
        bundle = _validated_period(
            downloaded, download_start, download_end, tickers, live_session
        )
        if bundle.close_prices.empty:
            raise ValueError("다운로드한 데이터에서 SPY 또는 유효한 장 마감 가격을 확인할 수 없습니다.")
    except Exception as exc:
        if cached_period is not None:
            return status(cached_period, f"가격 데이터 갱신 실패 ({exc}). 기존 캐시를 사용합니다.")
        raise

    new_period = _validated_period(bundle, start, end, tickers, live_session)
    if cached_bundle is not None and not _preserves_cache_coverage(bundle, cached_bundle, tickers):
        # A partial/rate-limited download must not overwrite the only good
        # history. A request for earlier history can still use the newly
        # downloaded range without discarding the existing parquet.
        extends_start = (
            not new_period.close_prices.empty
            and (cached_period.close_prices.empty
                 or new_period.close_prices.index[0] < cached_period.close_prices.index[0])
        )
        return status(
            new_period if extends_start else cached_period,
            "새 다운로드의 일부 이력 또는 종목이 누락되어 기존 가격 캐시를 보존했습니다.",
        )
    try:
        _save_price_cache(bundle, cache_path)
    except OSError as exc:
        return status(new_period, f"가격 캐시 저장 실패 ({exc}).")
    return status(new_period)


def persist_universe_snapshot(snapshot: UniverseSnapshot, path: Path) -> None:
    if snapshot.source == "cache" and path.exists():
        # A failed web request must not mark the old list as newly verified.
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.metadata.to_csv(path, index=False, lineterminator="\n")
    path.with_suffix(".json").write_text(
        json.dumps(snapshot.status(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
