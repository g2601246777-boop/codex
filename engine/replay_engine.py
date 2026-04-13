from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def _normalize_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.extract(r"(\d+)")[0].str.zfill(6)


def _ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _infer_market(code: str) -> int:
    if code.startswith(("600", "601", "603", "605", "688", "689")):
        return 1
    return 0


@dataclass(frozen=True)
class DailyReplayBundle:
    trade_date: pd.Timestamp
    historical: pd.DataFrame
    snapshot: pd.DataFrame
    labels: pd.DataFrame
    snapshot_source: str


class DailyReplayEngine:
    """Daily replay engine that never exposes records newer than the requested date."""

    def __init__(self, data_dir: str | Path = "data/raw", snapshot_date: str | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.history = self._load_history()
        self.labels = self._load_labels()
        self.latest_snapshot = self._load_latest_snapshot()
        self.trading_dates = pd.Index(sorted(self.history["date"].drop_duplicates()))
        self._trading_date_to_index = {pd.Timestamp(date): idx for idx, date in enumerate(self.trading_dates)}
        self.max_history_date = self.trading_dates.max()
        self._history_date_values = self.history["date"].to_numpy()
        inferred_snapshot_date = self.max_history_date + pd.Timedelta(days=1)
        self.snapshot_date = pd.Timestamp(snapshot_date) if snapshot_date else inferred_snapshot_date

    def _load_history(self) -> pd.DataFrame:
        history = pd.read_csv(
            self.data_dir / "history_for_web.csv",
            dtype={"code": str, "name": str, "trade_status": "Int64", "is_st": "Int64"},
            parse_dates=["date"],
        )
        history["code"] = _normalize_code(history["code"])
        history = history.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
        return history

    def _load_labels(self) -> pd.DataFrame:
        labels = pd.read_csv(
            self.data_dir / "stock_industry_concept.csv",
            dtype=str,
        )
        labels["code"] = _normalize_code(labels["code"])
        labels = labels.sort_values("code", kind="mergesort").reset_index(drop=True)
        return labels

    def _load_latest_snapshot(self) -> pd.DataFrame:
        snapshot = pd.read_csv(
            self.data_dir / "snapshot_for_web.csv",
            dtype={"code": str, "name": str},
        )
        snapshot["code"] = _normalize_code(snapshot["code"])
        if "market" not in snapshot.columns:
            snapshot["market"] = snapshot["code"].map(_infer_market)
        snapshot["trade_date"] = pd.NaT
        snapshot["snapshot_source"] = "latest_snapshot_file"
        snapshot = snapshot.sort_values("code", kind="mergesort").reset_index(drop=True)
        return snapshot

    def list_trading_dates(self, start_date: str | None = None, end_date: str | None = None) -> list[pd.Timestamp]:
        dates = self.trading_dates
        if start_date:
            dates = dates[dates >= pd.Timestamp(start_date)]
        if end_date:
            dates = dates[dates <= pd.Timestamp(end_date)]
        return list(dates)

    def get_bundle(self, trade_date: str | pd.Timestamp, include_history: bool = True) -> DailyReplayBundle:
        trade_date = pd.Timestamp(trade_date)
        if trade_date not in self.trading_dates and trade_date != self.snapshot_date:
            raise ValueError(
                f"{trade_date.date()} is not available. Expected one of the trading dates in "
                f"[{self.trading_dates.min().date()}, {self.trading_dates.max().date()}] "
                f"or the inferred latest snapshot date {self.snapshot_date.date()}."
            )

        historical = self.get_history_until(trade_date) if include_history else self.history.iloc[0:0].copy()

        if trade_date in self.trading_dates:
            snapshot = self.get_snapshot_for_date(trade_date)
            snapshot_source = "derived_from_daily_bar"
        else:
            snapshot = self.latest_snapshot.copy()
            snapshot["trade_date"] = trade_date
            snapshot_source = "latest_snapshot_file"

        labels = self.labels.loc[self.labels["code"].isin(snapshot["code"])]
        return DailyReplayBundle(
            trade_date=trade_date,
            historical=historical,
            snapshot=snapshot,
            labels=labels,
            snapshot_source=snapshot_source,
        )

    def iter_bundles(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> Iterable[DailyReplayBundle]:
        for trade_date in self.list_trading_dates(start_date=start_date, end_date=end_date):
            yield self.get_bundle(trade_date)

    def get_history_until(self, trade_date: str | pd.Timestamp) -> pd.DataFrame:
        trade_date = pd.Timestamp(trade_date)
        right = np.searchsorted(self._history_date_values, trade_date.to_datetime64(), side="right")
        return self.history.iloc[:right]

    def get_day_bars(self, trade_date: str | pd.Timestamp) -> pd.DataFrame:
        trade_date = pd.Timestamp(trade_date)
        left = np.searchsorted(self._history_date_values, trade_date.to_datetime64(), side="left")
        right = np.searchsorted(self._history_date_values, trade_date.to_datetime64(), side="right")
        return self.history.iloc[left:right].reset_index(drop=True)

    def get_snapshot_for_date(self, trade_date: str | pd.Timestamp) -> pd.DataFrame:
        trade_date = pd.Timestamp(trade_date)
        if trade_date == self.snapshot_date:
            snapshot = self.latest_snapshot.copy()
            snapshot["trade_date"] = trade_date
            return snapshot
        if trade_date not in self.trading_dates:
            raise ValueError(f"{trade_date.date()} is not a supported trading date.")
        return self._build_daily_snapshot(trade_date)

    def get_next_trading_date(self, trade_date: str | pd.Timestamp) -> pd.Timestamp | None:
        trade_date = pd.Timestamp(trade_date)
        idx = self.trading_dates.searchsorted(trade_date, side="right")
        if idx >= len(self.trading_dates):
            return None
        return pd.Timestamp(self.trading_dates[idx])

    def get_previous_trading_date(self, trade_date: str | pd.Timestamp) -> pd.Timestamp | None:
        trade_date = pd.Timestamp(trade_date)
        idx = self.trading_dates.searchsorted(trade_date, side="left") - 1
        if idx < 0:
            return None
        return pd.Timestamp(self.trading_dates[idx])

    def _build_daily_snapshot(self, trade_date: pd.Timestamp) -> pd.DataFrame:
        day_slice = self.history.loc[self.history["date"] == trade_date].copy()
        snapshot = pd.DataFrame(
            {
                "code": day_slice["code"],
                "name": day_slice["name"],
                "pct_change": day_slice["pct_change"],
                "main_net_ratio_5d": pd.NA,
                "main_net_amt_5d": pd.NA,
                "outer_volume": pd.NA,
                "inner_volume": pd.NA,
                "latest": day_slice["close"],
                "prev_close": day_slice["preclose"],
                "volume_ratio_intraday": pd.NA,
                "open": day_slice["open"],
                "high": day_slice["high"],
                "low": day_slice["low"],
                "volume": day_slice["volume"],
                "amount": day_slice["amount"],
                "bid1": pd.NA,
                "ask1": pd.NA,
                "market": day_slice["code"].map(_infer_market),
                "trade_date": trade_date,
                "snapshot_source": "derived_from_daily_bar",
            }
        )
        return snapshot.reset_index(drop=True)

    def write_bundle(
        self,
        trade_date: str | pd.Timestamp,
        output_dir: str | Path,
    ) -> DailyReplayBundle:
        bundle = self.get_bundle(trade_date)
        output_path = Path(output_dir)
        _ensure_directory(output_path)
        date_tag = bundle.trade_date.strftime("%Y-%m-%d")
        bundle.historical.to_csv(output_path / f"historical_until_{date_tag}.csv", index=False)
        bundle.snapshot.to_csv(output_path / f"snapshot_{date_tag}.csv", index=False)
        bundle.labels.to_csv(output_path / f"labels_{date_tag}.csv", index=False)
        return bundle
