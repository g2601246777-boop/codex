from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from engine.replay_engine import DailyReplayBundle, DailyReplayEngine
from engine.simulator import PendingOrder, Position


def _split_boards(value: object) -> list[str]:
    if pd.isna(value) or value is None:
        return []
    return [item.strip() for item in str(value).split("|") if item and item.strip()]


@dataclass
class LeaderShortV3Config:
    max_candidates: int = 1
    max_active_positions: int = 1
    top_board_count: int = 1
    min_pct_change: float = 9.5
    max_pct_change: float = 16.0
    min_return_3d: float = 0.12
    max_return_3d: float = 0.36
    min_turnover_3d: float = 6.0
    min_amount_3d: float = 500_000_000.0
    min_board_heat: float = 34.0
    min_leader_score: float = 0.96
    min_pct_rank: float = 0.95
    min_amount_rank: float = 0.95
    min_turnover_rank: float = 0.70
    min_board_strength_count: int = 6
    min_board_limit_like_count: int = 4
    min_close_position: float = 0.62
    min_signal_intraday_return: float = 0.015
    max_overheat_penalty: float = 6.0
    hold_days: int = 2
    stop_loss_pct: float = -2.0
    weak_pct_change: float = 4.0
    weak_intraday_return: float = -0.018
    board_cooldown_ratio: float = 0.82


class LeaderShortV3Strategy:
    """
    龙头超短 V3.

    V3 is not an optimized parameter variant of V2. It changes the structure:
    - one mainline board only, one candidate only, and idle when signal quality is unclear;
    - stricter board-relative identity, requiring top price and top amount status;
    - daily-bar acceptance proxies: close location and close-vs-open strength;
    - faster exit on weak acceptance, while allowing strong leaders up to two sessions.
    """

    requires_history = False

    def __init__(
        self,
        replay_engine: DailyReplayEngine,
        data_dir: str | Path = "data/raw",
        config: LeaderShortV3Config | None = None,
    ) -> None:
        self.replay_engine = replay_engine
        self.data_dir = Path(data_dir)
        self.config = config or LeaderShortV3Config()
        self.hold_days = self.config.hold_days
        self.stock_features = self._build_stock_features(replay_engine.history)
        self.board_meta = self._load_board_meta()
        self._score_cache: dict[pd.Timestamp, pd.DataFrame] = {}

    @staticmethod
    def _empty_scores() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "code",
                "name",
                "score",
                "reason",
                "board_type",
                "board_name",
                "board_heat",
                "leader_score",
                "pct_rank",
                "amount_rank",
                "turnover_rank",
                "pct_change",
                "signal_intraday_return",
                "close_position",
                "return_2d",
                "return_3d",
                "return_5d",
                "turnover_3d_avg",
                "amount_3d_avg",
                "board_strength_count",
                "board_limit_like_count",
                "overheat_penalty",
                "mainline_score",
                "identity_score",
                "acceptance_score",
            ]
        )

    def _load_board_meta(self) -> pd.DataFrame:
        concept = pd.read_csv(self.data_dir / "concept_members.csv", dtype=str)
        concept = concept.rename(columns={"concept_block": "board_name"})
        concept["board_type"] = "concept"

        industry = pd.read_csv(self.data_dir / "industry_members.csv", dtype=str)
        industry = industry.rename(columns={"industry_block": "board_name"})
        industry["board_type"] = "industry"

        board_meta = pd.concat(
            [
                concept[["board_name", "board_type", "member_count"]],
                industry[["board_name", "board_type", "member_count"]],
            ],
            ignore_index=True,
        )
        board_meta["member_count"] = pd.to_numeric(board_meta["member_count"], errors="coerce").fillna(0)
        return board_meta.drop_duplicates(["board_name", "board_type"]).reset_index(drop=True)

    def _build_stock_features(self, history: pd.DataFrame) -> pd.DataFrame:
        feature_df = history[["date", "code", "close", "pct_change", "turnover_pct", "amount"]].copy()
        feature_df["pct_change"] = pd.to_numeric(feature_df["pct_change"], errors="coerce")
        feature_df["turnover_pct"] = pd.to_numeric(feature_df["turnover_pct"], errors="coerce")
        feature_df["amount"] = pd.to_numeric(feature_df["amount"], errors="coerce")

        grouped = feature_df.groupby("code", group_keys=False)
        feature_df["return_2d"] = grouped["close"].transform(lambda s: s / s.shift(2) - 1)
        feature_df["return_3d"] = grouped["close"].transform(lambda s: s / s.shift(3) - 1)
        feature_df["return_5d"] = grouped["close"].transform(lambda s: s / s.shift(5) - 1)
        feature_df["turnover_3d_avg"] = grouped["turnover_pct"].transform(lambda s: s.rolling(3, min_periods=2).mean())
        feature_df["amount_3d_avg"] = grouped["amount"].transform(lambda s: s.rolling(3, min_periods=2).mean())
        return feature_df

    def generate_candidates(
        self,
        bundle: DailyReplayBundle,
        positions: dict[str, Position],
        pending_orders: list[PendingOrder],
    ) -> pd.DataFrame:
        if positions or pending_orders:
            return pd.DataFrame(columns=["code", "name", "score", "reason"])
        if len(positions) >= self.config.max_active_positions:
            return pd.DataFrame(columns=["code", "name", "score", "reason"])

        scored = self._score_trade_date(bundle)
        if scored.empty:
            return pd.DataFrame(columns=["code", "name", "score", "reason"])

        return scored.sort_values(
            ["score", "board_heat", "leader_score", "amount_3d_avg"],
            ascending=[False, False, False, False],
            kind="mergesort",
        ).head(self.config.max_candidates).reset_index(drop=True)

    def should_exit(
        self,
        trade_date: pd.Timestamp,
        position: Position,
        bundle: DailyReplayBundle,
    ) -> bool:
        holding_days = self._holding_days(position.entry_date, trade_date)
        day_bar = bundle.snapshot.loc[bundle.snapshot["code"] == position.code]
        if day_bar.empty:
            return True

        today = day_bar.iloc[0]
        pct_change = float(today["pct_change"]) if pd.notna(today.get("pct_change")) else 0.0
        open_price = float(today["open"]) if pd.notna(today.get("open")) else 0.0
        close_price = float(today["latest"]) if pd.notna(today.get("latest")) else 0.0
        high_price = float(today["high"]) if pd.notna(today.get("high")) else 0.0
        low_price = float(today["low"]) if pd.notna(today.get("low")) else 0.0
        intraday_return = close_price / open_price - 1.0 if open_price > 0 else 0.0
        close_position = (close_price - low_price) / (high_price - low_price) if high_price > low_price else 0.5

        if pct_change <= self.config.stop_loss_pct:
            return True
        if intraday_return <= self.config.weak_intraday_return:
            return True
        if holding_days >= 1 and pct_change < self.config.weak_pct_change:
            return True
        if holding_days >= 1 and close_position < self.config.min_close_position:
            return True

        scored = self._score_trade_date(bundle)
        row = scored.loc[scored["code"] == position.code]
        if row.empty and holding_days >= 1:
            return True
        if not row.empty:
            if float(row.iloc[0]["board_heat"]) < self.config.min_board_heat * self.config.board_cooldown_ratio:
                return True
            if float(row.iloc[0]["leader_score"]) < self.config.min_leader_score:
                return True

        return holding_days >= self.config.hold_days

    def _score_trade_date(self, bundle: DailyReplayBundle) -> pd.DataFrame:
        trade_date = pd.Timestamp(bundle.trade_date)
        cached = self._score_cache.get(trade_date)
        if cached is not None:
            return cached.copy()

        current = self._build_current_frame(bundle)
        if current.empty:
            empty = self._empty_scores()
            self._score_cache[trade_date] = empty
            return empty.copy()

        strong_pool = current.loc[
            current["code"].notna()
            & current["name"].notna()
            & current["open"].notna()
            & current["pct_change"].notna()
            & current["return_3d"].notna()
            & current["turnover_3d_avg"].notna()
            & current["amount_3d_avg"].notna()
            & ~current["name"].astype(str).str.contains("ST", na=False)
            & (current["pct_change"] >= self.config.min_pct_change)
            & (current["pct_change"] <= self.config.max_pct_change)
            & (current["return_3d"] >= self.config.min_return_3d)
            & (current["return_3d"] <= self.config.max_return_3d)
            & (current["turnover_3d_avg"] >= self.config.min_turnover_3d)
            & (current["amount_3d_avg"] >= self.config.min_amount_3d)
            & (current["signal_intraday_return"] >= self.config.min_signal_intraday_return)
            & (current["close_position"] >= self.config.min_close_position)
            & current["board_tags"].map(bool)
        ].copy()
        if strong_pool.empty:
            empty = self._empty_scores()
            self._score_cache[trade_date] = empty
            return empty.copy()

        board_ranked = self._build_board_rank_frame(strong_pool)
        if board_ranked.empty:
            empty = self._empty_scores()
            self._score_cache[trade_date] = empty
            return empty.copy()

        board_summary = (
            board_ranked[
                ["board_type", "board_name", "board_heat", "board_strength_count", "board_limit_like_count"]
            ]
            .drop_duplicates(["board_type", "board_name"])
            .sort_values(["board_heat", "board_limit_like_count"], ascending=[False, False], kind="mergesort")
            .head(self.config.top_board_count)
            .copy()
        )
        board_summary["mainline_board"] = True
        board_ranked = board_ranked.merge(
            board_summary[["board_type", "board_name", "mainline_board"]],
            on=["board_type", "board_name"],
            how="left",
        )
        board_ranked = board_ranked.loc[board_ranked["mainline_board"].eq(True)].copy()
        if board_ranked.empty:
            empty = self._empty_scores()
            self._score_cache[trade_date] = empty
            return empty.copy()

        board_ranked["board_combo_score"] = board_ranked["board_heat"] + board_ranked["leader_score"] * 10
        best_board = (
            board_ranked.sort_values(["code", "board_combo_score"], ascending=[True, False], kind="mergesort")
            .drop_duplicates("code")
            .reset_index(drop=True)
        )

        candidates = strong_pool.merge(
            best_board[
                [
                    "code",
                    "board_type",
                    "board_name",
                    "board_heat",
                    "leader_score",
                    "pct_rank",
                    "amount_rank",
                    "turnover_rank",
                    "board_strength_count",
                    "board_limit_like_count",
                ]
            ],
            on="code",
            how="inner",
        )
        candidates = candidates.loc[
            (candidates["board_heat"] >= self.config.min_board_heat)
            & (candidates["leader_score"] >= self.config.min_leader_score)
            & (candidates["pct_rank"] >= self.config.min_pct_rank)
            & (candidates["amount_rank"] >= self.config.min_amount_rank)
            & (candidates["turnover_rank"] >= self.config.min_turnover_rank)
            & (candidates["board_strength_count"] >= self.config.min_board_strength_count)
            & (candidates["board_limit_like_count"] >= self.config.min_board_limit_like_count)
        ].copy()
        if candidates.empty:
            empty = self._empty_scores()
            self._score_cache[trade_date] = empty
            return empty.copy()

        candidates["overheat_penalty"] = (
            candidates["pct_change"].sub(12).clip(lower=0) * 1.8
            + candidates["return_3d"].sub(0.26).clip(lower=0) * 55
        )
        candidates = candidates.loc[candidates["overheat_penalty"] <= self.config.max_overheat_penalty].copy()
        if candidates.empty:
            empty = self._empty_scores()
            self._score_cache[trade_date] = empty
            return empty.copy()

        candidates["mainline_score"] = candidates["board_heat"] * 0.40 + candidates["board_limit_like_count"] * 1.4
        candidates["identity_score"] = candidates["leader_score"] * 22 + candidates["pct_rank"] * 9 + candidates["amount_rank"] * 9
        candidates["acceptance_score"] = (
            candidates["close_position"] * 6
            + candidates["signal_intraday_return"].clip(lower=0, upper=0.12) * 35
            + candidates["amount_3d_avg"].clip(lower=0, upper=2_000_000_000.0) / 350_000_000.0
        )
        candidates["score"] = (
            candidates["mainline_score"] * 0.35
            + candidates["identity_score"] * 0.45
            + candidates["acceptance_score"] * 0.20
            - candidates["overheat_penalty"]
        )
        candidates["reason"] = candidates.apply(self._build_reason_text, axis=1)

        result = candidates[
            [
                "code",
                "name",
                "score",
                "reason",
                "board_type",
                "board_name",
                "board_heat",
                "leader_score",
                "pct_rank",
                "amount_rank",
                "turnover_rank",
                "pct_change",
                "signal_intraday_return",
                "close_position",
                "return_2d",
                "return_3d",
                "return_5d",
                "turnover_3d_avg",
                "amount_3d_avg",
                "board_strength_count",
                "board_limit_like_count",
                "overheat_penalty",
                "mainline_score",
                "identity_score",
                "acceptance_score",
            ]
        ].reset_index(drop=True)
        self._score_cache[trade_date] = result
        return result.copy()

    def _build_current_frame(self, bundle: DailyReplayBundle) -> pd.DataFrame:
        trade_date = pd.Timestamp(bundle.trade_date)
        feature_slice = self.stock_features.loc[
            self.stock_features["date"] == trade_date,
            ["code", "return_2d", "return_3d", "return_5d", "turnover_3d_avg", "amount_3d_avg"],
        ].copy()
        if feature_slice.empty:
            return pd.DataFrame()

        snapshot = bundle.snapshot.copy()
        labels = bundle.labels[["code", "industry_blocks", "concept_blocks"]].copy()
        current = snapshot.merge(feature_slice, on="code", how="left").merge(labels, on="code", how="left")
        current["pct_change"] = pd.to_numeric(current["pct_change"], errors="coerce")
        current["open"] = pd.to_numeric(current["open"], errors="coerce")
        current["high"] = pd.to_numeric(current["high"], errors="coerce")
        current["low"] = pd.to_numeric(current["low"], errors="coerce")
        current["latest"] = pd.to_numeric(current["latest"], errors="coerce")
        current["signal_intraday_return"] = current["latest"] / current["open"] - 1.0
        current["close_position"] = (current["latest"] - current["low"]) / (current["high"] - current["low"])
        current["close_position"] = current["close_position"].replace([float("inf"), -float("inf")], pd.NA).fillna(0.5)
        current["concept_list"] = current["concept_blocks"].map(_split_boards)
        current["industry_list"] = current["industry_blocks"].map(_split_boards)
        current["board_tags"] = current.apply(
            lambda row: [("industry", item) for item in row["industry_list"]]
            + [("concept", item) for item in row["concept_list"]],
            axis=1,
        )
        return current

    def _build_board_rank_frame(self, daily_frame: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for row in daily_frame.to_dict("records"):
            for board_type, board_name in row["board_tags"]:
                rows.append(
                    {
                        "code": row["code"],
                        "name": row["name"],
                        "board_type": board_type,
                        "board_name": board_name,
                        "pct_change": row["pct_change"],
                        "amount_3d_avg": row["amount_3d_avg"],
                        "turnover_3d_avg": row["turnover_3d_avg"],
                    }
                )
        if not rows:
            return pd.DataFrame()

        board_df = pd.DataFrame(rows).merge(self.board_meta, on=["board_name", "board_type"], how="left")
        board_df["member_count"] = board_df["member_count"].fillna(0)
        board_stats = pd.DataFrame(
            [
                {"board_type": board_type, "board_name": board_name, **self._summarize_board(group).to_dict()}
                for (board_type, board_name), group in board_df.groupby(["board_type", "board_name"])
            ]
        )
        board_df = board_df.merge(board_stats, on=["board_type", "board_name"], how="left")
        board_df["pct_rank"] = board_df.groupby(["board_type", "board_name"])["pct_change"].rank(method="dense", pct=True)
        board_df["amount_rank"] = board_df.groupby(["board_type", "board_name"])["amount_3d_avg"].rank(method="dense", pct=True)
        board_df["turnover_rank"] = board_df.groupby(["board_type", "board_name"])["turnover_3d_avg"].rank(method="dense", pct=True)
        board_df["leader_score"] = board_df["pct_rank"] * 0.42 + board_df["amount_rank"] * 0.43 + board_df["turnover_rank"] * 0.15
        return board_df

    def _summarize_board(self, group: pd.DataFrame) -> pd.Series:
        top_pct = group["pct_change"].nlargest(min(3, len(group))).mean()
        strong_count = int((group["pct_change"] >= 7.0).sum())
        limit_like_count = int((group["pct_change"] >= 9.5).sum())
        top_amount = group["amount_3d_avg"].nlargest(min(3, len(group))).sum()
        heat = float(top_pct) + strong_count * 1.1 + limit_like_count * 2.4 + min(top_amount / 1_000_000_000.0, 8.0)
        return pd.Series(
            {
                "board_heat": heat,
                "board_strength_count": strong_count,
                "board_limit_like_count": limit_like_count,
            }
        )

    def _build_reason_text(self, row: pd.Series) -> str:
        return (
            f"V3核心龙头:{row['board_name']}热度{row['board_heat']:.2f},"
            f"龙头分{row['leader_score']:.2f},"
            f"涨幅{row['pct_change']:.2f}%,"
            f"收盘位置{row['close_position']:.2f},"
            f"过热惩罚{row['overheat_penalty']:.2f}"
        )

    def _holding_days(self, entry_date: pd.Timestamp, trade_date: pd.Timestamp) -> int:
        start_idx = self.replay_engine._trading_date_to_index[pd.Timestamp(entry_date)]
        end_idx = self.replay_engine._trading_date_to_index[pd.Timestamp(trade_date)]
        return max(end_idx - start_idx, 0)
