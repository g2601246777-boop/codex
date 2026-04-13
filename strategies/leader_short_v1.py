from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from engine.replay_engine import DailyReplayBundle, DailyReplayEngine
from engine.simulator import PendingOrder, Position


def _split_boards(value: object) -> list[str]:
    if pd.isna(value) or value is None:
        return []
    return [item.strip() for item in str(value).split('|') if item and item.strip()]


@dataclass
class LeaderShortV1Config:
    max_candidates: int = 3
    min_pct_change: float = 3.0
    min_return_3d: float = 0.04
    min_turnover_3d: float = 2.5
    min_amount_3d: float = 150_000_000.0
    min_board_heat: float = 4.5
    min_leader_score: float = 0.65
    hold_days: int = 3
    stop_loss_pct: float = -4.0
    board_cooldown_heat: float = 3.0


class LeaderShortV1Strategy:
    """
    龙头超短 V1.

    This version only uses daily bars and static board labels. It intentionally
    does not fake minute-level limit-up quality, auction strength, or intraday
    seal/reseal behavior. Those are explicit later upgrades.
    """

    requires_history = False

    def __init__(
        self,
        replay_engine: DailyReplayEngine,
        data_dir: str | Path = 'data/raw',
        config: LeaderShortV1Config | None = None,
    ) -> None:
        self.replay_engine = replay_engine
        self.data_dir = Path(data_dir)
        self.config = config or LeaderShortV1Config()
        self.hold_days = self.config.hold_days
        self.stock_features = self._build_stock_features(replay_engine.history)
        self.board_meta = self._load_board_meta()

    def _load_board_meta(self) -> pd.DataFrame:
        concept = pd.read_csv(self.data_dir / 'concept_members.csv', dtype=str)
        concept = concept.rename(columns={'concept_block': 'board_name'})
        concept['board_type'] = 'concept'

        industry = pd.read_csv(self.data_dir / 'industry_members.csv', dtype=str)
        industry = industry.rename(columns={'industry_block': 'board_name'})
        industry['board_type'] = 'industry'

        board_meta = pd.concat(
            [
                concept[['board_name', 'board_type', 'member_count']],
                industry[['board_name', 'board_type', 'member_count']],
            ],
            ignore_index=True,
        )
        board_meta['member_count'] = pd.to_numeric(board_meta['member_count'], errors='coerce').fillna(0)
        return board_meta.drop_duplicates(['board_name', 'board_type']).reset_index(drop=True)

    def _build_stock_features(self, history: pd.DataFrame) -> pd.DataFrame:
        feature_df = history[['date', 'code', 'close', 'pct_change', 'turnover_pct', 'amount']].copy()
        feature_df['pct_change'] = pd.to_numeric(feature_df['pct_change'], errors='coerce')
        feature_df['turnover_pct'] = pd.to_numeric(feature_df['turnover_pct'], errors='coerce')
        feature_df['amount'] = pd.to_numeric(feature_df['amount'], errors='coerce')

        grouped = feature_df.groupby('code', group_keys=False)
        feature_df['return_3d'] = grouped['close'].transform(lambda s: s / s.shift(3) - 1)
        feature_df['return_5d'] = grouped['close'].transform(lambda s: s / s.shift(5) - 1)
        feature_df['turnover_3d_avg'] = grouped['turnover_pct'].transform(lambda s: s.rolling(3, min_periods=2).mean())
        feature_df['amount_3d_avg'] = grouped['amount'].transform(lambda s: s.rolling(3, min_periods=2).mean())
        feature_df['pct_change_3d_avg'] = grouped['pct_change'].transform(lambda s: s.rolling(3, min_periods=2).mean())
        return feature_df

    def generate_candidates(
        self,
        bundle: DailyReplayBundle,
        positions: dict[str, Position],
        pending_orders: list[PendingOrder],
    ) -> pd.DataFrame:
        scored = self._score_trade_date(bundle)
        if scored.empty:
            return pd.DataFrame(columns=['code', 'name', 'score', 'reason'])

        blocked_codes = {order.code for order in pending_orders if order.side == 'buy'}
        blocked_codes.update(positions.keys())
        candidates = scored.loc[~scored['code'].isin(blocked_codes)].copy()
        if candidates.empty:
            return pd.DataFrame(columns=['code', 'name', 'score', 'reason'])

        candidates = candidates.sort_values(['score', 'pct_change', 'amount_3d_avg'], ascending=[False, False, False], kind='mergesort')
        return candidates.head(self.config.max_candidates).reset_index(drop=True)

    def _score_trade_date(self, bundle: DailyReplayBundle) -> pd.DataFrame:
        trade_date = pd.Timestamp(bundle.trade_date)
        feature_slice = self.stock_features.loc[
            self.stock_features['date'] == trade_date,
            ['code', 'return_3d', 'return_5d', 'turnover_3d_avg', 'amount_3d_avg', 'pct_change_3d_avg'],
        ].copy()
        if feature_slice.empty:
            return pd.DataFrame()

        snapshot = bundle.snapshot.copy()
        labels = bundle.labels[['code', 'industry_blocks', 'concept_blocks']].copy()
        current = snapshot.merge(feature_slice, on='code', how='left').merge(labels, on='code', how='left')
        current['pct_change'] = pd.to_numeric(current['pct_change'], errors='coerce')
        current['amount'] = pd.to_numeric(current['amount'], errors='coerce')
        current['concept_list'] = current['concept_blocks'].map(_split_boards)
        current['industry_list'] = current['industry_blocks'].map(_split_boards)
        current['board_tags'] = current.apply(
            lambda row: [('industry', item) for item in row['industry_list']] + [('concept', item) for item in row['concept_list']],
            axis=1,
        )

        filtered = current.loc[
            current['code'].notna()
            & current['name'].notna()
            & current['open'].notna()
            & current['pct_change'].notna()
            & current['return_3d'].notna()
            & current['amount_3d_avg'].notna()
            & current['turnover_3d_avg'].notna()
            & ~current['name'].astype(str).str.contains('ST', na=False)
            & (current['pct_change'] >= self.config.min_pct_change)
            & (current['return_3d'] >= self.config.min_return_3d)
            & (current['turnover_3d_avg'] >= self.config.min_turnover_3d)
            & (current['amount_3d_avg'] >= self.config.min_amount_3d)
            & current['board_tags'].map(bool)
        ].copy()
        if filtered.empty:
            return pd.DataFrame()

        board_ranked = self._build_board_rank_frame(filtered)
        if board_ranked.empty:
            return pd.DataFrame()

        board_ranked['board_combo_score'] = board_ranked['board_heat'] + board_ranked['leader_score'] * 5
        best_board = (
            board_ranked.sort_values(['code', 'board_combo_score'], ascending=[True, False], kind='mergesort')
            .drop_duplicates('code')
            .reset_index(drop=True)
        )

        candidates = filtered.merge(
            best_board[
                [
                    'code',
                    'board_type',
                    'board_name',
                    'board_heat',
                    'leader_score',
                    'board_strength_count',
                    'board_limit_like_count',
                ]
            ],
            on='code',
            how='inner',
        )
        candidates = candidates.loc[
            (candidates['board_heat'] >= self.config.min_board_heat)
            & (candidates['leader_score'] >= self.config.min_leader_score)
        ].copy()
        if candidates.empty:
            return pd.DataFrame()

        candidates['price_strength_score'] = (
            candidates['pct_change'].clip(lower=0, upper=10) * 1.2
            + candidates['return_3d'].clip(lower=0, upper=0.25) * 25
            + candidates['return_5d'].clip(lower=0, upper=0.4).fillna(0) * 12
        )
        candidates['liquidity_score'] = (
            candidates['turnover_3d_avg'].clip(lower=0, upper=20) / 2.5
            + candidates['amount_3d_avg'].clip(lower=0, upper=1_500_000_000.0) / 300_000_000.0
        )
        candidates['focus_score'] = candidates['board_heat'] + candidates['leader_score'] * 6
        candidates['score'] = (
            candidates['price_strength_score'] * 0.35
            + candidates['liquidity_score'] * 0.20
            + candidates['focus_score'] * 0.45
        )
        candidates['reason'] = candidates.apply(self._build_reason_text, axis=1)
        return candidates[
            [
                'code',
                'name',
                'score',
                'reason',
                'board_type',
                'board_name',
                'board_heat',
                'leader_score',
                'price_strength_score',
                'liquidity_score',
                'focus_score',
                'pct_change',
                'return_3d',
                'return_5d',
                'turnover_3d_avg',
                'amount_3d_avg',
                'board_strength_count',
                'board_limit_like_count',
            ]
        ].reset_index(drop=True)

    def _build_board_rank_frame(self, daily_frame: pd.DataFrame) -> pd.DataFrame:
        exploded_rows: list[dict[str, object]] = []
        for row in daily_frame.to_dict('records'):
            for board_type, board_name in row['board_tags']:
                exploded_rows.append(
                    {
                        'code': row['code'],
                        'name': row['name'],
                        'board_type': board_type,
                        'board_name': board_name,
                        'pct_change': row['pct_change'],
                        'amount_3d_avg': row['amount_3d_avg'],
                        'turnover_3d_avg': row['turnover_3d_avg'],
                    }
                )
        if not exploded_rows:
            return pd.DataFrame()

        board_df = pd.DataFrame(exploded_rows)
        board_df = board_df.merge(self.board_meta, on=['board_name', 'board_type'], how='left')
        board_df['member_count'] = board_df['member_count'].fillna(0)

        board_stats = pd.DataFrame(
            [
                {
                    'board_type': board_type,
                    'board_name': board_name,
                    **self._summarize_board(group).to_dict(),
                }
                for (board_type, board_name), group in board_df.groupby(['board_type', 'board_name'])
            ]
        )
        board_df = board_df.merge(board_stats, on=['board_type', 'board_name'], how='left')
        board_df['pct_rank'] = board_df.groupby(['board_type', 'board_name'])['pct_change'].rank(method='dense', pct=True)
        board_df['amount_rank'] = board_df.groupby(['board_type', 'board_name'])['amount_3d_avg'].rank(method='dense', pct=True)
        board_df['turnover_rank'] = board_df.groupby(['board_type', 'board_name'])['turnover_3d_avg'].rank(method='dense', pct=True)
        board_df['leader_score'] = board_df['pct_rank'] * 0.5 + board_df['amount_rank'] * 0.3 + board_df['turnover_rank'] * 0.2
        return board_df

    def _summarize_board(self, group: pd.DataFrame) -> pd.Series:
        top_pct = group['pct_change'].nlargest(min(3, len(group))).mean()
        strong_count = int((group['pct_change'] >= 7.0).sum())
        limit_like_count = int((group['pct_change'] >= 9.5).sum())
        heat = float(top_pct) + strong_count * 0.8 + limit_like_count * 1.5 + min(len(group), 6) * 0.2
        return pd.Series(
            {
                'board_heat': heat,
                'board_strength_count': strong_count,
                'board_limit_like_count': limit_like_count,
            }
        )

    def _build_reason_text(self, row: pd.Series) -> str:
        return (
            f"{row['board_name']}热度{row['board_heat']:.2f},"
            f"龙头分{row['leader_score']:.2f},"
            f"当日涨幅{row['pct_change']:.2f}%,"
            f"3日涨幅{row['return_3d'] * 100:.2f}%"
        )

    def should_exit(
        self,
        trade_date: pd.Timestamp,
        position: Position,
        bundle: DailyReplayBundle,
    ) -> bool:
        holding_days = self._holding_days(position.entry_date, trade_date)
        day_bar = bundle.snapshot.loc[bundle.snapshot['code'] == position.code]
        if day_bar.empty:
            return holding_days >= self.config.hold_days

        today = day_bar.iloc[0]
        if pd.notna(today.get('pct_change')) and float(today['pct_change']) <= self.config.stop_loss_pct:
            return True

        scored = self._score_trade_date(bundle)
        row = scored.loc[scored['code'] == position.code]
        if not row.empty and float(row.iloc[0]['board_heat']) <= self.config.board_cooldown_heat and holding_days >= 1:
            return True
        return holding_days >= self.config.hold_days

    def _holding_days(self, entry_date: pd.Timestamp, trade_date: pd.Timestamp) -> int:
        start_idx = self.replay_engine._trading_date_to_index[pd.Timestamp(entry_date)]
        end_idx = self.replay_engine._trading_date_to_index[pd.Timestamp(trade_date)]
        return max(end_idx - start_idx, 0)
