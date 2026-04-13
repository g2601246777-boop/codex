from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .replay_engine import DailyReplayBundle, DailyReplayEngine


def _ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


@dataclass
class SimulatorConfig:
    initial_cash: float = 1_000_000.0
    commission_rate: float = 0.0003
    commission_min: float = 0.0
    stamp_duty_rate: float = 0.001
    slippage_rate: float = 0.0005


@dataclass
class PendingOrder:
    signal_date: pd.Timestamp
    execution_date: pd.Timestamp
    code: str
    side: str
    quantity: int | None = None
    weight: float | None = None
    reason: str = ""


@dataclass
class Position:
    code: str
    name: str
    quantity: int
    available_quantity: int
    avg_cost: float
    entry_date: pd.Timestamp
    last_buy_date: pd.Timestamp
    exit_signal_date: pd.Timestamp | None = None


class CandidateStrategyProtocol:
    requires_history = False
    hold_days = 3

    def generate_candidates(
        self,
        bundle: DailyReplayBundle,
        positions: dict[str, Position],
        pending_orders: list[PendingOrder],
    ) -> pd.DataFrame:
        raise NotImplementedError

    def should_exit(
        self,
        trade_date: pd.Timestamp,
        position: Position,
        bundle: DailyReplayBundle,
    ) -> bool:
        return False


class FixedHoldEqualWeightStrategy:
    """Minimal placeholder strategy for pipeline validation, not a 龙头 strategy."""
    requires_history = False

    def __init__(self, hold_days: int = 3, max_new_positions: int = 3) -> None:
        self.hold_days = hold_days
        self.max_new_positions = max_new_positions

    def select_candidates(
        self,
        bundle: DailyReplayBundle,
        positions: dict[str, Position],
        pending_orders: list[PendingOrder],
    ) -> list[str]:
        candidate_df = self.generate_candidates(bundle, positions, pending_orders)
        return candidate_df["code"].tolist()

    def generate_candidates(
        self,
        bundle: DailyReplayBundle,
        positions: dict[str, Position],
        pending_orders: list[PendingOrder],
    ) -> pd.DataFrame:
        blocked_codes = {order.code for order in pending_orders if order.side == "buy"}
        blocked_codes.update(positions.keys())
        snapshot = bundle.snapshot.copy()
        labels = bundle.labels[["code", "industry_blocks", "concept_blocks"]]
        snapshot = snapshot.merge(labels, on="code", how="left")
        candidates = snapshot.loc[
            snapshot["code"].notna()
            & snapshot["open"].notna()
            & snapshot["name"].notna()
            & ~snapshot["name"].astype(str).str.contains("ST", na=False)
            & ~snapshot["code"].isin(blocked_codes)
        ].sort_values(["code"], kind="mergesort")
        candidates = candidates.head(self.max_new_positions).copy()
        candidates["score"] = 1.0
        candidates["strategy_tag"] = "placeholder_equal_weight"
        return candidates[["code", "name", "score", "strategy_tag"]]

    def should_exit(
        self,
        trade_date: pd.Timestamp,
        position: Position,
        bundle: DailyReplayBundle,
    ) -> bool:
        return self._holding_days(position.entry_date, trade_date) >= self.hold_days

    @staticmethod
    def _holding_days(entry_date: pd.Timestamp, trade_date: pd.Timestamp) -> int:
        return max((pd.Timestamp(trade_date) - pd.Timestamp(entry_date)).days, 0)


class DailySimulator:
    def __init__(
        self,
        replay_engine: DailyReplayEngine,
        strategy: FixedHoldEqualWeightStrategy,
        config: SimulatorConfig | None = None,
    ) -> None:
        self.replay_engine = replay_engine
        self.strategy = strategy
        self.config = config or SimulatorConfig()
        self.trades: list[dict[str, object]] = []
        self.position_rows: list[dict[str, object]] = []
        self.equity_rows: list[dict[str, object]] = []
        self.candidate_rows: list[dict[str, object]] = []
        self.pending_orders: list[PendingOrder] = []
        self.positions: dict[str, Position] = {}
        self.cash = self.config.initial_cash

    def run(
        self,
        start_date: str,
        end_date: str,
        ledger_dir: str | Path = "ledger",
    ) -> dict[str, object]:
        trading_dates = self.replay_engine.list_trading_dates(start_date=start_date, end_date=end_date)

        for trade_date in trading_dates:
            trade_date = pd.Timestamp(trade_date)
            day_bars = self.replay_engine.get_day_bars(trade_date)
            bar_map = day_bars.set_index("code")

            self._refresh_t1_availability(trade_date)
            self._execute_orders(trade_date, bar_map)
            self._mark_positions(trade_date, bar_map)

            include_history = bool(getattr(self.strategy, "requires_history", False))
            bundle = self.replay_engine.get_bundle(trade_date, include_history=include_history)
            self._schedule_exit_orders(trade_date, bundle)

            next_trade_date = self.replay_engine.get_next_trading_date(trade_date)
            if next_trade_date is not None:
                candidate_df = self._generate_candidates(bundle)
                self._record_candidates(trade_date, next_trade_date, candidate_df)
                self._schedule_entry_orders(trade_date, next_trade_date, candidate_df)

            self._record_daily_equity(trade_date, bar_map)

        result = self._write_ledgers(ledger_dir)
        return result

    def _generate_candidates(self, bundle: DailyReplayBundle) -> pd.DataFrame:
        if hasattr(self.strategy, "generate_candidates"):
            candidate_df = self.strategy.generate_candidates(bundle, self.positions, self.pending_orders)
        else:
            codes = self.strategy.select_candidates(bundle, self.positions, self.pending_orders)
            candidate_df = pd.DataFrame({"code": codes})
        if candidate_df is None or candidate_df.empty:
            return pd.DataFrame(columns=["code", "score", "reason"])
        candidate_df = candidate_df.copy()
        if "score" not in candidate_df.columns:
            candidate_df["score"] = 1.0
        if "reason" not in candidate_df.columns:
            candidate_df["reason"] = ""
        return candidate_df

    def _record_candidates(
        self,
        trade_date: pd.Timestamp,
        next_trade_date: pd.Timestamp,
        candidate_df: pd.DataFrame,
    ) -> None:
        if candidate_df.empty:
            return
        for row in candidate_df.to_dict("records"):
            record = {"signal_date": trade_date.strftime("%Y-%m-%d"), "execution_date": next_trade_date.strftime("%Y-%m-%d")}
            record.update(row)
            self.candidate_rows.append(record)

    def _refresh_t1_availability(self, trade_date: pd.Timestamp) -> None:
        for position in self.positions.values():
            if position.last_buy_date < trade_date:
                position.available_quantity = position.quantity

    def _execute_orders(self, trade_date: pd.Timestamp, bar_map: pd.DataFrame) -> None:
        todays_orders = [order for order in self.pending_orders if order.execution_date == trade_date]
        remaining_orders = [order for order in self.pending_orders if order.execution_date != trade_date]

        buy_orders = [order for order in todays_orders if order.side == "buy"]
        sell_orders = [order for order in todays_orders if order.side == "sell"]

        for order in sell_orders:
            executed = self._execute_sell_order(trade_date, order, bar_map)
            if not executed:
                next_trade_date = self.replay_engine.get_next_trading_date(trade_date)
                if next_trade_date is not None:
                    remaining_orders.append(
                        PendingOrder(
                            signal_date=order.signal_date,
                            execution_date=next_trade_date,
                            code=order.code,
                            side=order.side,
                            quantity=order.quantity,
                            weight=order.weight,
                            reason=order.reason,
                        )
                    )

        if buy_orders:
            cash_budget = self.cash
            weight = 1.0 / len(buy_orders)
            for order in buy_orders:
                order.weight = weight
                executed = self._execute_buy_order(trade_date, order, bar_map, cash_budget * weight)
                if not executed:
                    next_trade_date = self.replay_engine.get_next_trading_date(trade_date)
                    if next_trade_date is not None:
                        remaining_orders.append(
                            PendingOrder(
                                signal_date=order.signal_date,
                                execution_date=next_trade_date,
                                code=order.code,
                                side=order.side,
                                quantity=order.quantity,
                                weight=order.weight,
                                reason=order.reason,
                            )
                        )

        self.pending_orders = remaining_orders

    def _execute_buy_order(self, trade_date: pd.Timestamp, order: PendingOrder, bar_map: pd.DataFrame, budget: float) -> bool:
        if order.code not in bar_map.index:
            return False
        bar = bar_map.loc[order.code]
        if pd.isna(bar["open"]) or float(bar["open"]) <= 0:
            return False

        price = float(bar["open"]) * (1 + self.config.slippage_rate)
        quantity = int(budget // (price * 100)) * 100
        if quantity <= 0:
            return False

        gross_amount = price * quantity
        commission = max(gross_amount * self.config.commission_rate, self.config.commission_min)
        total_cost = gross_amount + commission
        if total_cost > self.cash:
            quantity = int(self.cash // (price * 100)) * 100
            if quantity <= 0:
                return False
            gross_amount = price * quantity
            commission = max(gross_amount * self.config.commission_rate, self.config.commission_min)
            total_cost = gross_amount + commission
            if total_cost > self.cash:
                return False

        self.cash -= total_cost
        position = self.positions.get(order.code)
        if position is None:
            position = Position(
                code=order.code,
                name=str(bar["name"]),
                quantity=quantity,
                available_quantity=0,
                avg_cost=total_cost / quantity,
                entry_date=trade_date,
                last_buy_date=trade_date,
            )
            self.positions[order.code] = position
        else:
            new_qty = position.quantity + quantity
            position.avg_cost = ((position.avg_cost * position.quantity) + total_cost) / new_qty
            position.quantity = new_qty
            position.available_quantity = 0
            position.last_buy_date = trade_date
            position.name = str(bar["name"])

        self.trades.append(
            {
                "signal_date": order.signal_date.strftime("%Y-%m-%d"),
                "trade_date": trade_date.strftime("%Y-%m-%d"),
                "code": order.code,
                "name": str(bar["name"]),
                "side": "buy",
                "quantity": quantity,
                "price": round(price, 6),
                "gross_amount": round(gross_amount, 6),
                "commission": round(commission, 6),
                "stamp_duty": 0.0,
                "slippage_rate": self.config.slippage_rate,
                "net_cash_flow": round(-total_cost, 6),
                "reason": order.reason,
            }
        )
        return True

    def _execute_sell_order(self, trade_date: pd.Timestamp, order: PendingOrder, bar_map: pd.DataFrame) -> bool:
        position = self.positions.get(order.code)
        if position is None or position.available_quantity <= 0:
            return False
        if order.code not in bar_map.index:
            return False

        bar = bar_map.loc[order.code]
        if pd.isna(bar["open"]) or float(bar["open"]) <= 0:
            return False

        quantity = position.available_quantity if order.quantity is None else min(order.quantity, position.available_quantity)
        if quantity <= 0:
            return False

        price = float(bar["open"]) * (1 - self.config.slippage_rate)
        gross_amount = price * quantity
        commission = max(gross_amount * self.config.commission_rate, self.config.commission_min)
        stamp_duty = gross_amount * self.config.stamp_duty_rate
        net_proceeds = gross_amount - commission - stamp_duty

        self.cash += net_proceeds
        position.quantity -= quantity
        position.available_quantity -= quantity
        if position.quantity <= 0:
            del self.positions[order.code]
        else:
            position.exit_signal_date = None

        self.trades.append(
            {
                "signal_date": order.signal_date.strftime("%Y-%m-%d"),
                "trade_date": trade_date.strftime("%Y-%m-%d"),
                "code": order.code,
                "name": str(bar["name"]),
                "side": "sell",
                "quantity": quantity,
                "price": round(price, 6),
                "gross_amount": round(gross_amount, 6),
                "commission": round(commission, 6),
                "stamp_duty": round(stamp_duty, 6),
                "slippage_rate": self.config.slippage_rate,
                "net_cash_flow": round(net_proceeds, 6),
                "reason": order.reason,
            }
        )
        return True

    def _mark_positions(self, trade_date: pd.Timestamp, bar_map: pd.DataFrame) -> None:
        for code, position in self.positions.items():
            if code not in bar_map.index:
                continue
            bar = bar_map.loc[code]
            close_price = float(bar["close"])
            market_value = close_price * position.quantity
            self.position_rows.append(
                {
                    "trade_date": trade_date.strftime("%Y-%m-%d"),
                    "code": code,
                    "name": position.name,
                    "quantity": position.quantity,
                    "available_quantity": position.available_quantity,
                    "avg_cost": round(position.avg_cost, 6),
                    "close": round(close_price, 6),
                    "market_value": round(market_value, 6),
                    "unrealized_pnl": round((close_price - position.avg_cost) * position.quantity, 6),
                    "entry_date": position.entry_date.strftime("%Y-%m-%d"),
                    "holding_days": self._holding_days(position.entry_date, trade_date),
                }
            )

    def _schedule_exit_orders(self, trade_date: pd.Timestamp, bundle: DailyReplayBundle) -> None:
        next_trade_date = self.replay_engine.get_next_trading_date(trade_date)
        if next_trade_date is None:
            return
        for position in self.positions.values():
            if position.exit_signal_date is not None:
                continue
            should_exit = False
            if hasattr(self.strategy, "should_exit"):
                should_exit = bool(self.strategy.should_exit(trade_date, position, bundle))
            else:
                should_exit = self._holding_days(position.entry_date, trade_date) >= self.strategy.hold_days
            if should_exit:
                self.pending_orders.append(
                    PendingOrder(
                        signal_date=trade_date,
                        execution_date=next_trade_date,
                        code=position.code,
                        side="sell",
                        quantity=position.quantity,
                        reason=f"{type(self.strategy).__name__}_exit",
                    )
                )
                position.exit_signal_date = trade_date

    def _schedule_entry_orders(self, trade_date: pd.Timestamp, next_trade_date: pd.Timestamp, candidate_df: pd.DataFrame) -> None:
        if candidate_df.empty:
            return
        weight = 1.0 / len(candidate_df)
        for row in candidate_df.to_dict("records"):
            self.pending_orders.append(
                PendingOrder(
                    signal_date=trade_date,
                    execution_date=next_trade_date,
                    code=row["code"],
                    side="buy",
                    weight=weight,
                    reason=str(row.get("reason", "")) or "candidate_entry",
                )
            )

    def _record_daily_equity(self, trade_date: pd.Timestamp, bar_map: pd.DataFrame) -> None:
        market_value = 0.0
        for code, position in self.positions.items():
            if code in bar_map.index:
                market_value += float(bar_map.loc[code, "close"]) * position.quantity
        total_equity = self.cash + market_value
        self.equity_rows.append(
            {
                "trade_date": trade_date.strftime("%Y-%m-%d"),
                "cash": round(self.cash, 6),
                "market_value": round(market_value, 6),
                "total_equity": round(total_equity, 6),
                "nav": round(total_equity / self.config.initial_cash, 6),
            }
        )

    def _write_ledgers(self, ledger_dir: str | Path) -> dict[str, object]:
        ledger_path = Path(ledger_dir)
        _ensure_directory(ledger_path)

        trades_df = pd.DataFrame(self.trades)
        positions_df = pd.DataFrame(self.position_rows)
        equity_df = pd.DataFrame(self.equity_rows)
        candidates_df = pd.DataFrame(self.candidate_rows)

        trades_df.to_csv(ledger_path / "trades.csv", index=False)
        positions_df.to_csv(ledger_path / "positions.csv", index=False)
        equity_df.to_csv(ledger_path / "equity_curve.csv", index=False)
        candidates_df.to_csv(ledger_path / "daily_candidates.csv", index=False)

        return {
            "trades": trades_df,
            "positions": positions_df,
            "equity_curve": equity_df,
            "daily_candidates": candidates_df,
        }

    def _holding_days(self, entry_date: pd.Timestamp, trade_date: pd.Timestamp) -> int:
        start_idx = self.replay_engine._trading_date_to_index[pd.Timestamp(entry_date)]
        end_idx = self.replay_engine._trading_date_to_index[pd.Timestamp(trade_date)]
        return max(end_idx - start_idx, 0)


def build_summary(trades_df: pd.DataFrame, equity_df: pd.DataFrame) -> dict[str, float]:
    if equity_df.empty:
        return {"total_trades": 0, "ending_nav": 1.0, "max_drawdown": 0.0, "win_rate": 0.0}

    curve = equity_df["nav"].cummax()
    drawdown = (equity_df["nav"] / curve) - 1
    round_trip = []
    open_positions: dict[str, list[dict[str, float]]] = {}
    for trade in trades_df.to_dict("records"):
        if trade["side"] == "buy":
            open_positions.setdefault(trade["code"], []).append(trade)
            continue
        buy_queue = open_positions.get(trade["code"], [])
        if not buy_queue:
            continue
        buy_trade = buy_queue.pop(0)
        pnl = float(trade["net_cash_flow"]) + float(buy_trade["net_cash_flow"])
        round_trip.append(pnl)

    wins = sum(1 for pnl in round_trip if pnl > 0)
    win_rate = wins / len(round_trip) if round_trip else 0.0
    return {
        "total_trades": int(len(trades_df)),
        "ending_nav": float(equity_df["nav"].iloc[-1]),
        "max_drawdown": float(drawdown.min()),
        "win_rate": float(win_rate),
    }


def build_round_trip_frame(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return pd.DataFrame(columns=["code", "buy_date", "sell_date", "holding_days", "pnl"])

    round_trips: list[dict[str, object]] = []
    open_positions: dict[str, list[dict[str, object]]] = {}
    for trade in trades_df.sort_values(["trade_date", "code", "side"], kind="mergesort").to_dict("records"):
        if trade["side"] == "buy":
            open_positions.setdefault(trade["code"], []).append(trade)
            continue
        buy_queue = open_positions.get(trade["code"], [])
        if not buy_queue:
            continue
        buy_trade = buy_queue.pop(0)
        buy_date = pd.Timestamp(buy_trade["trade_date"])
        sell_date = pd.Timestamp(trade["trade_date"])
        round_trips.append(
            {
                "code": trade["code"],
                "buy_date": buy_date.strftime("%Y-%m-%d"),
                "sell_date": sell_date.strftime("%Y-%m-%d"),
                "holding_days": max((sell_date - buy_date).days, 0),
                "pnl": float(trade["net_cash_flow"]) + float(buy_trade["net_cash_flow"]),
            }
        )
    return pd.DataFrame(round_trips)
