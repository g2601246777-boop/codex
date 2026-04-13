from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, **kwargs)


def _pair_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["code", "name", "buy_date", "sell_date", "pnl"])
    rows: list[dict[str, object]] = []
    open_positions: dict[str, list[dict[str, object]]] = {}
    for trade in trades.sort_values(["trade_date", "code", "side"], kind="mergesort").to_dict("records"):
        if trade["side"] == "buy":
            open_positions.setdefault(trade["code"], []).append(trade)
            continue
        queue = open_positions.get(trade["code"], [])
        if not queue:
            continue
        buy = queue.pop(0)
        rows.append(
            {
                "code": trade["code"],
                "name": trade["name"],
                "buy_date": pd.Timestamp(buy["trade_date"]),
                "sell_date": pd.Timestamp(trade["trade_date"]),
                "buy_price": float(buy["price"]),
                "sell_price": float(trade["price"]),
                "pnl": float(trade["net_cash_flow"]) + float(buy["net_cash_flow"]),
                "return_pct": (float(trade["net_cash_flow"]) + float(buy["net_cash_flow"])) / float(buy["gross_amount"]),
                "reason": buy.get("reason", ""),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a weekly diagnosis from the current ledger.")
    parser.add_argument("--end-date", default=None, help="Inclusive week end date. Defaults to latest ledger date.")
    parser.add_argument("--window", type=int, default=5, help="Number of trading rows to diagnose.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    equity = _read_csv(BASE_DIR / "ledger" / "equity_curve.csv", parse_dates=["trade_date"])
    trades = _read_csv(BASE_DIR / "ledger" / "trades.csv", parse_dates=["signal_date", "trade_date"])
    candidates = _read_csv(BASE_DIR / "ledger" / "daily_candidates.csv")
    if equity.empty:
        raise ValueError("ledger/equity_curve.csv is empty. Run scripts/daily_run.py first.")

    end_date = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(equity["trade_date"].max())
    equity = equity.loc[equity["trade_date"] <= end_date].copy()
    week_dates = equity["trade_date"].drop_duplicates().tail(args.window)
    week = equity.loc[equity["trade_date"].isin(week_dates)].copy()
    start_date = pd.Timestamp(week["trade_date"].min())
    week_trades = trades.loc[(trades["trade_date"] >= start_date) & (trades["trade_date"] <= end_date)].copy() if not trades.empty else trades
    pairs = _pair_trades(trades)
    week_pairs = pairs.loc[(pairs["sell_date"] >= start_date) & (pairs["sell_date"] <= end_date)].copy() if not pairs.empty else pairs

    week_return = float(week["nav"].iloc[-1] / week["nav"].iloc[0] - 1.0) if len(week) > 1 else 0.0
    week_drawdown = float((week["nav"] / week["nav"].cummax() - 1.0).min()) if not week.empty else 0.0
    week_pnl = float(week_pairs["pnl"].sum()) if not week_pairs.empty else 0.0
    win_rate = float((week_pairs["pnl"] > 0).mean()) if not week_pairs.empty else 0.0
    candidate_count = len(candidates.loc[candidates["signal_date"].isin(week_dates.dt.strftime("%Y-%m-%d"))]) if not candidates.empty else 0

    worst = week_pairs.sort_values("pnl", ascending=True, kind="mergesort").head(5) if not week_pairs.empty else week_pairs
    best = week_pairs.sort_values("pnl", ascending=False, kind="mergesort").head(5) if not week_pairs.empty else week_pairs

    report_dir = BASE_DIR / "reports" / "weekly" / end_date.strftime("%Y-%m-%d")
    report_dir.mkdir(parents=True, exist_ok=True)
    if not week_trades.empty:
        week_trades.to_csv(report_dir / "weekly_trades.csv", index=False)
    if not week_pairs.empty:
        week_pairs.to_csv(report_dir / "weekly_round_trips.csv", index=False)

    lines = [
        "# Weekly Diagnosis",
        "",
        f"- Window: `{start_date.strftime('%Y-%m-%d')}` to `{end_date.strftime('%Y-%m-%d')}`",
        f"- Week return: `{week_return:.2%}`",
        f"- Week drawdown: `{week_drawdown:.2%}`",
        f"- Week round-trip PnL: `{week_pnl:.2f}`",
        f"- Week win rate: `{win_rate:.2%}`",
        f"- Week trade rows: `{len(week_trades)}`",
        f"- Week candidate rows: `{candidate_count}`",
        "",
        "## Diagnosis",
        "",
        "- If trade rows are high while candidate rows are broad, check for overtrading before any monthly upgrade.",
        "- If drawdown is concentrated in one or two losses, inspect weak next-day acceptance and pseudo-leader risk.",
        "- If there are no trades, keep current strategy unchanged; do not force a challenger just to increase activity.",
        "",
        "## Worst Trades",
        "",
        worst.to_markdown(index=False) if not worst.empty else "_No closed trades in this window_",
        "",
        "## Best Trades",
        "",
        best.to_markdown(index=False) if not best.empty else "_No closed trades in this window_",
    ]
    report = "\n".join(lines)
    (report_dir / "weekly_diagnosis.md").write_text(report, encoding="utf-8")
    (BASE_DIR / "reports" / "weekly_diagnosis_latest.md").write_text(report, encoding="utf-8")
    print(f"Wrote {report_dir / 'weekly_diagnosis.md'}")
    print(f"Wrote {BASE_DIR / 'reports' / 'weekly_diagnosis_latest.md'}")


if __name__ == "__main__":
    main()
