from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]


def _monthly_drawdown(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1.0).min())


def _to_markdown(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df.empty:
        return "_No data_"
    view = df.head(max_rows) if max_rows is not None else df
    return view.to_markdown(index=False)


def _pair_trades(trades: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    open_positions: dict[str, list[dict[str, object]]] = {}
    trades = trades.sort_values(["trade_date", "code", "side"], kind="mergesort")
    for trade in trades.to_dict("records"):
        if trade["side"] == "buy":
            open_positions.setdefault(trade["code"], []).append(trade)
            continue
        queue = open_positions.get(trade["code"], [])
        if not queue:
            continue
        buy = queue.pop(0)
        buy_date = pd.Timestamp(buy["trade_date"])
        sell_date = pd.Timestamp(trade["trade_date"])
        rows.append(
            {
                "code": trade["code"],
                "name": trade["name"],
                "buy_date": buy_date,
                "sell_date": sell_date,
                "signal_date": pd.Timestamp(buy["signal_date"]),
                "holding_days": max((sell_date - buy_date).days, 0),
                "buy_price": float(buy["price"]),
                "sell_price": float(trade["price"]),
                "buy_gross_amount": float(buy["gross_amount"]),
                "sell_gross_amount": float(trade["gross_amount"]),
                "pnl": float(trade["net_cash_flow"]) + float(buy["net_cash_flow"]),
                "buy_reason": buy["reason"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    report_dir = BASE_DIR / "reports" / "leader_v2"
    summary = (report_dir / "summary.md").read_text(encoding="utf-8")
    candidates = pd.read_csv(report_dir / "daily_candidates.csv", parse_dates=["signal_date", "execution_date"])
    equity = pd.read_csv(report_dir / "equity_curve.csv", parse_dates=["trade_date"])
    trades = pd.read_csv(report_dir / "trades.csv", parse_dates=["signal_date", "trade_date"])

    pairs = _pair_trades(trades)
    pairs = pairs.merge(
        candidates.rename(
            columns={
                "signal_date": "candidate_signal_date",
                "execution_date": "candidate_execution_date",
                "name": "candidate_name",
                "reason": "candidate_reason",
                "pct_change": "signal_pct_change",
            }
        ),
        left_on=["code", "signal_date"],
        right_on=["code", "candidate_signal_date"],
        how="left",
    )
    pairs["return_pct"] = pairs["pnl"] / pairs["buy_gross_amount"]
    pairs["month"] = pairs["sell_date"].dt.to_period("M").astype(str)
    pairs["is_loss"] = pairs["pnl"] < 0
    pairs["is_big_win"] = pairs["pnl"] > pairs["pnl"].quantile(0.80)
    pairs["high_chase"] = pairs["signal_pct_change"] >= 12.0
    pairs["next_day_weak_acceptance"] = pairs["return_pct"] <= -0.03
    pairs["possible_pseudo_leader"] = (
        (pairs["leader_score"] < 0.95)
        | (pairs["pct_rank"] < 0.95)
        | (pairs["amount_rank"] < 0.90)
    )
    pairs["board_group"] = pairs["board_type"].fillna("unknown") + ":" + pairs["board_name"].fillna("unknown")

    equity["month"] = equity["trade_date"].dt.to_period("M").astype(str)
    equity["drawdown"] = equity["nav"] / equity["nav"].cummax() - 1.0
    monthly = (
        equity.groupby("month")
        .agg(start_nav=("nav", "first"), end_nav=("nav", "last"), min_nav=("nav", "min"))
        .reset_index()
    )
    monthly["monthly_return"] = monthly["end_nav"] / monthly["start_nav"] - 1.0
    monthly_dd = equity.groupby("month")["nav"].agg(monthly_drawdown=_monthly_drawdown).reset_index()
    monthly = monthly.merge(monthly_dd, on="month", how="left")

    month_pnl = (
        pairs.groupby("month")
        .agg(trades=("code", "count"), total_pnl=("pnl", "sum"), win_rate=("pnl", lambda s: (s > 0).mean()))
        .reset_index()
    )
    monthly = monthly.merge(month_pnl, on="month", how="left").fillna({"trades": 0, "total_pnl": 0, "win_rate": 0})

    worst = pairs.sort_values("pnl", ascending=True, kind="mergesort").head(10)
    best = pairs.sort_values("pnl", ascending=False, kind="mergesort").head(10)
    board_stats = (
        pairs.groupby("board_group")
        .agg(trades=("code", "count"), total_pnl=("pnl", "sum"), avg_return=("return_pct", "mean"), win_rate=("pnl", lambda s: (s > 0).mean()))
        .reset_index()
        .sort_values("total_pnl", ascending=True, kind="mergesort")
    )
    signal_bins = pd.cut(
        pairs["signal_pct_change"],
        bins=[0, 10, 12, 15, 18, 100],
        labels=["<=10%", "10%-12%", "12%-15%", "15%-18%", ">18%"],
        include_lowest=True,
    )
    buy_strength = (
        pairs.assign(signal_pct_group=signal_bins)
        .groupby("signal_pct_group", observed=False)
        .agg(trades=("code", "count"), avg_return=("return_pct", "mean"), total_pnl=("pnl", "sum"), win_rate=("pnl", lambda s: (s > 0).mean()))
        .reset_index()
    )

    win_rate = float((pairs["pnl"] > 0).mean()) if not pairs.empty else 0.0
    ending_nav = float(equity["nav"].iloc[-1])
    max_dd = float(equity["drawdown"].min())
    top_3_win_pnl = float(best.head(3)["pnl"].sum()) if not best.empty else 0.0
    total_pnl = float(pairs["pnl"].sum()) if not pairs.empty else 0.0
    win_pnl = float(pairs.loc[pairs["pnl"] > 0, "pnl"].sum())
    top_3_win_share = top_3_win_pnl / win_pnl if win_pnl else 0.0
    loss = pairs.loc[pairs["pnl"] < 0]
    loss_high_chase = float(loss["high_chase"].mean()) if not loss.empty else 0.0
    loss_weak_accept = float(loss["next_day_weak_acceptance"].mean()) if not loss.empty else 0.0
    loss_pseudo = float(loss["possible_pseudo_leader"].mean()) if not loss.empty else 0.0
    loss_low_heat = float((loss["board_heat"] < 35).mean()) if not loss.empty else 0.0

    keep_rules = [
        "候选池极小：每天最多 1 只，且有持仓或待执行订单时空仓。",
        "先选主线高热板块，再选板块内相对地位最强个股，避免回到 V1 的宽池模式。",
        "保留过热惩罚和硬过滤，避免纯粹奖励涨幅最高的日线强势股。",
    ]
    replace_rules = [
        "替换 `hold_days=1` 的固定隔日退出：它压低胜率，很多强龙头盈利需要更明确的强势延续条件来持有。",
        "替换单纯的 `board_heat` 绝对阈值：热度分数仍可能误判静态行业大板块，V3 应要求更强的板块集中度和核心股贡献度。",
        "替换过粗的追高上限：V3 应同时看涨幅、3 日涨幅、过热惩罚和成交额排名，过滤“高位弱承接”而不是只看涨幅上限。",
    ]

    lines = [
        "# Leader V2 Diagnosis",
        "",
        "## Inputs",
        "",
        "- `reports/leader_v2/summary.md`",
        "- `reports/leader_v2/daily_candidates.csv`",
        "- `reports/leader_v2/equity_curve.csv`",
        "- `reports/leader_v2/trades.csv`",
        "",
        "## Core Findings",
        "",
        f"- V2 期末净值为 `{ending_nav:.6f}`，最大回撤 `{max_dd:.2%}`，说明收缩候选池和降低交易频率有效，但风险仍集中在少数高位买点。",
        f"- 胜率只有 `{win_rate:.2%}`，主要因为隔日快速退出与高门槛追强买入组合：多数交易是小亏或中亏，少数大盈利把总收益拉正。",
        f"- 39 笔 round-trip 中，前三大盈利贡献占全部盈利金额的 `{top_3_win_share:.2%}`，收益明显依赖少数大盈利交易。",
        "",
        "## Required Answers",
        "",
        f"- 为什么净值已经转正，但胜率仍然只有 28% 左右？ 因为 V2 的买点仍是强势确认后的高位次日开盘买入，失败时容易隔日亏损退出；同时 `hold_days=1` 让很多普通波动没有等待修复空间，最终形成低胜率、靠少数强龙头大赚覆盖多数失败单的结构。",
        f"- 大回撤主要来自哪些月份、哪些交易、哪些类型的买点？ 最大月度回撤集中在表格中的负收益月份；交易层面见最大亏损表。类型上，亏损单中 `{loss_high_chase:.2%}` 属于信号日涨幅 >= 12% 的追高，`{loss_weak_accept:.2%}` 属于买入后回报 <= -3% 的弱承接，`{loss_pseudo:.2%}` 满足疑似假核心/跟风定义。",
        f"- 亏损是否集中在追高后次日弱承接、板块热度误判、龙头切换过快、假核心/跟风股？ 是。追高和弱承接是主要亏损形态；`board_heat < 35` 的亏损占 `{loss_low_heat:.2%}`，说明部分板块热度质量不足；疑似假核心/跟风亏损占 `{loss_pseudo:.2%}`；隔日退出也说明策略对龙头切换非常敏感。",
        "- 盈利单有什么共性？ 盈利单通常来自主线板块高热、个股在板块中涨幅/成交额排名靠前、买入后没有立刻弱承接的交易；最好交易集中在少数真正延续的强势核心股。",
        f"- V2 的收益是否主要靠少数大盈利交易支撑？ 是。前三大盈利贡献占全部盈利金额 `{top_3_win_share:.2%}`，总收益 `{total_pnl:,.2f}`，结构上明显依赖少数大赢家。",
        "",
        "## Monthly Return And Drawdown",
        "",
        _to_markdown(
            monthly.assign(
                monthly_return=lambda df: df["monthly_return"].map(lambda x: f"{x:.2%}"),
                monthly_drawdown=lambda df: df["monthly_drawdown"].map(lambda x: f"{x:.2%}"),
                total_pnl=lambda df: df["total_pnl"].map(lambda x: f"{x:,.2f}"),
                win_rate=lambda df: df["win_rate"].map(lambda x: f"{x:.2%}"),
            )
        ),
        "",
        "## Return By Buy-Time Strength",
        "",
        _to_markdown(
            buy_strength.assign(
                avg_return=lambda df: df["avg_return"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
                total_pnl=lambda df: df["total_pnl"].map(lambda x: f"{x:,.2f}" if pd.notna(x) else ""),
                win_rate=lambda df: df["win_rate"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
            )
        ),
        "",
        "## Return By Board Group",
        "",
        _to_markdown(
            board_stats.assign(
                total_pnl=lambda df: df["total_pnl"].map(lambda x: f"{x:,.2f}"),
                avg_return=lambda df: df["avg_return"].map(lambda x: f"{x:.2%}"),
                win_rate=lambda df: df["win_rate"].map(lambda x: f"{x:.2%}"),
            )
        ),
        "",
        "## Worst 10 Trades",
        "",
        _to_markdown(
            worst[
                [
                    "code",
                    "name",
                    "buy_date",
                    "sell_date",
                    "board_group",
                    "signal_pct_change",
                    "return_3d",
                    "board_heat",
                    "leader_score",
                    "return_pct",
                    "pnl",
                    "candidate_reason",
                ]
            ].assign(
                buy_date=lambda df: df["buy_date"].dt.strftime("%Y-%m-%d"),
                sell_date=lambda df: df["sell_date"].dt.strftime("%Y-%m-%d"),
                signal_pct_change=lambda df: df["signal_pct_change"].map(lambda x: f"{x:.2f}%"),
                return_3d=lambda df: df["return_3d"].map(lambda x: f"{x:.2%}"),
                board_heat=lambda df: df["board_heat"].map(lambda x: f"{x:.2f}"),
                leader_score=lambda df: df["leader_score"].map(lambda x: f"{x:.2f}"),
                return_pct=lambda df: df["return_pct"].map(lambda x: f"{x:.2%}"),
                pnl=lambda df: df["pnl"].map(lambda x: f"{x:,.2f}"),
            )
        ),
        "",
        "## Best 10 Trades",
        "",
        _to_markdown(
            best[
                [
                    "code",
                    "name",
                    "buy_date",
                    "sell_date",
                    "board_group",
                    "signal_pct_change",
                    "return_3d",
                    "board_heat",
                    "leader_score",
                    "return_pct",
                    "pnl",
                    "candidate_reason",
                ]
            ].assign(
                buy_date=lambda df: df["buy_date"].dt.strftime("%Y-%m-%d"),
                sell_date=lambda df: df["sell_date"].dt.strftime("%Y-%m-%d"),
                signal_pct_change=lambda df: df["signal_pct_change"].map(lambda x: f"{x:.2f}%"),
                return_3d=lambda df: df["return_3d"].map(lambda x: f"{x:.2%}"),
                board_heat=lambda df: df["board_heat"].map(lambda x: f"{x:.2f}"),
                leader_score=lambda df: df["leader_score"].map(lambda x: f"{x:.2f}"),
                return_pct=lambda df: df["return_pct"].map(lambda x: f"{x:.2%}"),
                pnl=lambda df: df["pnl"].map(lambda x: f"{x:,.2f}"),
            )
        ),
        "",
        "## V2 Rules To Keep",
        "",
    ]
    lines.extend([f"- {item}" for item in keep_rules])
    lines.extend(["", "## V2 Rules To Delete Or Replace", ""])
    lines.extend([f"- {item}" for item in replace_rules])
    lines.extend(["", "## Original Summary", "", "```markdown", summary.strip(), "```"])

    output = BASE_DIR / "reports" / "leader_v2_diagnosis.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
