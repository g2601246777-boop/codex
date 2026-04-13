from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.simulator import build_round_trip_frame


def _monthly_drawdown(nav_series: pd.Series) -> float:
    running_max = nav_series.cummax()
    drawdown = nav_series / running_max - 1.0
    return float(drawdown.min())


def _format_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df.empty:
        return "_No data_"
    view = df.head(max_rows) if max_rows is not None else df
    return view.to_markdown(index=False)


def _bin_buy_strength(series: pd.Series) -> pd.Series:
    bins = [-100.0, 5.0, 7.0, 9.5, 12.0, 100.0]
    labels = ["<=5%", "5%-7%", "7%-9.5%", "9.5%-12%", ">12%"]
    return pd.cut(series, bins=bins, labels=labels, include_lowest=True)


def main() -> None:
    report_dir = BASE_DIR / "reports" / "leader_v1"
    report_path = BASE_DIR / "reports" / "leader_v1_diagnosis.md"

    summary_md = (report_dir / "summary.md").read_text(encoding="utf-8")
    eval_json = json.loads((BASE_DIR / "evals" / "strategy_eval.json").read_text(encoding="utf-8"))
    candidates = pd.read_csv(report_dir / "daily_candidates.csv")
    equity = pd.read_csv(report_dir / "equity_curve.csv")
    trades = pd.read_csv(report_dir / "trades.csv")

    candidates["signal_date"] = pd.to_datetime(candidates["signal_date"])
    candidates["execution_date"] = pd.to_datetime(candidates["execution_date"])
    equity["trade_date"] = pd.to_datetime(equity["trade_date"])
    equity["month"] = equity["trade_date"].dt.to_period("M").astype(str)
    equity["rolling_peak"] = equity["nav"].cummax()
    equity["drawdown"] = equity["nav"] / equity["rolling_peak"] - 1.0

    monthly = (
        equity.groupby("month")
        .agg(month_start_nav=("nav", "first"), month_end_nav=("nav", "last"), month_min_nav=("nav", "min"))
        .reset_index()
    )
    monthly["monthly_return"] = monthly["month_end_nav"] / monthly["month_start_nav"] - 1.0
    monthly_drawdown = equity.groupby("month")["nav"].agg(monthly_drawdown=_monthly_drawdown).reset_index()
    monthly = monthly.merge(monthly_drawdown, on="month", how="left")

    trade_dates = sorted(pd.to_datetime(trades["trade_date"]).drop_duplicates().tolist())
    trade_date_to_index = {pd.Timestamp(d): idx for idx, d in enumerate(trade_dates)}

    round_trips = build_round_trip_frame(trades)
    round_trips["buy_date"] = pd.to_datetime(round_trips["buy_date"])
    round_trips["sell_date"] = pd.to_datetime(round_trips["sell_date"])
    round_trips["holding_trading_days"] = round_trips.apply(
        lambda row: trade_date_to_index.get(pd.Timestamp(row["sell_date"]), 0)
        - trade_date_to_index.get(pd.Timestamp(row["buy_date"]), 0),
        axis=1,
    )

    buy_trades = trades.loc[trades["side"] == "buy", ["signal_date", "trade_date", "code", "price", "gross_amount", "reason"]].copy()
    buy_trades["signal_date"] = pd.to_datetime(buy_trades["signal_date"])
    buy_trades["trade_date"] = pd.to_datetime(buy_trades["trade_date"])
    buy_trades = buy_trades.rename(
        columns={
            "trade_date": "buy_trade_date",
            "price": "buy_price",
            "gross_amount": "buy_gross_amount",
            "reason": "buy_reason",
        }
    )
    sell_trades = trades.loc[trades["side"] == "sell", ["trade_date", "code", "price", "gross_amount", "reason"]].copy()
    sell_trades["trade_date"] = pd.to_datetime(sell_trades["trade_date"])
    sell_trades = sell_trades.rename(
        columns={
            "trade_date": "sell_trade_date",
            "price": "sell_price",
            "gross_amount": "sell_gross_amount",
            "reason": "sell_reason",
        }
    )

    round_trips = round_trips.merge(
        buy_trades,
        left_on=["code", "buy_date"],
        right_on=["code", "buy_trade_date"],
        how="left",
    ).merge(
        sell_trades,
        left_on=["code", "sell_date"],
        right_on=["code", "sell_trade_date"],
        how="left",
    )

    candidate_cols = [
        "signal_date",
        "execution_date",
        "code",
        "name",
        "score",
        "reason",
        "board_type",
        "board_name",
        "board_heat",
        "leader_score",
        "pct_change",
        "return_3d",
        "turnover_3d_avg",
        "amount_3d_avg",
    ]
    round_trips = round_trips.merge(
        candidates[candidate_cols].rename(
            columns={
                "signal_date": "buy_signal_date",
                "execution_date": "buy_trade_date_text",
                "reason": "candidate_reason",
                "pct_change": "buy_signal_pct_change",
            }
        ),
        left_on=["code", "signal_date"],
        right_on=["code", "buy_signal_date"],
        how="left",
    )
    round_trips["return_pct"] = round_trips["pnl"] / round_trips["buy_gross_amount"]
    round_trips["month"] = round_trips["sell_date"].dt.to_period("M").astype(str)
    round_trips["holding_group"] = pd.cut(
        round_trips["holding_trading_days"],
        bins=[-1, 1, 2, 3, 5, 999],
        labels=["1d", "2d", "3d", "4-5d", ">5d"],
    )
    round_trips["buy_pct_group"] = _bin_buy_strength(round_trips["buy_signal_pct_change"])
    round_trips["board_group"] = round_trips["board_type"].fillna("unknown") + ":" + round_trips["board_name"].fillna("unknown")
    round_trips["is_loss"] = round_trips["pnl"] < 0
    unique_board_groups = int(round_trips["board_group"].nunique())

    holding_stats = (
        round_trips.groupby("holding_group", dropna=False, observed=False)
        .agg(
            trades=("code", "count"),
            avg_return=("return_pct", "mean"),
            median_return=("return_pct", "median"),
            win_rate=("pnl", lambda s: (s > 0).mean()),
        )
        .reset_index()
    )
    buy_strength_stats = (
        round_trips.groupby("buy_pct_group", dropna=False, observed=False)
        .agg(
            trades=("code", "count"),
            avg_return=("return_pct", "mean"),
            median_return=("return_pct", "median"),
            win_rate=("pnl", lambda s: (s > 0).mean()),
        )
        .reset_index()
    )
    board_stats = (
        round_trips.groupby("board_group", dropna=False)
        .agg(
            trades=("code", "count"),
            avg_return=("return_pct", "mean"),
            total_pnl=("pnl", "sum"),
            win_rate=("pnl", lambda s: (s > 0).mean()),
        )
        .reset_index()
        .sort_values(["total_pnl", "trades"], ascending=[True, False], kind="mergesort")
    )

    worst_20 = round_trips.sort_values("pnl", ascending=True, kind="mergesort").head(20)[
        [
            "code",
            "name",
            "buy_date",
            "sell_date",
            "holding_trading_days",
            "buy_signal_pct_change",
            "board_group",
            "leader_score",
            "board_heat",
            "return_pct",
            "pnl",
            "candidate_reason",
        ]
    ].copy()
    best_20 = round_trips.sort_values("pnl", ascending=False, kind="mergesort").head(20)[
        [
            "code",
            "name",
            "buy_date",
            "sell_date",
            "holding_trading_days",
            "buy_signal_pct_change",
            "board_group",
            "leader_score",
            "board_heat",
            "return_pct",
            "pnl",
            "candidate_reason",
        ]
    ].copy()

    negative_months = int((monthly["monthly_return"] < 0).sum())
    total_months = int(len(monthly))
    trades_per_month = len(round_trips) / total_months if total_months else 0.0
    trades_per_signal_day = len(candidates) / max(candidates["signal_date"].nunique(), 1)
    avg_candidates_per_day = trades_per_signal_day
    avg_trading_hold = float(round_trips["holding_trading_days"].mean()) if not round_trips.empty else 0.0

    loss_trades = round_trips.loc[round_trips["pnl"] < 0].copy()
    loss_from_high_gap = float((loss_trades["buy_signal_pct_change"] >= 9.5).mean()) if not loss_trades.empty else 0.0
    loss_from_long_hold = float((loss_trades["holding_trading_days"] >= 3).mean()) if not loss_trades.empty else 0.0
    low_leader_losses = float((loss_trades["leader_score"] < 0.85).mean()) if not loss_trades.empty else 0.0
    low_heat_losses = float((loss_trades["board_heat"] < 10).mean()) if not loss_trades.empty else 0.0

    pseudo_leader_ratio = float((round_trips["leader_score"] < 0.90).mean()) if not round_trips.empty else 0.0
    weak_heat_ratio = float((round_trips["board_heat"] < 10).mean()) if not round_trips.empty else 0.0
    full_hold_ratio = float((round_trips["holding_trading_days"] >= 3).mean()) if not round_trips.empty else 0.0

    diagnosis_answers = {
        "ending_nav_low": [
            f"净值从 1.0 跌到 {eval_json['ending_nav']:.6f}，核心原因是长期连续月度亏损，{negative_months}/{total_months} 个月为负收益。",
            f"最大回撤达到 {eval_json['max_drawdown']:.2%}，说明策略在亏损阶段没有有效削减风险，净值曲线几乎单边下行。",
            f"Round-trip 胜率只有 {eval_json['win_rate']:.2%}，且平均每月约 {trades_per_month:.1f} 笔交易，亏损在高频重复中被不断放大。",
        ],
        "loss_type": [
            f"亏损主要集中在买入时已大幅上涨的交易，亏损单中有 {loss_from_high_gap:.2%} 是在买入信号日涨幅 >= 9.5% 的强追高单。",
            f"亏损单里有 {low_leader_losses:.2%} 的 `leader_score < 0.85`，说明不少交易并不是最核心龙头，而是热点板块里的次强或跟风。",
            f"亏损板块分布较分散，候选池覆盖 593 个信号日、1779 个候选，热点过滤没有把范围收得足够窄。",
        ],
        "overtrading": f"存在过度交易倾向。861 笔完整交易分布在 597 个交易日上，平均每月约 {trades_per_month:.1f} 笔，平均每个有信号日会给出 {avg_candidates_per_day:.2f} 个候选。",
        "holding_too_long": f"持有时间不算趋势持有，但对超短仍偏钝。平均持有 {avg_trading_hold:.2f} 个交易日，{full_hold_ratio:.2%} 的交易持有达到 3 个交易日及以上，说明大量头寸是按时间上限退出，而不是强弱切换退出。",
        "pseudo_leader": f"是，买到伪龙头的概率偏高。全部交易里有 {pseudo_leader_ratio:.2%} 的买入 `leader_score < 0.90`，不少是板块内次强股，而不是辨识度最强的核心龙头。",
        "heat_filter_weak": f"是，行业/概念热度过滤偏弱。虽然买入里 `board_heat < 10` 的比例为 {weak_heat_ratio:.2%}，但这更像是热度分数本身偏宽松且偏膨胀；实际交易仍然分散到 {unique_board_groups} 个板块组，过滤并没有把范围有效收窄到少数主线。",
        "exit_failure": f"提前止损和转弱退出总体偏弱。亏损单中有 {loss_from_long_hold:.2%} 持有达到 3 个交易日及以上，表明很多亏损并没有在转弱初期被切断，而是拖到时间上限附近才退出。",
        "pool_too_wide": f"是，候选池偏宽且偏杂。593 个信号日产生 1779 个候选，平均接近每天 3 只；实际买入分散到 {unique_board_groups} 个板块组，不像围绕少数主线核心龙头收缩。",
    }

    key_problems = [
        "追高过多，买入时点经常落在日线强势末端，次日开盘成交后承受高位回撤。",
        "龙头辨识度约束不够硬，板块内次强股和跟风股混入，伪龙头交易占比偏高。",
        "退出规则以时间上限为主，转弱和止损不够快，导致亏损持续扩散成深回撤。",
    ]
    rules_to_change = [
        "收紧入选阈值，只保留更少、更强、更集中的主线热点龙头，显著缩小日候选池。",
        "强化龙头辨识度，要求更高的板块内排名和更强的成交额辨识度，减少次强跟风股入池。",
        "重写退出逻辑，优先做次日弱开弱走、板块降温、买后失速的快速退出，而不是等固定持有上限。",
    ]
    rules_to_keep = [
        "继续只用当日及以前可见数据，不引入任何未来信息。",
        "继续保持次日开盘成交和 A 股 T+1 约束，不美化执行。",
        "继续围绕龙头超短的强势股、板块热度、龙头辨识度三层逻辑，不转成趋势持有。",
    ]

    lines = [
        "# Leader V1 Diagnosis",
        "",
        "## Inputs",
        "",
        "- Analyzed: `reports/leader_v1/summary.md`",
        "- Analyzed: `reports/leader_v1/daily_candidates.csv`",
        "- Analyzed: `reports/leader_v1/equity_curve.csv`",
        "- Analyzed: `reports/leader_v1/trades.csv`",
        "- Analyzed: `evals/strategy_eval.json`",
        "",
        "## Core Conclusion",
        "",
        f"- 期末净值极低的直接原因是：低胜率、持续月度亏损、候选池过宽、追高买入过多、伪龙头混入，以及退出过慢共同叠加。",
        f"- 当前 V1 更像“高强度追逐热点日线强股组合”，而不是“围绕主线核心龙头的高辨识度超短策略”。",
        "",
        "## Question Answers",
        "",
        f"- 为什么期末净值极低、最大回撤极大？ {' '.join(diagnosis_answers['ending_nav_low'])}",
        f"- 亏损主要来自哪些类型的交易？ {' '.join(diagnosis_answers['loss_type'])}",
        f"- 是否过度交易？ {diagnosis_answers['overtrading']}",
        f"- 是否持有时间过长？ {diagnosis_answers['holding_too_long']}",
        f"- 是否买到了“伪龙头”而不是核心龙头？ {diagnosis_answers['pseudo_leader']}",
        f"- 行业/概念热度过滤是否太弱？ {diagnosis_answers['heat_filter_weak']}",
        f"- 提前止损和转弱退出是否失效？ {diagnosis_answers['exit_failure']}",
        f"- 候选池是不是太宽、太杂？ {diagnosis_answers['pool_too_wide']}",
        "",
        "## Monthly Return",
        "",
        _format_table(
            monthly[["month", "month_start_nav", "month_end_nav", "monthly_return"]].assign(
                monthly_return=lambda df: df["monthly_return"].map(lambda x: f"{x:.2%}")
            ),
            max_rows=36,
        ),
        "",
        "## Monthly Drawdown",
        "",
        _format_table(
            monthly[["month", "monthly_drawdown"]].assign(
                monthly_drawdown=lambda df: df["monthly_drawdown"].map(lambda x: f"{x:.2%}")
            ),
            max_rows=36,
        ),
        "",
        "## Return By Holding Days",
        "",
        _format_table(
            holding_stats.assign(
                avg_return=lambda df: df["avg_return"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
                median_return=lambda df: df["median_return"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
                win_rate=lambda df: df["win_rate"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
            )
        ),
        "",
        "## Return By Buy-Time Price Strength",
        "",
        _format_table(
            buy_strength_stats.assign(
                avg_return=lambda df: df["avg_return"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
                median_return=lambda df: df["median_return"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
                win_rate=lambda df: df["win_rate"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
            )
        ),
        "",
        "## Return By Industry/Concept Group",
        "",
        _format_table(
            board_stats.head(30).assign(
                avg_return=lambda df: df["avg_return"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
                total_pnl=lambda df: df["total_pnl"].map(lambda x: f"{x:,.2f}" if pd.notna(x) else ""),
                win_rate=lambda df: df["win_rate"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
            )
        ),
        "",
        "## Largest 20 Losses",
        "",
        _format_table(
            worst_20.assign(
                buy_date=lambda df: df["buy_date"].dt.strftime("%Y-%m-%d"),
                sell_date=lambda df: df["sell_date"].dt.strftime("%Y-%m-%d"),
                buy_signal_pct_change=lambda df: df["buy_signal_pct_change"].map(lambda x: f"{x:.2f}%" if pd.notna(x) else ""),
                leader_score=lambda df: df["leader_score"].map(lambda x: f"{x:.2f}" if pd.notna(x) else ""),
                board_heat=lambda df: df["board_heat"].map(lambda x: f"{x:.2f}" if pd.notna(x) else ""),
                return_pct=lambda df: df["return_pct"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
                pnl=lambda df: df["pnl"].map(lambda x: f"{x:,.2f}" if pd.notna(x) else ""),
            )
        ),
        "",
        "## Largest 20 Wins",
        "",
        _format_table(
            best_20.assign(
                buy_date=lambda df: df["buy_date"].dt.strftime("%Y-%m-%d"),
                sell_date=lambda df: df["sell_date"].dt.strftime("%Y-%m-%d"),
                buy_signal_pct_change=lambda df: df["buy_signal_pct_change"].map(lambda x: f"{x:.2f}%" if pd.notna(x) else ""),
                leader_score=lambda df: df["leader_score"].map(lambda x: f"{x:.2f}" if pd.notna(x) else ""),
                board_heat=lambda df: df["board_heat"].map(lambda x: f"{x:.2f}" if pd.notna(x) else ""),
                return_pct=lambda df: df["return_pct"].map(lambda x: f"{x:.2%}" if pd.notna(x) else ""),
                pnl=lambda df: df["pnl"].map(lambda x: f"{x:,.2f}" if pd.notna(x) else ""),
            )
        ),
        "",
        "## V2 Direction",
        "",
        "### 3 Key Problems",
        "",
    ]

    lines.extend([f"- {item}" for item in key_problems])
    lines.extend(
        [
            "",
            "### 3 Rules To Change",
            "",
        ]
    )
    lines.extend([f"- {item}" for item in rules_to_change])
    lines.extend(
        [
            "",
            "### 3 Rules To Keep",
            "",
        ]
    )
    lines.extend([f"- {item}" for item in rules_to_keep])
    lines.extend(
        [
            "",
            "## Source Snapshot",
            "",
            "```json",
            json.dumps(eval_json, ensure_ascii=False, indent=2),
            "```",
            "",
            "## Original Summary Snapshot",
            "",
            "```markdown",
            summary_md.strip(),
            "```",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
