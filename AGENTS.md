# Dragon Quant Lab rules

## Objective
Build an A-share 龙头超短研究与模拟交易系统。

## Hard constraints
- 只能使用模拟日当日及以前的数据
- 禁止读取未来日期
- 不做趋势交易，只做龙头超短
- 不允许修改评估规则、手续费、印花税、T+1 假设
- 每次策略改动都必须先跑评估
- 所有结果必须落盘

## Required outputs
- ledger/trades.csv
- ledger/positions.csv
- ledger/equity_curve.csv
- reports/daily_report.md
- evals/strategy_eval.json