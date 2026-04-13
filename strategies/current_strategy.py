from __future__ import annotations

from pathlib import Path

from engine.replay_engine import DailyReplayEngine

from .leader_short_v2 import LeaderShortV2Config, LeaderShortV2Strategy


CurrentStrategyConfig = LeaderShortV2Config


class CurrentStrategy(LeaderShortV2Strategy):
    """Current production research trunk.

    Current trunk is LeaderShortV2. This file is the stable import target for
    automation scripts; monthly challengers must not edit or replace it
    automatically.
    """

    strategy_name = "current_strategy_v2"

    def __init__(
        self,
        replay_engine: DailyReplayEngine,
        data_dir: str | Path = "data/raw",
        config: CurrentStrategyConfig | None = None,
    ) -> None:
        super().__init__(
            replay_engine=replay_engine,
            data_dir=data_dir,
            config=config or CurrentStrategyConfig(),
        )


def build_strategy(
    replay_engine: DailyReplayEngine,
    data_dir: str | Path = "data/raw",
) -> CurrentStrategy:
    return CurrentStrategy(replay_engine=replay_engine, data_dir=data_dir)


__all__ = ["CurrentStrategy", "CurrentStrategyConfig", "build_strategy"]
