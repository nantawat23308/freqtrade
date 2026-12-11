"""
TrendLongShortStrategy: trend-following long + short on futures (1x leverage).

- Trend filter (4h): uptrend when 4h EMA20 > EMA50 and close > EMA50; downtrend the mirror.
- Entry (1h): fast EMA crosses the slow EMA in the trend's direction, ADX shows a real
  trend (not a sideways market), and RSI is not stretched.
- Exit: ATR-based stop that trails behind price (only ever tightens), plus an exit when
  the 4h trend flips against the trade. No quick EMA-cross exit, so fewer, longer trades.
- Protections pause a pair after a stoploss and pause everything after a losing streak.

Learning/starting point, not a guarantee of profit.
"""

from datetime import datetime

import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    DecimalParameter,
    IntParameter,
    IStrategy,
    informative,
    stoploss_from_absolute,
)


class TrendLongShortStrategy(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "1h"
    can_short = True

    # ROI is a far-away safety net; exits mostly come from the ATR stop and trend flips.
    minimal_roi = {"0": 0.20}
    # Hard cap. The ATR stop in custom_stoploss is normally tighter.
    stoploss = -0.08
    use_custom_stoploss = True
    trailing_stop = False

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    # 4h EMA50 needs ~50 4h candles = 200 1h candles.
    startup_candle_count = 240

    # Tunable parameters (kept few on purpose, to limit overfitting).
    ema_fast = IntParameter(8, 21, default=12, space="buy")
    ema_slow = IntParameter(26, 55, default=34, space="buy")
    adx_min = IntParameter(15, 35, default=22, space="buy")
    rsi_long_max = IntParameter(60, 80, default=70, space="buy")
    rsi_short_min = IntParameter(20, 40, default=30, space="buy")
    atr_mult = DecimalParameter(1.5, 4.0, default=2.5, decimals=1, space="sell")

    @property
    def protections(self):
        return [
            {"method": "CooldownPeriod", "stop_duration_candles": 2},
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 24,
                "trade_limit": 1,
                "stop_duration_candles": 6,
                "only_per_pair": True,
            },
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 48,
                "trade_limit": 4,
                "stop_duration_candles": 24,
                "only_per_pair": False,
            },
        ]

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str | None,
                 side: str, **kwargs) -> float:
        return 1.0

    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema20"] = ta.EMA(dataframe, timeperiod=20)
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Compute every EMA length in the tuning range, so hyperopt can pick any of them.
        for p in sorted(set(self.ema_fast.range) | set(self.ema_slow.range)):
            dataframe[f"ema_{p}"] = ta.EMA(dataframe, timeperiod=p)
        dataframe["adx"] = ta.ADX(dataframe, timeperiod=14)
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["atr"] = ta.ATR(dataframe, timeperiod=14)

        dataframe["uptrend_4h"] = (dataframe["ema20_4h"] > dataframe["ema50_4h"]) & (
            dataframe["close_4h"] > dataframe["ema50_4h"]
        )
        dataframe["downtrend_4h"] = (dataframe["ema20_4h"] < dataframe["ema50_4h"]) & (
            dataframe["close_4h"] < dataframe["ema50_4h"]
        )
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        fast = dataframe[f"ema_{self.ema_fast.value}"]
        slow = dataframe[f"ema_{self.ema_slow.value}"]
        trending = dataframe["adx"] > self.adx_min.value
        has_volume = dataframe["volume"] > 0

        dataframe.loc[
            dataframe["uptrend_4h"]
            & qtpylib.crossed_above(fast, slow)
            & trending
            & (dataframe["rsi"] < self.rsi_long_max.value)
            & has_volume,
            ["enter_long", "enter_tag"],
        ] = (1, "long_trend_cross")

        dataframe.loc[
            dataframe["downtrend_4h"]
            & qtpylib.crossed_below(fast, slow)
            & trending
            & (dataframe["rsi"] > self.rsi_short_min.value)
            & has_volume,
            ["enter_short", "enter_tag"],
        ] = (1, "short_trend_cross")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Exit only when the bigger (4h) trend is no longer in the trade's favour.
        dataframe.loc[~dataframe["uptrend_4h"] & (dataframe["volume"] > 0),
                      ["exit_long", "exit_tag"]] = (1, "trend_flip")
        dataframe.loc[~dataframe["downtrend_4h"] & (dataframe["volume"] > 0),
                      ["exit_short", "exit_tag"]] = (1, "trend_flip")
        return dataframe

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> float | None:
        # ATR trailing stop: sits atr_mult * ATR away from the current price.
        # Freqtrade never loosens a stop, so it only moves in the trade's favour.
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return None
        atr = dataframe["atr"].iat[-1]
        if not atr or atr != atr:  # missing or NaN
            return None
        distance = self.atr_mult.value * atr
        stop_price = current_rate + distance if trade.is_short else current_rate - distance
        return stoploss_from_absolute(
            stop_price, current_rate, is_short=trade.is_short, leverage=trade.leverage
        )
