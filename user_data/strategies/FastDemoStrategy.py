"""
FastDemoStrategy: a 5-minute version of TrendLongShortStrategy, for SEEING the bot trade.

It trades far more often than TrendLongShortStrategy, so you can watch entries and exits
within minutes to hours. It has NOT been tuned or validated; treat it as a demo, not an edge.

- Trend filter (1h): EMA20 vs EMA50, long in uptrend, short in downtrend.
- Entry (5m): EMA9 crosses EMA21 in the trend direction, ADX > 18, RSI not stretched.
- Exit: ATR trailing stop, 1h trend flip, or a small take-profit.
"""

from datetime import datetime

import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, informative, stoploss_from_absolute


class FastDemoStrategy(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "5m"
    can_short = True

    minimal_roi = {"0": 0.02, "120": 0.01}
    stoploss = -0.04
    use_custom_stoploss = True
    trailing_stop = False

    process_only_new_candles = True
    use_exit_signal = True
    startup_candle_count = 100

    atr_mult = 2.0

    @property
    def protections(self):
        return [
            {"method": "CooldownPeriod", "stop_duration_candles": 3},
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 36,
                "trade_limit": 4,
                "stop_duration_candles": 36,
                "only_per_pair": False,
            },
        ]

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str | None,
                 side: str, **kwargs) -> float:
        return 1.0

    @informative("1h")
    def populate_indicators_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema20"] = ta.EMA(dataframe, timeperiod=20)
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=9)
        dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=21)
        dataframe["adx"] = ta.ADX(dataframe, timeperiod=14)
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["atr"] = ta.ATR(dataframe, timeperiod=14)
        dataframe["uptrend_1h"] = dataframe["ema20_1h"] > dataframe["ema50_1h"]
        dataframe["downtrend_1h"] = dataframe["ema20_1h"] < dataframe["ema50_1h"]
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        trending = dataframe["adx"] > 18
        has_volume = dataframe["volume"] > 0
        dataframe.loc[
            dataframe["uptrend_1h"]
            & qtpylib.crossed_above(dataframe["ema_fast"], dataframe["ema_slow"])
            & trending & (dataframe["rsi"] < 70) & has_volume,
            ["enter_long", "enter_tag"],
        ] = (1, "fast_long")
        dataframe.loc[
            dataframe["downtrend_1h"]
            & qtpylib.crossed_below(dataframe["ema_fast"], dataframe["ema_slow"])
            & trending & (dataframe["rsi"] > 30) & has_volume,
            ["enter_short", "enter_tag"],
        ] = (1, "fast_short")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[~dataframe["uptrend_1h"] & (dataframe["volume"] > 0),
                      ["exit_long", "exit_tag"]] = (1, "trend_flip")
        dataframe.loc[~dataframe["downtrend_1h"] & (dataframe["volume"] > 0),
                      ["exit_short", "exit_tag"]] = (1, "trend_flip")
        return dataframe

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> float | None:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return None
        atr = dataframe["atr"].iat[-1]
        if not atr or atr != atr:
            return None
        distance = self.atr_mult * atr
        stop_price = current_rate + distance if trade.is_short else current_rate - distance
        return stoploss_from_absolute(
            stop_price, current_rate, is_short=trade.is_short, leverage=trade.leverage
        )
