"""
StarterTrendStrategy: a simple, readable starter strategy.

Idea:
- Only buy when the 1h trend is up (1h close above its 1h EMA 50).
- On the 5m chart, buy when the fast EMA (9) crosses above the slow EMA (21)
  and RSI is not overbought.
- Sell when the fast EMA crosses back below the slow EMA, or RSI gets very high.
- Fixed 5% stoploss and a stepped ROI table take profits along the way.

This is a learning starting point, not a proven money maker.
"""

from pandas import DataFrame

import talib.abstract as ta
from freqtrade.strategy import IStrategy, informative
from technical import qtpylib


class StarterTrendStrategy(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "5m"
    can_short = False

    minimal_roi = {
        "0": 0.04,
        "60": 0.02,
        "180": 0.01,
        "360": 0,
    }
    stoploss = -0.05
    trailing_stop = False

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    startup_candle_count = 60

    @informative("1h")
    def populate_indicators_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=9)
        dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=21)
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (dataframe["close_1h"] > dataframe["ema50_1h"])
            & qtpylib.crossed_above(dataframe["ema_fast"], dataframe["ema_slow"])
            & (dataframe["rsi"] < 70)
            & (dataframe["volume"] > 0),
            ["enter_long", "enter_tag"],
        ] = (1, "ema_cross_uptrend")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                qtpylib.crossed_below(dataframe["ema_fast"], dataframe["ema_slow"])
                | (dataframe["rsi"] > 80)
            )
            & (dataframe["volume"] > 0),
            ["exit_long", "exit_tag"],
        ] = (1, "ema_cross_down_or_rsi_high")
        return dataframe
