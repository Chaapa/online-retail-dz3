"""Базовые модели из ДЗ 2."""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def smoothing_forecast(history: pd.Series, steps: int, season: int) -> np.ndarray:
    """Сгладить уровень ряда, добавив недельную сезонность для дневных данных."""
    seasonal_options = {"seasonal": "add", "seasonal_periods": season} if season > 1 else {}
    model = ExponentialSmoothing(
        history, initialization_method="estimated", **seasonal_options
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            fit = model.fit()
        except ConvergenceWarning:
            # Powell даёт оценку, если обычный оптимизатор застрял на границе.
            fit = model.fit(method="Powell")
    return fit.forecast(steps).to_numpy()


def autoregression_forecast(history: pd.Series, steps: int) -> np.ndarray:
    """Оценить AR(1) с константой и построить прогноз."""
    fit = AutoReg(history, lags=1, trend="c").fit()
    return fit.forecast(steps).to_numpy()
