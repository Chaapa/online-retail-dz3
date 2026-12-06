"""Недельная иерархия продаж, базовые прогнозы и согласование."""

from functools import partial

import numpy as np
import pandas as pd

from base_models import autoregression_forecast, smoothing_forecast


COUNTRY_NODES = {
    "United Kingdom": "uk",
    "EIRE": "ie",
    "Netherlands": "nl",
    "Germany": "de",
    "France": "fr",
}
LEAVES = (*COUNTRY_NODES.values(), "other")
CHILDREN = {
    "total": ("uk_ie", "rest_of_world"),
    "uk_ie": ("uk", "ie"),
    "rest_of_world": ("nl", "de", "fr", "other"),
}
NODES = (*CHILDREN, *LEAVES)
NODE_NAMES = {
    "total": "Все страны",
    "uk_ie": "Великобритания и Ирландия",
    "rest_of_world": "Остальной мир",
    "uk": "Великобритания",
    "ie": "Ирландия",
    "nl": "Нидерланды",
    "de": "Германия",
    "fr": "Франция",
    "other": "Прочие страны",
}
NODE_LEVELS = {
    "total": "total",
    "uk_ie": "groups",
    "rest_of_world": "groups",
    **dict.fromkeys(LEAVES, "leaves"),
}
METHODS = ("base", "bottom_up", "top_down")
BASE_MODELS = {
    "ar1": autoregression_forecast,
    "smoothing": partial(smoothing_forecast, season=1),
}


def summing_matrix() -> pd.DataFrame:
    """Составить матрицу S, где каждая строка задаёт сумму листьев одного узла."""
    matrix = pd.DataFrame(0, index=NODES, columns=LEAVES)
    matrix.loc[list(LEAVES)] = np.eye(len(LEAVES), dtype=int)
    for parent, children in reversed(CHILDREN.items()):
        matrix.loc[parent] = matrix.loc[list(children)].sum(axis=0)
    return matrix


def aggregate_nodes(leaves: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    """Получить значения на всех уровнях по нижним рядам."""
    return leaves.loc[:, matrix.columns] @ matrix.T


def build_weekly_hierarchy(
    rows: pd.DataFrame, paid: pd.DataFrame, stock_code: str, matrix: pd.DataFrame
) -> pd.DataFrame:
    """Собрать продажи товара по полным неделям и разделить их по странам."""
    dates = rows["InvoiceDate"].dt.normalize()
    periods = pd.period_range(dates.min(), dates.max(), freq="W-SUN")
    weeks = periods[
        (periods.start_time >= dates.min()) & (periods.end_time.normalize() <= dates.max())
    ]
    week_has_data = paid["Date"].dt.to_period("W-SUN").value_counts().reindex(weeks, fill_value=0).gt(0)

    product = paid.loc[paid["StockCode"].eq(stock_code)]
    if product.empty:
        raise ValueError(f"В выгрузке нет оплаченных продаж товара {stock_code}.")
    grouped = product.assign(
        week=product["Date"].dt.to_period("W-SUN"),
        node=product["Country"].map(COUNTRY_NODES).fillna("other"),
    )
    leaves = grouped.groupby(["week", "node"])["Quantity"].sum().unstack(fill_value=0)
    leaves = leaves.reindex(index=weeks, columns=matrix.columns, fill_value=0).astype(float)
    # Пропуск сохраняем, когда в магазине за неделю нет ни одной оплаченной строки.
    leaves.loc[~week_has_data] = np.nan
    leaves.index = pd.DatetimeIndex(weeks.start_time, freq="W-MON", name="week")
    return aggregate_nodes(leaves, matrix)


def hierarchy_diff(values: pd.DataFrame) -> pd.DataFrame:
    """Вычесть сумму дочерних узлов из значения каждого родителя."""
    return pd.DataFrame({
        parent: values[parent] - values.loc[:, list(children)].sum(axis=1, min_count=len(children))
        for parent, children in CHILDREN.items()
    }, index=values.index)


def bottom_up(base: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    """Сложить прогнозы нижних узлов, чтобы получить группы и общий итог."""
    return aggregate_nodes(base, matrix)


def historical_shares(train: pd.DataFrame, matrix: pd.DataFrame) -> pd.Series:
    """Посчитать долю каждого нижнего узла в продажах до даты прогноза."""
    volume = train.loc[:, matrix.columns].sum(axis=0)
    if volume.sum() <= 0:
        raise ValueError("Для расчёта долей нужны продажи в обучающем периоде.")
    return volume / volume.sum()


def top_down(base: pd.DataFrame, shares: pd.Series, matrix: pd.DataFrame) -> pd.DataFrame:
    """Разделить общий прогноз по долям нижних узлов и сложить группы."""
    leaves = pd.DataFrame(
        np.outer(base["total"], shares.loc[matrix.columns]),
        index=base.index,
        columns=matrix.columns,
    )
    return aggregate_nodes(leaves, matrix)


def forecast_nodes(
    history: pd.DataFrame, dates: pd.DatetimeIndex, model: str
) -> pd.DataFrame:
    """Построить самостоятельный прогноз для каждого узла."""
    predict = BASE_MODELS[model]
    forecast = {}
    steps = len(dates)
    for node in history:
        series = history[node]
        if series.nunique() == 1:
            values = np.full(steps, series.iloc[-1])
        else:
            values = predict(series, steps)
        forecast[node] = np.maximum(values, 0.0)
    result = pd.DataFrame(forecast, index=dates)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError(f"Модель {model} вернула некорректный прогноз.")
    return result


def run_backtest(
    weekly: pd.DataFrame, matrix: pd.DataFrame, test_size: int = 16, horizon: int = 8
) -> pd.DataFrame:
    """Сдвигать конец обучения по неделям и сравнивать прогнозы на одном тесте."""
    first_split = len(weekly) - test_size
    if first_split < 4 or not 1 <= horizon <= test_size:
        raise ValueError("Нужно больше недель для обучения или теста.")

    blocks = []
    for split in range(first_split, len(weekly) - horizon + 1):
        train = weekly.iloc[:split]
        actual = weekly.iloc[split:split + horizon]
        history = train.ffill().dropna().asfreq("W-MON")
        shares = historical_shares(train, matrix)
        origin = train.index[-1] + pd.Timedelta(days=6)
        for model in BASE_MODELS:
            base = forecast_nodes(history, actual.index, model)
            forecasts = {
                "actual": actual,
                "base": base,
                "bottom_up": bottom_up(base, matrix),
                "top_down": top_down(base, shares, matrix),
            }
            block = pd.concat(forecasts, axis=1).rename_axis(
                index="target", columns=[None, "node"]
            ).stack("node", future_stack=True).reset_index()
            steps = pd.Series(np.arange(1, horizon + 1), index=actual.index)
            blocks.append(block.assign(
                model=model, origin=origin, step=block["target"].map(steps),
                level=block["node"].map(NODE_LEVELS),
            ))
    names = ["model", "origin", "target", "step", "level", "node", "actual", *METHODS]
    return pd.concat(blocks, ignore_index=True).loc[:, names]


def score_forecasts(predictions: pd.DataFrame, group: str) -> pd.DataFrame:
    """Посчитать MAE, RMSE и WAPE по уровням или отдельным узлам."""
    comparison = predictions.melt(
        id_vars=["model", group, "actual"], value_vars=list(METHODS),
        var_name="method", value_name="prediction",
    ).dropna(subset=["actual"])
    scores = []
    for (model, segment, method), frame in comparison.groupby(
        ["model", group, "method"], sort=False
    ):
        error = frame["prediction"] - frame["actual"]
        volume = frame["actual"].abs().sum()
        scores.append({
            "model": model,
            group: segment,
            "method": method,
            "n": len(frame),
            "mae": error.abs().mean(),
            "rmse": np.sqrt(error.pow(2).mean()),
            "wape_pct": 100 * error.abs().sum() / volume if volume else np.nan,
        })
    return pd.DataFrame(scores)


def compare_coherence(predictions: pd.DataFrame, tolerance: float = 1e-8) -> pd.DataFrame:
    """Измерить расхождение родителя и суммы детей по каждому прогнозу."""
    rows = []
    for model, frame in predictions.groupby("model", sort=False):
        for method in METHODS:
            values = frame.pivot(index=["origin", "target"], columns="node", values=method)
            differences = hierarchy_diff(values).abs()
            for parent in differences:
                gaps = differences[parent]
                rows.append({
                    "model": model,
                    "method": method,
                    "parent": parent,
                    "max_gap": gaps.max(),
                    "mean_gap": gaps.mean(),
                    "violations": gaps.gt(tolerance).sum(),
                    "n": len(gaps),
                })
    return pd.DataFrame(rows)
