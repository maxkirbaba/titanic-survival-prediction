"""Короткие функции для экспериментов с табличными CSV."""

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def overview(X):
    """Проверяем пропуски и ищем поля, похожие на идентификаторы."""
    return pd.DataFrame({
        "тип": X.dtypes.astype(str),
        "пропуски, %": (100 * X.isna().mean()).round(1),
        "уникальные": X.nunique(),
    }).sort_values(["пропуски, %", "уникальные"], ascending=False)


def build_model(estimator):
    """Каждый вызов создаёт новый конвейер. Данные здесь ещё не видны."""
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    prepare = ColumnTransformer([
        ("num", numbers, make_column_selector(dtype_include="number")),
        ("cat", categories, make_column_selector(dtype_exclude="number")),
    ])
    return Pipeline([("prepare", prepare), ("model", estimator)])


def compare(scores, reference, scoring):
    """Каждый элемент scores содержит оценки sklearn на тех же фолдах."""
    raw = pd.DataFrame(scores)
    # sklearn возвращает отрицательные ошибки, чтобы больший score всегда был лучше.
    values = -raw if scoring.startswith("neg_") else raw
    gain = raw.sub(raw[reference], axis="index")
    return pd.DataFrame({
        scoring.removeprefix("neg_"): values.mean(),
        "std": values.std(ddof=0),
        "выигрыш": gain.mean(),
        "побед на фолдах": (gain > 0).sum(),
    }).round(5)


def importance(model, X, y, fold, scoring, repeats=5):
    """Падение качества после перестановки значений на одном проверочном фолде."""
    train_idx, valid_idx = fold
    fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
    result = permutation_importance(
        fitted, X.iloc[valid_idx], y.iloc[valid_idx],
        scoring=scoring, n_repeats=repeats, random_state=42,
    )
    return pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False)
