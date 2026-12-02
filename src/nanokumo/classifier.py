from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data

from .model import NanoKumo


def _as_frame(X) -> pd.DataFrame:
    """Wrap 2D array-likes in a DataFrame; a DataFrame passes through."""
    assert np.ndim(X) == 2, "Expected 2D features"
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


def _nullable_to_nan(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn numeric columns into float64 and the others into object, with np.nan where missing."""
    frame = frame.copy(deep=False)
    for column in frame.columns:
        series = frame[column]
        numeric = is_numeric_dtype(series) and not is_bool_dtype(series)
        frame[column] = series.to_numpy(np.float64 if numeric else object, na_value=np.nan)
    return frame


def _normalize_categoricals(
    frame: pd.DataFrame, columns: pd.Index, *, legacy: bool = False
) -> pd.DataFrame:
    """Use string categories with np.nan for missing values."""
    frame = frame.copy(deep=False)
    for column in columns:
        series = frame[column]
        integral = not legacy or series.dtype.kind == "f"
        values = series.to_numpy(dtype=object, na_value=np.nan)
        frame[column] = np.array(
            [
                np.nan
                if pd.isna(value)
                else str(int(value))
                if integral and isinstance(value, (float, np.floating)) and value.is_integer()
                else str(value)
                for value in values
            ],
            dtype=object,
        )
    return frame


def _transform_preprocess(
    preprocess: Pipeline,
    columns: pd.Index,
    categorical_columns: pd.Index,
    order: np.ndarray,
    legacy: bool,
    frame: pd.DataFrame,
) -> np.ndarray:
    observed = _nullable_to_nan(
        _normalize_categoricals(frame.loc[:, columns], categorical_columns, legacy=legacy)
    )
    x = np.clip(np.asarray(preprocess.transform(observed), dtype=np.float64), -100.0, 100.0)
    if legacy:
        missing = observed.loc[:, categorical_columns].isna().to_numpy(bool)
        x[:, :len(categorical_columns)][missing] = np.nan
    return x[:, order]


def _fit_preprocess(
    frame: pd.DataFrame, *, legacy: bool = False
) -> tuple[Callable[[pd.DataFrame], np.ndarray], np.ndarray]:
    """Fit on support rows and return the transform and the transformed categorical mask."""
    assert frame.columns.is_unique, "Feature column names must be unique"
    columns = frame.columns[frame.notna().any()]
    assert len(columns) > 0, "No feature is observed in support"
    observed = _nullable_to_nan(frame.loc[:, columns])
    categorical = (observed.dtypes != np.float64).to_numpy()
    categorical_columns = columns[categorical]
    observed = _normalize_categoricals(observed, categorical_columns, legacy=legacy)
    encoder = ColumnTransformer(
        [
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=np.nan if legacy else -1,
                ),
                categorical,
            )
        ],
        remainder="passthrough",
    )
    preprocess = make_pipeline(encoder, StandardScaler()).fit(observed)
    scaler = preprocess[-1]
    scaler.scale_ = np.where(scaler.var_ > 0, np.sqrt(scaler.var_) + 1e-6, 1.0)
    encoder_order = np.r_[np.flatnonzero(categorical), np.flatnonzero(~categorical)]
    # The release checkpoints used the encoder's categorical-first order.
    order = np.arange(len(columns)) if legacy else np.argsort(encoder_order)
    transform = partial(_transform_preprocess, preprocess, columns, categorical_columns, order, legacy)
    return transform, categorical[encoder_order[order]]


class NanoKumoClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn classifier backed by a nanoKumo checkpoint or release preset."""

    def __init__(
        self,
        model: str | Path = "m",
        device: str | torch.device = "cpu",
        query_batch_size: int = 32,
    ) -> None:
        self.model = model
        self.device = device
        self.query_batch_size = query_batch_size

    def fit(self, X, y):
        # Sets `n_features_in_`, and `feature_names_in_` for string column names.
        validate_data(self, X, skip_check_array=True)
        frame = _as_frame(X)
        assert frame.columns.is_unique, "Feature column names must be unique"
        targets = np.asarray(y)
        assert targets.ndim == 1 and len(targets) == len(frame), (
            f"Expected 1D target matching {len(frame)} rows, got shape {targets.shape}"
        )
        # Raises on NaN, infinite, and None labels.
        assert type_of_target(targets) in ("binary", "multiclass"), (
            "Targets must be binary or multiclass classification labels"
        )
        model = NanoKumo.from_checkpoint(self.model, device=self.device)
        classes, labels = np.unique(targets, return_inverse=True)
        assert 2 <= len(classes) <= model.num_classes, (
            f"Checkpoint supports 2 to {model.num_classes} classes, got {len(classes)}"
        )
        preprocess, categorical = _fit_preprocess(frame, legacy=model._legacy_cell_embedding)

        self.model_ = model
        self.classes_ = classes
        self.input_columns_ = frame.columns
        self._fitted_on_dataframe_ = isinstance(X, pd.DataFrame)
        self.preprocess_ = preprocess
        self.categorical_mask_ = torch.as_tensor(categorical, dtype=torch.bool, device=self.device)
        self.x_support_ = torch.as_tensor(
            preprocess(frame), dtype=torch.float32, device=self.device
        )
        self.y_support_ = torch.as_tensor(labels, dtype=torch.long, device=self.device)[None]
        return self

    @torch.inference_mode()
    def predict_proba(self, X):
        check_is_fitted(self)
        assert (
            isinstance(self.query_batch_size, int)
            and not isinstance(self.query_batch_size, bool)
            and self.query_batch_size > 0
        ), "query_batch_size must be a positive integer"
        # Raises on another feature count, or on string column names other than those of fit.
        validate_data(self, X, reset=False, skip_check_array=True)
        frame = _as_frame(X)
        assert len(frame) > 0, "Expected at least one query row"
        if isinstance(X, pd.DataFrame) and self._fitted_on_dataframe_:
            assert frame.columns.equals(self.input_columns_), "Query DataFrame columns must match fit columns"
        frame = frame.set_axis(self.input_columns_, axis="columns")
        query = torch.as_tensor(
            self.preprocess_(frame), dtype=torch.float32, device=self.x_support_.device
        )
        probabilities = []
        for batch in query.split(self.query_batch_size):
            x = torch.cat((self.x_support_, batch), dim=0)[None]
            logits = self.model_(x, self.y_support_, self.categorical_mask_)[
                0, :, : len(self.classes_)
            ]
            assert torch.isfinite(logits).all(), "Model produced non-finite logits"
            probabilities.append(logits.float().softmax(dim=-1).cpu().numpy())
        return np.concatenate(probabilities, axis=0)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
