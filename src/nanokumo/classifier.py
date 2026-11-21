from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_bool_dtype, is_extension_array_dtype, is_numeric_dtype
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted

from .model import NanoKumo


def _as_frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, np.ndarray):
        assert X.ndim == 2, f"Expected 2D features, got shape {X.shape}"
        return pd.DataFrame(X)
    assert np.asarray(X, dtype=object).ndim == 2, "Expected 2D features"
    return pd.DataFrame(X)


def _nullable_to_nan(frame: pd.DataFrame) -> pd.DataFrame:
    normalize = [
        (column, dtype)
        for column, dtype in frame.dtypes.items()
        if is_extension_array_dtype(dtype)
        or dtype == object
        or (dtype.kind == "f" and dtype != np.float64)
    ]
    if not normalize:
        return frame
    frame = frame.copy(deep=False)
    for column, dtype in normalize:
        if dtype.kind == "f" or is_extension_array_dtype(dtype):
            output_dtype = (
                np.float64
                if is_numeric_dtype(dtype) and not is_bool_dtype(dtype)
                else object
            )
            frame[column] = frame[column].to_numpy(dtype=output_dtype, na_value=np.nan)
        else:
            missing = pd.isna(frame[column]).to_numpy()
            if missing.any():
                values = frame[column].to_numpy(dtype=object, copy=True)
                values[missing] = np.nan
                frame[column] = values
    return frame


def _normalize_categoricals(
    frame: pd.DataFrame, columns: pd.Index
) -> pd.DataFrame:
    if len(columns) == 0:
        return frame
    frame = frame.copy(deep=False)
    for column in columns:
        series = frame[column]
        if isinstance(series.dtype, pd.CategoricalDtype):
            categories = [str(value) for value in series.cat.categories]
            frame[column] = np.array(
                [np.nan if code < 0 else categories[code] for code in series.cat.codes],
                dtype=object,
            )
            continue
        values = series.to_numpy(dtype=object, na_value=np.nan)
        missing = pd.isna(values)
        normalized = np.empty(len(values), dtype=object)
        normalized[missing] = np.nan
        if series.dtype.kind == "f":
            normalized[~missing] = [
                str(int(value))
                if isinstance(value, (float, np.floating)) and value.is_integer()
                else str(value)
                for value in values[~missing]
            ]
        else:
            normalized[~missing] = [str(value) for value in values[~missing]]
        frame[column] = normalized
    return frame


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
        assert (
            isinstance(self.query_batch_size, int)
            and not isinstance(self.query_batch_size, bool)
            and self.query_batch_size > 0
        ), "query_batch_size must be a positive integer"
        frame = _as_frame(X)
        assert frame.columns.is_unique, "Feature column names must be unique"
        targets = np.asarray(y)
        assert targets.ndim == 1 and len(targets) == len(frame), (
            f"Expected 1D target matching {len(frame)} rows, got shape {targets.shape}"
        )
        assert not pd.isna(targets).any(), (
            "Support labels must not contain missing values"
        )
        if targets.dtype.kind == "f":
            assert np.isfinite(targets).all(), "Support labels must be finite"
        assert type_of_target(targets) in ("binary", "multiclass"), (
            "Targets must be binary or multiclass classification labels"
        )
        model = NanoKumo.from_checkpoint(self.model, device=self.device)
        classes, labels = np.unique(targets, return_inverse=True)
        assert 2 <= len(classes) <= model.num_classes, (
            f"Checkpoint supports 2 to {model.num_classes} classes, got {len(classes)}"
        )
        # A column missing throughout support carries no fitted scale.
        columns = frame.columns[frame.notna().any()]
        assert len(columns) > 0, "No feature is observed in support"
        observed = _nullable_to_nan(frame.loc[:, columns])
        categorical = ~observed.columns.isin(
            observed.select_dtypes(include="number").columns
        )
        observed = _normalize_categoricals(observed, columns[categorical])
        encoder = ColumnTransformer(
            [
                (
                    "categorical",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=np.nan,
                    ),
                    categorical,
                )
            ],
            remainder="passthrough",
        )
        preprocess = make_pipeline(encoder, StandardScaler())
        preprocess.fit(observed)
        scaler = preprocess[-1]
        scaler.scale_ = np.where(scaler.var_ > 0, np.sqrt(scaler.var_) + 1e-6, 1.0)
        support = np.clip(
            np.asarray(preprocess.transform(observed), dtype=np.float64), -100.0, 100.0
        )
        x_support = torch.as_tensor(support, dtype=torch.float32, device=self.device)
        y_support = torch.as_tensor(labels, dtype=torch.long, device=self.device)[None]

        self.model_ = model
        self.classes_ = classes
        self.n_features_in_ = frame.shape[1]
        self.input_columns_ = frame.columns
        self._fitted_on_dataframe_ = isinstance(X, pd.DataFrame)
        if self._fitted_on_dataframe_ and all(
            isinstance(column, str) for column in frame.columns
        ):
            self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.columns_ = columns
        self.categorical_columns_ = columns[categorical]
        self.preprocess_ = preprocess
        self.x_support_ = x_support
        self.y_support_ = y_support
        return self

    @torch.inference_mode()
    def predict_proba(self, X):
        check_is_fitted(self)
        assert (
            isinstance(self.query_batch_size, int)
            and not isinstance(self.query_batch_size, bool)
            and self.query_batch_size > 0
        ), "query_batch_size must be a positive integer"
        frame = _as_frame(X)
        assert len(frame) > 0, "Expected at least one query row"
        assert frame.shape[1] == self.n_features_in_, (
            f"Expected {self.n_features_in_} features, got {frame.shape[1]}"
        )
        if isinstance(X, pd.DataFrame):
            if self._fitted_on_dataframe_:
                assert frame.columns.equals(self.input_columns_), (
                    "Query DataFrame columns must match fit columns"
                )
            else:
                frame = frame.set_axis(self.input_columns_, axis="columns")
        else:
            frame.columns = self.input_columns_
        query_observed = _normalize_categoricals(
            frame.loc[:, self.columns_], self.categorical_columns_
        )
        query_observed = _nullable_to_nan(query_observed)
        query = np.clip(
            np.asarray(self.preprocess_.transform(query_observed), dtype=np.float64),
            -100.0,
            100.0,
        )
        if len(self.categorical_columns_) > 0:
            missing_categorical = (
                query_observed.loc[:, self.categorical_columns_].isna().to_numpy()
            )
            query[:, : len(self.categorical_columns_)][missing_categorical] = np.nan
        probabilities = []
        for start in range(0, len(query), self.query_batch_size):
            batch = query[start : start + self.query_batch_size]
            batch = torch.as_tensor(
                batch, dtype=torch.float32, device=self.x_support_.device
            )
            x = torch.cat((self.x_support_, batch), dim=0)[None]
            logits = self.model_(x, self.y_support_)[0, :, : len(self.classes_)]
            probabilities.append(logits.softmax(dim=-1).float().cpu().numpy())
        return np.concatenate(probabilities, axis=0)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
