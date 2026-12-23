"""Небольшая бинарная нейросеть для Pipeline и GridSearchCV."""

from copy import deepcopy

import numpy as np
import torch
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted, validate_data
from torch import nn


def to_tensor(values):
    """После OneHotEncoder матрица признаков может быть разреженной."""
    if issparse(values):
        values = values.toarray()
    return torch.as_tensor(np.asarray(values), dtype=torch.float32)


def make_net(n_in, hidden):
    # Последний слой выдаёт один логит для каждого пассажира.
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, 1))


class TorchMLP(ClassifierMixin, BaseEstimator):
    """Классификатор с одним скрытым слоем и одним шагом Adam на эпоху."""

    def __init__(self, hidden=16, lr=0.01, epochs=100, random_state=42, weight_decay=0.0):
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.random_state = random_state
        self.weight_decay = weight_decay

    def fit(self, X, y, *, validation_data=None, patience=None):
        """Обучить сеть с нуля на подготовленных числовых признаках.

        Для графика можно передать (X_val, y_val). X_val нужно преобразовать
        тем же препроцессором, который обучен на X. При заданном patience
        восстанавливаем веса эпохи с минимальной потерей на валидации.
        """
        if self.epochs < 1:
            raise ValueError("Нужна хотя бы одна эпоха")
        if patience is not None and (patience < 1 or validation_data is None):
            raise ValueError("Для ранней остановки нужны validation_data и patience >= 1")

        X, y = validate_data(self, X, y, accept_sparse=True, dtype=np.float32)
        encoder = LabelEncoder().fit(y)
        if len(encoder.classes_) != 2:
            raise ValueError("Нужны два класса")
        self.classes_ = encoder.classes_
        x_train = to_tensor(X)
        y_train = to_tensor(encoder.transform(y))
        if validation_data is not None:
            X_val, y_val = validate_data(
                self, *validation_data, reset=False, accept_sparse=True, dtype=np.float32
            )
            x_val = to_tensor(X_val)
            y_val = to_tensor(encoder.transform(y_val))

        # Повторный fit начинает с новых весов. Состояние генератора снаружи сохраняется.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.random_state)
            self.net_ = make_net(self.n_features_in_, self.hidden)
        optimizer = torch.optim.Adam(
            self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.BCEWithLogitsLoss()
        self.losses_ = []
        self.val_losses_ = []
        self.best_epoch_ = None
        best_loss = float("inf")
        best_state = None

        for epoch in range(1, self.epochs + 1):
            self.net_.train()
            optimizer.zero_grad()
            logits = self.net_(x_train).squeeze(1)
            loss = criterion(logits, y_train)
            loss.backward()
            optimizer.step()

            # Обе кривые соответствуют одним и тем же весам после шага Adam.
            self.net_.eval()
            with torch.no_grad():
                train_loss = criterion(self.net_(x_train).squeeze(1), y_train)
                self.losses_.append(train_loss.item())
                if validation_data is None:
                    continue
                val_loss = criterion(self.net_(x_val).squeeze(1), y_val).item()
                self.val_losses_.append(val_loss)

            if not np.isfinite(val_loss):
                raise ValueError("Потери на валидации не конечны. Проверьте данные и шаг обучения.")
            if val_loss < best_loss:
                best_loss = val_loss
                self.best_epoch_ = epoch
                if patience is not None:
                    best_state = deepcopy(self.net_.state_dict())
            elif patience is not None and epoch - self.best_epoch_ >= patience:
                break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        check_is_fitted(self, "net_")
        X = validate_data(self, X, reset=False, accept_sparse=True, dtype=np.float32)
        self.net_.eval()
        logits = self.net_(to_tensor(X)).squeeze(1)
        p = torch.sigmoid(logits).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        indices = self.predict_proba(X).argmax(axis=1)
        return self.classes_[indices]
