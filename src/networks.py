"""Two neural networks that read the last days in order: an LSTM and a Transformer.

The other models see one row per forecast. These see a sequence, one row per
day, so they could pick up patterns like smog building for a week.

An LSTM reads the days one by one and carries a memory along. A Transformer
looks at all days at once and learns which ones to pay attention to.

Needs PyTorch: pip install -r requirements-networks.txt
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from backtest import Model, feature_names
from models import regression_inputs

VALIDATION_DAYS = 365   # the last year of training data decides when to stop
MAX_ROUNDS, PATIENCE = 80, 10
BATCH = 64
RESTARTS = 5            # networks start from random weights, so average a few


class LSTM(nn.Module):
    def __init__(self, inputs: int, days: int, size: int) -> None:
        super().__init__()
        self.read = nn.LSTM(inputs, size, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        memory, _ = self.read(x)
        return self.out(memory[:, -1]).squeeze(-1)   # the memory after the last day


class Transformer(nn.Module):
    def __init__(self, inputs: int, days: int, size: int) -> None:
        super().__init__()
        self.enter = nn.Linear(inputs, size)
        # Attention has no sense of order, so each position gets its own learned signature.
        self.position = nn.Parameter(torch.randn(1, days, size) * 0.02)
        self.attend = nn.TransformerEncoderLayer(size, nhead=4, dim_feedforward=2 * size, dropout=0.2,
                                                 batch_first=True, norm_first=True)
        self.out = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.attend(self.enter(x) + self.position)[:, -1]).squeeze(-1)


def sequences(table: pd.DataFrame, made_on: pd.DatetimeIndex, days: int,
              middle: pd.Series, spread: pd.Series) -> torch.Tensor:
    """The rows of the last `days` days up to each forecast. A missing value counts as average."""
    scaled = ((regression_inputs(table) - middle) / spread).fillna(0)
    past = [scaled.reindex(made_on - pd.Timedelta(days=back)).fillna(0).to_numpy()
            for back in range(days - 1, -1, -1)]
    return torch.tensor(np.stack(past, axis=1), dtype=torch.float32)


def train(net: nn.Module, x: torch.Tensor, y: torch.Tensor, rounds: int,
          check: tuple[torch.Tensor, torch.Tensor] | None = None) -> list[float]:
    """Returns the error on the check data after every round, if there is any."""
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    errors = []
    for _ in range(rounds):
        net.train()
        for rows in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            nn.functional.mse_loss(net(x[rows]), y[rows]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        if check:
            errors.append(nn.functional.mse_loss(predict(net, check[0]), check[1]).item())
            if len(errors) - int(np.argmin(errors)) > PATIENCE:
                break
    return errors


def predict(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    net.eval()
    with torch.no_grad():
        return net(x)


def network(kind: type[nn.Module], table: pd.DataFrame, days: int = 14, size: int = 32,
            restarts: int = RESTARTS) -> Model:
    """A model for `backtest.run`. It gets the table to look up earlier days, without the answers."""
    features = table[feature_names(table)]

    def model(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
        inputs = regression_inputs(train_x)
        middle, spread = inputs.mean(), inputs.std(ddof=0)
        spread = spread.where(spread > 0, 1)
        x = sequences(features, train_x.index, days, middle, spread)
        log_y = np.log(train_y.to_numpy())
        base, scale = log_y.mean(), log_y.std()
        y = torch.tensor((log_y - base) / scale, dtype=torch.float32)
        new = sequences(features, test_x.index, days, middle, spread)

        old = torch.tensor(train_x.index < train_x.index[-1] - pd.Timedelta(days=VALIDATION_DAYS))
        checked, forecasts = [], []
        for seed in range(restarts):
            torch.manual_seed(seed)
            net = kind(x.shape[2], days, size)
            errors = train(net, x[old], y[old], MAX_ROUNDS, check=(x[~old], y[~old]))
            rounds = int(np.argmin(errors)) + 1
            # Judge the misses where it stopped, then start over with every day included.
            for final in (False, True):
                torch.manual_seed(seed)
                net = kind(x.shape[2], days, size)
                rows = torch.ones_like(old) if final else old
                train(net, x[rows], y[rows], rounds)
                (forecasts if final else checked).append(predict(net, new if final else x[~old]).numpy())
        # The same correction for the log as in linear regression, but from days the
        # network had not trained on: a network can fit its own training days too well.
        leftover = log_y[~old.numpy()] - (np.mean(checked, axis=0) * scale + base)
        correction = np.exp(leftover - leftover.mean()).mean()
        return np.exp(np.mean(forecasts, axis=0) * scale + base) * correction

    return model
