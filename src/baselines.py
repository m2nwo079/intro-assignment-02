import numpy as np

# Repeat the last observed OT for every forecast step
def naive_forecast(X, H):
    last = X[:, -1, -1]
    return np.repeat(last[:, None], H, axis=1)

# Repeat the last 24 hours of OT to cover the forecast horizon
def seasonal_naive_forecast(X, H):
    day = X[:, -24:, -1]
    repeats = int(np.ceil(H / 24))
    return np.tile(day, (1, repeats))[:, :H]