import numpy as np

# Compute MAE and RMSE in the units of the inputs
def evaluate(y_true, y_pred):
    error = y_true - y_pred

    return {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
    }