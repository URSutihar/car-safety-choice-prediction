import pandas as pd
import numpy as np

y_true = pd.read_csv("validate.csv")
y_pred = pd.read_csv("URS_XGB.csv")

y_true_np = y_true.to_numpy()
y_pred_np = y_pred.to_numpy()

epsilon = 1e-15
y_pred_clipped = np.clip(y_pred_np, epsilon, 1 - epsilon)

loss = -np.mean(np.sum(y_true_np * np.log(y_pred_clipped), axis=1))

print(f"Log Loss on validation set: {loss:.6f}")