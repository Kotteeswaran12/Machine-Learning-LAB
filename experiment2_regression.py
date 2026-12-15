
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Create 120-row Car Mileage Dataset
rng = np.random.default_rng(15)

engine = rng.integers(800, 2500, 120)
weight = rng.integers(850, 1800, 120)

mileage = np.round(
    30 - 0.004 * engine - 0.004 * weight
    + rng.normal(0, 1.2, 120), 1
)

eco = (mileage >= 18.0).astype(int)

X = pd.DataFrame({
    "Engine_CC": engine,
    "Weight_Kg": weight
})

y1, y2 = mileage, eco

# 2. Split Dataset (80/20) and Scale
X_tr, X_te, y1_tr, y1_te, y2_tr, y2_te = train_test_split(
    X, y1, y2, test_size=0.2, random_state=15
)

sc = StandardScaler()

X_tr_s = sc.fit_transform(X_tr)
X_te_s = sc.transform(X_te)

# 3. Linear Regression
lr = LinearRegression().fit(X_tr_s, y1_tr)

p1 = lr.predict(X_te_s)

print("Linear -> MAE:",
      round(mean_absolute_error(y1_te, p1), 3),
      "| MSE:",
      round(mean_squared_error(y1_te, p1), 3),
      "| R2:",
      round(r2_score(y1_te, p1), 3))

# 4. Logistic Regression
clf = LogisticRegression().fit(X_tr_s, y2_tr)

p2 = clf.predict(X_te_s)

print("Logistic -> Acc:",
      round(accuracy_score(y2_te, p2), 3),
      "| Prec:",
      round(precision_score(y2_te, p2, zero_division=0), 3),
      "| Rec:",
      round(recall_score(y2_te, p2, zero_division=0), 3),
      "| F1:",
      round(f1_score(y2_te, p2, zero_division=0), 3))

# 5. Combined Visualisation
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))

ax[0].scatter(
    y1_te, p1,
    color="steelblue",
    edgecolors="k",
    alpha=0.75
)

ax[0].set_title("Linear Regression: Mileage")
ax[0].set_xlabel("Actual Mileage")
ax[0].set_ylabel("Predicted Mileage")

ConfusionMatrixDisplay(
    confusion_matrix(y2_te, p2),
    display_labels=["Standard", "Eco"]
).plot(ax=ax[1], colorbar=False)

ax[1].set_title("Logistic Regression: Confusion Matrix")

plt.tight_layout()
plt.show()
