
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Load Digits Dataset
digits = load_digits()

X, y = digits.data, digits.target

print("Shape:", X.shape, "| Classes:", list(digits.target_names))

# 2. Split Dataset (80/20) and Scale
X_tr, X_te, y_tr, y_te = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

sc = StandardScaler()

X_tr_s = sc.fit_transform(X_tr)
X_te_s = sc.transform(X_te)

# 3. Train SVM and Predict
svm = SVC(
    kernel="rbf",
    random_state=42
).fit(X_tr_s, y_tr)

pred = svm.predict(X_te_s)

# 4. Accuracy and Confusion Matrix
print("Actual:", y_te[:10])
print("Predicted:", pred[:10])

print("Accuracy Score:",    
      round(accuracy_score(y_te, pred), 4))

cm = confusion_matrix(y_te, pred)

print("Confusion Matrix:\n", cm)

# 5. Plot Confusion Matrix
ConfusionMatrixDisplay(
    cm,
    display_labels=digits.target_names
).plot(cmap="Greens", colorbar=False)

plt.title("SVM Classifier - Digits Dataset")
plt.tight_layout()
plt.show()
