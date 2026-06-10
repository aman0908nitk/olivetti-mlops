"""
test.py
-------
Loads the saved DecisionTreeClassifier from 'savedmodel.pth', reconstructs
the same test split used during training, and prints the test accuracy.

Important: We use the SAME random_state and stratify settings as train.py so
that the test set is identical — this is the gold standard for fair evaluation.
"""

import sys
import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

# ── 1. Load the saved model ──────────────────────────────────────────────────
MODEL_PATH = "savedmodel.pth"
print(f"Loading model from '{MODEL_PATH}'...")

try:
    clf = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"ERROR: '{MODEL_PATH}' not found. Run train.py first.")
    sys.exit(1)

print(f"  Model type : {type(clf).__name__}")

# ── 2. Re-create the SAME dataset split ─────────────────────────────────────
# Identical parameters to train.py → identical X_test / y_test.
print("\nReloading dataset and reconstructing test split...")
faces = fetch_olivetti_faces(shuffle=True, random_state=42)
X = faces.data
y = faces.target

_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)
print(f"  Test samples : {X_test.shape[0]}")

# ── 3. Evaluate ──────────────────────────────────────────────────────────────
print("\nRunning predictions on test set...")
y_pred = clf.predict(X_test)

# accuracy_score = correct predictions / total predictions
correct = (y_pred == y_test).sum()
total   = len(y_test)
accuracy = correct / total

print(f"\n{'='*40}")
print(f"  Test Accuracy : {accuracy * 100:.2f}%  ({correct}/{total} correct)")
print(f"{'='*40}")
