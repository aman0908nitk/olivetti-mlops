"""
train.py
--------
Loads the Olivetti Faces dataset, splits it 70/30, trains a
DecisionTreeClassifier, and saves the model to savedmodel.pth using joblib.

Why joblib?
  - joblib is the recommended way to persist scikit-learn models.
  - Despite the .pth extension (normally used for PyTorch), joblib works
    perfectly — the extension is just a filename, joblib doesn't care.
"""

import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# ── 1. Load the dataset ──────────────────────────────────────────────────────
# fetch_olivetti_faces() downloads 400 grayscale 64×64 face images
# (40 people × 10 photos each).
# data   → shape (400, 4096)  — each image flattened to a 1-D vector of pixels
# target → shape (400,)       — integer label 0-39 identifying the person
print("Loading Olivetti Faces dataset...")
faces = fetch_olivetti_faces(shuffle=True, random_state=42)
X = faces.data    # pixel values, already normalised to [0.0, 1.0]
y = faces.target  # person ID

print(f"  Dataset shape : {X.shape}")   # (400, 4096)
print(f"  Number of classes : {len(set(y))}")  # 40

# ── 2. Train / Test Split ────────────────────────────────────────────────────
# test_size=0.30  → 30 % goes to test  (120 samples)
# 70 % stays for training              (280 samples)
# stratify=y ensures every person has roughly equal representation in both sets.
# random_state=42 makes the split reproducible.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)
print(f"\nSplit → train: {X_train.shape[0]} samples | test: {X_test.shape[0]} samples")

# ── 3. Train the model ───────────────────────────────────────────────────────
# DecisionTreeClassifier builds a tree of if/else rules on pixel values.
# random_state=42 keeps the tree deterministic across runs.
print("\nTraining DecisionTreeClassifier...")
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Quick training-set accuracy to confirm the model learned something.
train_acc = clf.score(X_train, y_train)
print(f"  Training accuracy : {train_acc * 100:.2f}%")

# ── 4. Save the model ────────────────────────────────────────────────────────
# joblib.dump() serialises the entire fitted classifier object to disk.
# Any script that calls joblib.load('savedmodel.pth') gets back the exact
# same object with all its learned parameters.
MODEL_PATH = "savedmodel.pth"
joblib.dump(clf, MODEL_PATH)
print(f"\nModel saved to '{MODEL_PATH}' ✓")
