"""
Basic Classification Model - Iris Dataset
Demonstrates: data loading, train/test split, model training, evaluation
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. LOAD AND UNDERSTAND THE DATASET
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=== Dataset Overview ===")
print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nClass distribution:\n{df['species'].value_counts()}")
print(f"\nSummary stats:\n{df.describe()}")

# 2. SPLIT INTO TRAINING AND TESTING SETS
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n=== Split ===")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# 3. APPLY A SIMPLE CLASSIFICATION ALGORITHM
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# 4. EVALUATE
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n=== Results ===")
print(f"Accuracy: {accuracy:.2%}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=iris.target_names)}")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

# 5. FEATURE IMPORTANCE
print(f"\n=== Feature Importance ===")
for name, importance in zip(iris.feature_names, model.feature_importances_):
    print(f"{name}: {importance:.3f}")
    