from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
 
# ----------------------------
# 1. Load and understand data
# ----------------------------
iris = load_iris()
X = iris.data          # features: sepal length, sepal width, petal length, petal width
y = iris.target        # labels: 0=setosa, 1=versicolor, 2=virginica
 
df = pd.DataFrame(X, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(y, iris.target_names)
 
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
 
print("\nClass distribution:")
print(df["species"].value_counts())
 
print("\nBasic stats:")
print(df.describe())
 
# ----------------------------
# 2. Split into train/test sets
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")
 
# ----------------------------
# 3. Train a simple classifier
# ----------------------------
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)
 
# ----------------------------
# 4. Evaluate the model
# ----------------------------
y_pred = model.predict(X_test)
 
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
 
# ----------------------------
# 5. Feature importance (bonus insight)
# ----------------------------
print("\nFeature Importances:")
for name, importance in zip(iris.feature_names, model.feature_importances_):
    print(f"  {name}: {importance:.3f}")
 