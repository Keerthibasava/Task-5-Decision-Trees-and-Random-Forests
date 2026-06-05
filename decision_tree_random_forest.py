import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score

# Load Dataset
data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ----------------------------
# Decision Tree Classifier
# ----------------------------

decision_tree = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

decision_tree.fit(X_train, y_train)

dt_predictions = decision_tree.predict(X_test)

dt_accuracy = accuracy_score(
    y_test,
    dt_predictions
)

print("\nDecision Tree Accuracy:")
print(dt_accuracy)

# ----------------------------
# Decision Tree Visualization
# ----------------------------

plt.figure(figsize=(20,10))

plot_tree(
    decision_tree,
    filled=True,
    feature_names=data.feature_names,
    class_names=data.target_names
)

plt.title("Decision Tree Visualization")

plt.savefig("decision_tree.png")

plt.show()

# ----------------------------
# Random Forest Classifier
# ----------------------------

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train, y_train)

rf_predictions = random_forest.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)

# ----------------------------
# Feature Importance
# ----------------------------

importance = random_forest.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": data.feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:\n")
print(feature_importance.head(10))

# Feature Importance Graph

plt.figure(figsize=(10,6))

plt.barh(
    feature_importance["Feature"][:10],
    feature_importance["Importance"][:10]
)

plt.title("Top 10 Feature Importances")

plt.tight_layout()

plt.savefig("feature_importance.png")

plt.show()

# ----------------------------
# Cross Validation
# ----------------------------

cross_validation_scores = cross_val_score(
    random_forest,
    X,
    y,
    cv=5
)

print("\nCross Validation Scores:")
print(cross_validation_scores)

print("\nAverage Cross Validation Score:")
print(cross_validation_scores.mean())