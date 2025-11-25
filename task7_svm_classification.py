# ---------------------------------------------------------
# Task 7: Support Vector Machines (SVM)
# Objective: Use SVMs for linear and non-linear classification
# Tools: Scikit-learn, NumPy, Matplotlib
# ---------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm, datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------
# 1. Load dataset (Iris dataset)
# ---------------------------------------------------------

iris = datasets.load_iris()
X = iris.data[:, :2]   # Use only first 2 features for visualization
y = iris.target

# Only select 2 classes for clear boundary visualization
X = X[y != 2]
y = y[y != 2]

# ---------------------------------------------------------
# 2. Train-Test Split
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ---------------------------------------------------------
# 3. Linear SVM
# ---------------------------------------------------------

svm_linear = svm.SVC(kernel="linear")
svm_linear.fit(X_train, y_train)
y_pred_linear = svm_linear.predict(X_test)

print("\n=== Linear SVM ===")
print("Accuracy:", accuracy_score(y_test, y_pred_linear))
print(classification_report(y_test, y_pred_linear))

# ---------------------------------------------------------
# 4. Non-linear SVM (RBF Kernel)
# ---------------------------------------------------------

svm_rbf = svm.SVC(kernel="rbf", gamma="auto")
svm_rbf.fit(X_train, y_train)
y_pred_rbf = svm_rbf.predict(X_test)

print("\n=== RBF (Non-linear) SVM ===")
print("Accuracy:", accuracy_score(y_test, y_pred_rbf))
print(classification_report(y_test, y_pred_rbf))

# ---------------------------------------------------------
# 5. Plot Decision Boundaries
# ---------------------------------------------------------

def plot_decision_boundary(model, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    # Create mesh grid
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.02),
        np.arange(y_min, y_max, 0.02)
    )

    # Predict on grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot contour
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k")
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()

# Linear SVM plot
plot_decision_boundary(svm_linear, "Linear SVM Decision Boundary")

# RBF SVM plot
plot_decision_boundary(svm_rbf, "Non-linear (RBF) SVM Decision Boundary")
