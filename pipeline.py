import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree

# Ensure plots folder exists
os.makedirs("plots", exist_ok=True)

# --- Load Dataset ---
data_path = "data/merged_dataset"

if os.path.exists(data_path + ".csv"):
    df = pd.read_csv(data_path + ".csv")
    print("Loaded merged_dataset.csv")
elif os.path.exists(data_path + ".xlsx"):
    df = pd.read_excel(data_path + ".xlsx")
    print("Loaded merged_dataset.xlsx")
else:
    raise FileNotFoundError("❌ merged_dataset not found in data/")

print("Dataset shape before cleaning:", df.shape)

# --- Keep Only Numeric Columns ---
df_numeric = df.select_dtypes(include=[np.number])
print("Using only numeric columns:", list(df_numeric.columns))

# Ensure at least 2 columns remain (features + target)
if df_numeric.shape[1] < 2:
    raise ValueError("❌ Not enough numeric columns in dataset to train a model.")

# Define Features (X) and Target (y) = last column
X = df_numeric.iloc[:, :-1]
y = df_numeric.iloc[:, -1]

# --- Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Linear Regression ---
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

# Plot regression predictions vs actual
plt.figure(figsize=(7, 5))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
sns.lineplot(x=y_test, y=y_test, color="red", label="Perfect Fit")
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Regression Results")
plt.legend()
plt.tight_layout()
plt.savefig("plots/regression.png")
plt.close()
print("Saved plots/regression.png")

# --- Decision Tree ---
tree = DecisionTreeRegressor(max_depth=4, random_state=42)
tree.fit(X_train, y_train)

plt.figure(figsize=(12, 6))
plot_tree(tree, feature_names=X.columns, filled=True, fontsize=8)
plt.title("Decision Tree Structure")
plt.tight_layout()
plt.savefig("plots/tree.png")
plt.close()
print("Saved plots/tree.png")

# --- Feature Importances ---
importances = tree.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(x=feat_imp.values, y=feat_imp.index, palette="viridis")
plt.title("Feature Importances")
plt.tight_layout()
plt.savefig("plots/feature_importance.png")
plt.close()
print("Saved plots/feature_importance.png")

print("✅ Pipeline completed successfully. All plots are saved in /plots")
