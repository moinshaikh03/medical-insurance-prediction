"""
Medical Insurance Cost Prediction
---------------------------------
Sawal: Ek insan ka insurance kharcha kitna aayega, uski age, BMI, smoking wagairah dekhkar?
Is file ko chalane ke liye:  python project.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

sns.set_theme(style="whitegrid")

# ---------- STEP 1: Data load karo ----------
df = pd.read_csv("insurance.csv")
print("Rows, Columns:", df.shape)
print(df.head(), "\n")
print("Missing values:", df.isna().sum().sum())

# ---------- STEP 2: Data samjho (EDA) ----------
# Chart 1: Smoker vs non-smoker ka average kharcha
avg = df.groupby("smoker")["charges"].mean()
print("\nAverage charges by smoker:\n", avg.round(0))
plt.figure(figsize=(5, 4))
sns.barplot(x=avg.index, y=avg.values, hue=avg.index, legend=False)
plt.title("Average insurance cost: smoker vs non-smoker")
plt.ylabel("Charges ($)")
plt.tight_layout(); plt.savefig("charts/1_smoker.png", dpi=120); plt.close()

# Chart 2: Age badhne pe kharcha
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x="age", y="charges", hue="smoker", alpha=0.6)
plt.title("Age vs charges")
plt.tight_layout(); plt.savefig("charts/2_age.png", dpi=120); plt.close()

# Chart 3: BMI badhne pe kharcha
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", alpha=0.6)
plt.title("BMI vs charges")
plt.tight_layout(); plt.savefig("charts/3_bmi.png", dpi=120); plt.close()

# ---------- STEP 3: Model ke liye data tayyar karo ----------
# Text columns (sex, smoker, region) ko 0/1 numbers mein badlo
X = pd.get_dummies(df.drop(columns="charges"), drop_first=True)
y = df["charges"]

# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------- STEP 4: 2 models train karo aur compare karo ----------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=5,
                                           min_samples_leaf=10, random_state=42),
}
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results.append({"Model": name,
                    "R2 score": round(r2_score(y_test, pred), 3),
                    "Avg error ($)": round(mean_absolute_error(y_test, pred))})
results = pd.DataFrame(results)
print("\nModel comparison (test data par):\n", results.to_string(index=False))
results.to_csv("charts/model_results.csv", index=False)

# ---------- STEP 5: Kaun si cheez sabse zyada matter karti hai? ----------
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(6, 4))
imp.plot(kind="barh", color="#4C72B0")
plt.title("What affects insurance cost the most?")
plt.tight_layout(); plt.savefig("charts/4_importance.png", dpi=120); plt.close()
print("\nTop factors:\n", imp.sort_values(ascending=False).head(3).round(3))

# Predicted vs actual
pred = rf.predict(X_test)
plt.figure(figsize=(5, 5))
plt.scatter(y_test, pred, alpha=0.5)
plt.plot([0, y.max()], [0, y.max()], "r--")
plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title("Random Forest: predicted vs actual")
plt.tight_layout(); plt.savefig("charts/5_pred_vs_actual.png", dpi=120); plt.close()
print("\nDone! Charts 'charts' folder mein save ho gaye.")
