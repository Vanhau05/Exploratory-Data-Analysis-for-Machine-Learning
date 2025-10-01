### Module 5: From EDA to Feature Pipelines and Model Readiness

Reference: [Coursera - IBM Exploratory Data Analysis for Machine Learning (Module 5)](https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/5)

---

#### 1) Framing the problem and defining targets
- Clarify prediction objective and success metrics (accuracy, F1, ROC-AUC, RMSE, MAE).
- Identify target variable type (regression vs. classification) and implications for EDA.
- Establish data constraints: time horizon, leakage risks, business rules.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(0)
df = pd.DataFrame({
    "feat1": np.random.randn(500),
    "feat2": np.random.randn(500)*0.5 + 0.3,
    "target": np.random.choice([0,1], size=500, p=[0.6,0.4])
})
sns.pairplot(df, hue="target", corner=True)
plt.suptitle("Problem framing: target separability", y=1.02); plt.show()
```

---

#### 2) Train/validation/test splits and data leakage
- Split early; keep test set untouched. Typical: train/val/test (e.g., 60/20/20) or CV.
- Do all preprocessing/feature engineering using fit on train only, then transform val/test.

Example figure/code:
```python
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
np.random.seed(1)
X = pd.DataFrame({"x1": np.random.randn(1000), "x2": np.random.randn(1000)})
y = (X["x1"]*0.8 - X["x2"]*0.5 + np.random.randn(1000)*0.5 > 0).astype(int)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=1)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=1)
print(X_train.shape, X_val.shape, X_test.shape)
```

---

#### 3) Reproducible feature engineering with pipelines
- Use scikit-learn `Pipeline`/`ColumnTransformer` to codify transformations.
- Separate numeric and categorical processing; avoid leakage by fitting scalers/encoders on train.

Example figure/code:
```python
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
np.random.seed(2)
# Toy mixed data
df = pd.DataFrame({
    "age": np.random.randint(18, 70, 600),
    "income": np.random.lognormal(10.5, 0.6, 600),
    "city": np.random.choice(["Hanoi","HCMC","Danang"], 600),
    "y": np.random.choice([0,1], 600, p=[0.65,0.35])
})
X, y = df.drop(columns=["y"]), df["y"]
num_cols = ["age","income"]; cat_cols = ["city"]
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ]
)
model = Pipeline(steps=[("prep", preprocess), ("clf", LogisticRegression(max_iter=1000))])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:,1]
print("ROC-AUC:", roc_auc_score(y_test, proba))
```

---

#### 4) Feature scaling, transformations, and interactions
- Standardization, min-max scaling, robust scaling; log/Box-Cox/Yeo-Johnson for skew.
- Polynomial features and interactions can capture nonlinearities (beware overfitting).

Example figure/code:
```python
import numpy as np, pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
np.random.seed(3)
X = np.linspace(-3, 3, 200)[:, None]
y = 0.5*X[:,0]**2 - 0.2*X[:,0] + 0.3 + np.random.randn(200)*0.2
poly_model = Pipeline([
    ("scale", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("lin", LinearRegression())
])
poly_model.fit(X, y)
y_hat = poly_model.predict(X)
print("R^2:", r2_score(y, y_hat))
```

---

#### 5) Feature selection and dimensionality reduction
- Filter (variance, correlation), wrapper (RFE), and embedded (L1, trees) methods.
- PCA/UMAP/t-SNE for structure visualization and noise reduction.

Example figure/code:
```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
X, y = make_classification(n_samples=500, n_features=20, n_informative=5, random_state=4)
selector = SelectKBest(f_classif, k=8)
X_new = selector.fit_transform(X, y)
print("Selected indices:", selector.get_support(indices=True))
print("Reduced shape:", X_new.shape)
```

---

#### 6) Target leakage checks and data ethics
- Audit features that use information unavailable at prediction time; remove or lag them.
- Respect privacy and fairness; consider bias and disparate impact, especially with sensitive attributes.

Example figure/code (temporal leakage check):
```python
import numpy as np, pandas as pd
np.random.seed(4)
df = pd.DataFrame({
    "event_time": pd.date_range("2024-01-01", periods=100, freq="D"),
    "feat_future": np.random.randn(100).cumsum(),
    "target": (np.random.randn(100).cumsum() > 0).astype(int)
})
df = df.sort_values("event_time")
df["feat_future_lag1"] = df["feat_future"].shift(1)
print(df[["feat_future", "feat_future_lag1"]].head(3))
```

---

#### 7) Model evaluation basics tied to EDA
- Choose metrics aligned with the problem; inspect class balance, calibration, and error analysis.
- Use learning curves to diagnose bias/variance; use cross-validation for stability.

Example figure/code:
```python
import numpy as np, pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt
np.random.seed(5)
X, y = make_classification(n_samples=1500, n_features=10, weights=[0.7,0.3], random_state=5)
train_sizes, train_scores, val_scores = learning_curve(LogisticRegression(max_iter=1000), X, y, cv=5, scoring="roc_auc")
plt.plot(train_sizes, train_scores.mean(axis=1), label="Train")
plt.plot(train_sizes, val_scores.mean(axis=1), label="CV")
plt.title("Learning curve (ROC-AUC)"); plt.xlabel("Training samples"); plt.ylabel("Score"); plt.legend(); plt.show()
```

---

#### 8) Packaging EDA and features into reproducible artifacts
- Version datasets and code; freeze random seeds and environments.
- Export trained transformers/encoders; document data contracts and schema.

Example figure/code (persist pipeline):
```python
import joblib
# Assuming `model` is the trained pipeline from above
joblib.dump(model, "eda_feature_pipeline.joblib")
loaded = joblib.load("eda_feature_pipeline.joblib")
```

---

#### 9) End-to-end mini case study (toy example)
- Combine: data split -> preprocessing -> feature engineering -> model -> evaluation.

Example code:
```python
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
np.random.seed(6)
df = pd.DataFrame({
    "age": np.random.randint(18, 70, 800),
    "income": np.random.lognormal(10.5, 0.7, 800),
    "city": np.random.choice(["Hanoi","HCMC","Danang"], 800),
    "y": np.random.choice([0,1], 800, p=[0.65,0.35])
})
X, y = df.drop(columns=["y"]), df["y"]
num_cols = ["age","income"]; cat_cols = ["city"]
preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])
clf = Pipeline([("prep", preprocess), ("logreg", LogisticRegression(max_iter=1000))])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=6)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))
```

---

#### 10) Citation
- Coursera: IBM Exploratory Data Analysis for Machine Learning – Module 5. Link: `https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/5`
