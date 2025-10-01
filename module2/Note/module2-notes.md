### Module 2: Retrieving and Cleaning Data for EDA and ML

Reference: [Coursera - IBM Exploratory Data Analysis for Machine Learning (Module 2)](https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/2)

---

#### 1) Data retrieval: files, databases, and web
- **Local files**: CSV, JSON, Excel, Parquet; use `pandas.read_*` loaders.
- **Relational databases (SQL)**: connect via drivers (e.g., SQLite, PostgreSQL), query with SQL and load into DataFrames.
- **APIs/Web**: `requests` for REST/JSON, HTML scraping with `BeautifulSoup` (respect robots/ToS).

Example figure/code:
```python
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt

# CSV
csv_df = pd.DataFrame({"x": [1,2,3,4], "y": [2,1,3,4]})
ax = csv_df.plot(kind="bar", x="x", y="y", title="Loaded from CSV (demo)")
plt.tight_layout(); plt.show()

# SQLite (demo in-memory)
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE sales (id INTEGER, amount REAL)")
con.executemany("INSERT INTO sales VALUES (?, ?)", [(1,100.0),(2,150.5),(3,120.0)])
sql_df = pd.read_sql_query("SELECT * FROM sales", con)
sql_df.plot(x="id", y="amount", kind="line", marker="o", title="Query from SQLite"); plt.show()
con.close()
```

---

#### 2) Data profiling and schema checks
- Verify column types, nullability, unique keys, ranges, and units.
- Compute table/column-level stats (distinct counts, missing rates).
- Validate assumptions early to prevent downstream issues.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(0)
df = pd.DataFrame({
    "id": range(1, 101),
    "age": np.random.randint(18, 70, 100),
    "income": np.random.lognormal(10.5, 0.4, 100)
})
profile = pd.DataFrame({
    "null_rate": df.isna().mean(),
    "n_unique": df.nunique(),
    "dtype": df.dtypes.astype(str)
})
print(profile)
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
sns.barplot(x=profile.index, y=profile["n_unique"], ax=axes[0])
axes[0].set_title("Unique counts by column")
sns.barplot(x=profile.index, y=profile["null_rate"], ax=axes[1])
axes[1].set_title("Null rates by column")
plt.tight_layout(); plt.show()
```

---

#### 3) Handling missing data
- Strategies: drop rows/columns (when safe), impute (mean/median/mode), or model-based imputers.
- Visualize missingness; consider MNAR/MAR/MCAR.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
np.random.seed(1)
df = pd.DataFrame({
    "a": np.where(np.random.rand(200) < 0.1, np.nan, np.random.randn(200)),
    "b": np.where(np.random.rand(200) < 0.2, np.nan, np.random.randn(200))
})
fig, ax = plt.subplots(figsize=(5, 3))
sns.heatmap(df.isna(), cbar=False, ax=ax)
ax.set_title("Missingness map"); plt.tight_layout(); plt.show()
imp = SimpleImputer(strategy="median")
df_imp = pd.DataFrame(imp.fit_transform(df), columns=df.columns)
```

---

#### 4) Outlier detection and treatment
- Use **IQR rule** or **Z-score** for continuous variables; verify domain knowledge.
- Options: cap/winsorize, transform (log/Box-Cox), or use robust estimators.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(2)
x = np.r_[np.random.normal(0, 1, 300), np.random.normal(5, 0.5, 10)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(x=x, ax=axes[0]); axes[0].set_title("Boxplot: outliers visible")
sns.histplot(x, kde=True, ax=axes[1]); axes[1].set_title("Histogram with tail")
plt.tight_layout(); plt.show()
# IQR capping demo
q1, q3 = np.percentile(x, [25, 75]); iqr = q3 - q1
low, high = q1 - 1.5*iqr, q3 + 1.5*iqr
x_capped = np.clip(x, low, high)
```

---

#### 5) Type casting, parsing, and normalization
- Fix types (e.g., parse dates, categorical casting) and standardize units.
- Normalize/scale numeric features for modeling and fair comparisons.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
np.random.seed(3)
df = pd.DataFrame({
    "height_cm": np.random.normal(170, 10, 200),
    "weight_kg": np.random.normal(70, 12, 200)
})
scalers = {
    "standard": StandardScaler(),
    "minmax": MinMaxScaler()
}
scaled = {name: scalers[name].fit_transform(df) for name in scalers}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.scatterplot(x=df["height_cm"], y=df["weight_kg"], ax=axes[0])
axes[0].set_title("Original scale")
sns.scatterplot(x=scaled["standard"][:,0], y=scaled["standard"][:,1], ax=axes[1])
axes[1].set_title("Standard scaled")
plt.tight_layout(); plt.show()
```

---

#### 6) Encoding categorical variables
- One-Hot encoding for nominal features; consider high-cardinality techniques (e.g., target encoding) carefully.
- Keep train/validation separation to avoid leakage.

Example figure/code:
```python
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

X = pd.DataFrame({"city": ["Hanoi","HCMC","Danang","Hanoi"]})
ohe = OneHotEncoder(sparse_output=False)
Xt = ohe.fit_transform(X[["city"]])
print(pd.DataFrame(Xt, columns=ohe.get_feature_names_out(["city"])) )
```

---

#### 7) Text and datetime basics (for completeness)
- Text: lowercasing, tokenization, stopword removal; simple frequency features (bag-of-words/TF-IDF) for EDA.
- Datetime: parse to `datetime64`, extract components (year, month, weekday), resample for trends.

Example figure/code:
```python
import numpy as np, pandas as pd, matplotlib.pyplot as plt
rng = pd.date_range("2024-01-01", periods=60, freq="D")
series = pd.Series(np.random.randn(len(rng))).cumsum()
ax = series.plot(title="Rolling trend (demo)")
plt.tight_layout(); plt.show()
```

---

#### 8) Practical cleaning checklist
- Validate schema and constraints; correct types and parse dates.
- Audit duplicates and missingness; decide drop vs. impute.
- Handle outliers with domain awareness.
- Standardize units and scales; encode categorical variables.
- Document assumptions and decisions for reproducibility.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(7)
df = pd.DataFrame({
    "num1": np.random.randn(150),
    "num2": np.random.randn(150) * 0.5 + 1.0,
    "cat": np.random.choice(["A","B"], size=150)
})
sns.pairplot(df, hue="cat", corner=True)
plt.suptitle("Cleaning checklist: quick pairwise check", y=1.02)
plt.show()
```

---

#### 9) Citation
- Coursera: IBM Exploratory Data Analysis for Machine Learning – Module 2. Link: `https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/2`
