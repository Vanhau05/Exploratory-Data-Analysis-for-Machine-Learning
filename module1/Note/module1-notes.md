### Module 1: Overview of Exploratory Data Analysis (EDA) for Machine Learning

Reference: [Coursera - IBM Exploratory Data Analysis for Machine Learning (Module 1)](https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/1)

---

#### 1) Goals of EDA
- **Understand the data**: structure, variable types, value ranges, distributions.
- **Detect issues**: missing values, outliers, wrong types/units, duplicates.
- **Explore relationships**: correlations, patterns, clusters, group differences.
- **Inform modeling**: suggest important features, transformations, and preprocessing.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(0)
# Simple demo: numeric distribution and class balance (connects to EDA goals)
df = pd.DataFrame({
    "value": np.r_[np.random.normal(0, 1, 300), np.random.normal(3, 1, 200)],
    "class": np.r_[np.repeat("A", 300), np.repeat("B", 200)]
})
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.histplot(df["value"], kde=True, ax=axes[0], color="#4C78A8")
axes[0].set_title("Distribution overview")
sns.countplot(data=df, x="class", ax=axes[1], palette="Set2")
axes[1].set_title("Class balance")
plt.tight_layout(); plt.show()
```

---

#### 2) Data types and visualization implications
- **Quantitative (Numeric)**: continuous or discrete. Use descriptive stats, histograms, boxplots, KDE.
- **Qualitative (Categorical)**: nominal or ordinal. Use frequency counts, bar charts, count plots.
- **Date/Time (Datetime)**: trends and seasonality. Use line charts, resampling, rolling windows.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(1)
num = np.random.gamma(shape=2.0, scale=2.0, size=400)
cat = np.random.choice(["Low", "Med", "High"], p=[0.5, 0.3, 0.2], size=400)
# Fake time series
s = pd.Series(np.random.randn(100)).cumsum()
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
sns.histplot(num, kde=True, ax=axes[0], color="#F58518"); axes[0].set_title("Numeric: Histogram")
sns.countplot(x=cat, ax=axes[1], palette="Pastel1"); axes[1].set_title("Categorical: Count plot")
axes[2].plot(s.index, s.values, color="#54A24B"); axes[2].set_title("Datetime: Line plot")
plt.tight_layout(); plt.show()
```

---

#### 3) Essential descriptive statistics
- **Central tendency**: mean, median, mode.
- **Dispersion**: variance, standard deviation, IQR, range.
- **Distribution shape**: skewness, kurtosis.
- **Association**: Pearson (continuous), Spearman (rank-based), Cramer’s V (categorical).

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(2)
x = np.random.lognormal(mean=0.0, sigma=0.7, size=500)
mean, median = np.mean(x), np.median(x)
fig, ax = plt.subplots(figsize=(6, 4))
sns.histplot(x, kde=True, ax=ax, color="#4C78A8")
ax.axvline(mean, color="#E45756", linestyle="--", label=f"Mean: {mean:.2f}")
ax.axvline(median, color="#72B7B2", linestyle=":", label=f"Median: {median:.2f}")
ax.set_title("Mean vs. Median on a skewed distribution"); ax.legend()
plt.show()
```

---

#### 4) Suggested EDA workflow
1. Load data; inspect `shape`, `info`, `head`.
2. Audit missing values and their column-wise rates.
3. Examine distributions per variable; identify potential outliers.
4. Analyze pairwise relationships (scatter, pairplot) and correlation matrix.
5. Compare distributions across groups (groupby/agg, boxplot by category).
6. Record insights and define preprocessing: scaling, transformations, encoding, imputation, outlier handling.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(3)
df = pd.DataFrame({
    "a": np.r_[np.random.randn(180), [np.nan]*20],
    "b": np.random.randn(200),
    "c": np.random.choice(["X","Y"], size=200)
})
missing_pct = df.isna().mean()
fig, ax = plt.subplots(figsize=(5, 3))
missing_pct.plot(kind="bar", color="#F58518", ax=ax)
ax.set_ylabel("Missing rate"); ax.set_title("Step 2: Missing values audit")
plt.tight_layout(); plt.show()
```

---

#### 5) Common data issues and remedies
- **Missing data**: drop (if minimal) or impute with mean/median/mode or model-based (e.g., KNNImputer, MICE).
- **Outliers**: detect via IQR or Z-score; diagnose cause (entry error vs. genuine). Remedies: winsorization, log/Box-Cox transforms, clipping, robust models.
- **Different scales**: standardization (StandardScaler), min-max scaling (MinMaxScaler), robust scaling.
- **Skewed distributions**: log/sqrt/Box-Cox/Yeo-Johnson transformations.
- **Categorical variables**: One-Hot, Target Encoding (beware of leakage).

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(4)
x = np.random.lognormal(mean=2.0, sigma=0.8, size=600)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(x, kde=True, ax=axes[0], color="#4C78A8"); axes[0].set_title("Original (skewed)")
sns.histplot(np.log1p(x), kde=True, ax=axes[1], color="#54A24B"); axes[1].set_title("After log1p transform")
plt.tight_layout(); plt.show()
```

---

#### 6) Chart types and when to use them
- **Histogram & KDE**: assess distribution and skew.
- **Boxplot/Violin**: outliers and distribution shape across groups.
- **Scatter/Pairplot**: bivariate relationships, linear/nonlinear patterns, clusters.
- **Correlation heatmap**: quick view of strongly related variables.
- **Bar/Count plot**: frequencies for categories and group comparisons.
- **Line plot (time series)**: trend, seasonality, and cycles.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(5)
df = pd.DataFrame({
    "x": np.random.randn(200),
    "y": np.random.randn(200) * 0.5 + 0.6,
    "g": np.random.choice(["A","B"], size=200)
})
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
sns.scatterplot(data=df, x="x", y="y", hue="g", ax=axes[0]); axes[0].set_title("Scatter by group")
sns.boxplot(data=df, x="g", y="y", ax=axes[1]); axes[1].set_title("Boxplot by group")
sns.heatmap(df[["x","y"]].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1, ax=axes[2]); axes[2].set_title("Correlation heatmap")
plt.tight_layout(); plt.show()
```

---

#### 7) Python examples (Seaborn/Matplotlib)

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid", context="talk")

# Synthetic data
after_seed = np.random.seed(42)
size = 500
age = np.random.normal(35, 10, size).clip(18, 70)
income = np.random.lognormal(mean=10.5, sigma=0.5, size=size)  # right-skewed
segment = np.random.choice(["A", "B", "C"], size=size, p=[0.4, 0.4, 0.2])

# Introduce a positive relationship between age and log(income)
income = income * (1 + 0.01 * (age - age.mean()))

# Add a few income outliers
outlier_idx = np.random.choice(range(size), size=5, replace=False)
income[outlier_idx] *= 5

# Build DataFrame
df = pd.DataFrame({
    "age": age,
    "income": income,
    "segment": segment
})

# 1) Descriptive statistics
print(df.describe(include="all"))
print(df.segment.value_counts())

# 2) Missing values (simulated)
df_missing = df.copy()
df_missing.loc[np.random.choice(df.index, 20, replace=False), "income"] = np.nan

missing_pct = df_missing.isna().mean().sort_values(ascending=False)
print(missing_pct)

# 3) Distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df["age"], kde=True, ax=axes[0], color="#4C78A8")
axes[0].set_title("Age distribution")
sns.histplot(df["income"], kde=True, ax=axes[1], color="#F58518")
axes[1].set_title("Income distribution (right-skewed)")
plt.tight_layout()
plt.show()

# 4) Boxplot by group
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="segment", y="income", palette="Set2")
plt.title("Income by segment")
plt.show()

# 5) Bivariate relationship
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x="age", y="income", hue="segment", alpha=0.7)
plt.title("Age vs. income")
plt.show()

# 6) Correlation (use log to reduce skew)
df_corr = df.assign(log_income=np.log1p(df["income"]))
plt.figure(figsize=(5, 4))
sns.heatmap(df_corr[["age", "log_income"]].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation (age, log_income)")
plt.show()

# 7) Violin plot comparison
plt.figure(figsize=(6, 4))
sns.violinplot(data=df, x="segment", y="income", palette="Pastel1", cut=0)
plt.title("Income distribution by segment")
plt.show()
```

---

#### 8) Quick EDA checklist
- Validate schema (types, units, reasonable ranges) and remove duplicates.
- Compute descriptive stats; check distributions and outliers per column.
- Visualize key variables and compare across groups.
- Review correlations and bivariate relationships for core variables.
- Capture insights and decide on preprocessing for modeling.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(6)
df = pd.DataFrame({
    "feat1": np.random.randn(150),
    "feat2": np.random.randn(150) * 0.7 + 0.3,
    "target": np.random.choice([0,1], size=150)
})
sns.pairplot(df, hue="target", corner=True)
plt.suptitle("Checklist visualization: quick pairplot", y=1.02)
plt.show()
```

---

#### 9) Citation
- Coursera: IBM Exploratory Data Analysis for Machine Learning – Module 1. Link: `https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/1`

