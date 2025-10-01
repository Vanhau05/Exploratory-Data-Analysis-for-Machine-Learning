### Module 3: Exploratory Data Analysis and Feature Engineering

Reference: [Coursera - IBM Exploratory Data Analysis for Machine Learning (Module 3)](https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/3)

---

#### 1) Univariate analysis
- Examine distributions and summary stats of single variables.
- Identify skew, heavy tails, and potential outliers.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(0)
x = np.random.lognormal(mean=0.0, sigma=0.7, size=600)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(x, kde=True, ax=axes[0], color="#4C78A8"); axes[0].set_title("Histogram + KDE")
sns.boxplot(x=x, ax=axes[1], color="#72B7B2"); axes[1].set_title("Boxplot")
plt.tight_layout(); plt.show()
```

---

#### 2) Bivariate and multivariate analysis
- Study relationships between variables using scatterplots, grouped boxplots, pairplots.
- Assess linearity, heteroscedasticity, and interactions.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(1)
df = pd.DataFrame({
    "x1": np.random.randn(300),
    "x2": np.random.randn(300) * 0.6 + 0.2,
    "group": np.random.choice(["A","B"], size=300)
})
df["y"] = 2*df["x1"] - 1.5*df["x2"] + (df["group"]=="A").astype(int) + np.random.randn(300)*0.5
sns.pairplot(df, vars=["x1","x2","y"], hue="group", corner=True)
plt.suptitle("Pairwise relationships", y=1.02); plt.show()
```

---

#### 3) Correlation and association
- Use Pearson/Spearman for numeric; Cramer’s V or Theil’s U for categorical relations.
- Visualize with correlation heatmaps; beware of multicollinearity.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(2)
df = pd.DataFrame({
    "a": np.random.randn(250),
    "b": np.random.randn(250) * 0.5 + 0.5,
    "c": np.random.randn(250) * 0.2 - 0.1
})
# induce correlation between a and b
df["b"] = df["b"] + 0.8 * df["a"]
plt.figure(figsize=(5,4))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation heatmap"); plt.show()
```

---

#### 4) Feature engineering basics
- Create features via arithmetic combinations, ratios, interaction terms.
- Aggregate and encode categorical variables; extract textual and time-derived features.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(3)
df = pd.DataFrame({
    "length": np.random.normal(10, 2, 300),
    "width": np.random.normal(4, 1, 300)
})
df["area"] = df["length"] * df["width"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.scatterplot(data=df, x="length", y="width", ax=axes[0])
axes[0].set_title("Original features")
sns.scatterplot(data=df, x="length", y="area", ax=axes[1])
axes[1].set_title("Engineered feature: area")
plt.tight_layout(); plt.show()
```

---

#### 5) Variable transformation
- Reduce skew and stabilize variance using log/sqrt/Box-Cox/Yeo-Johnson.
- Standardize/normalize to assist distance-based or gradient methods.

Example figure:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(4)
x = np.random.lognormal(mean=1.5, sigma=0.9, size=600)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(x, kde=True, ax=axes[0], color="#4C78A8"); axes[0].set_title("Original skewed")
sns.histplot(np.log1p(x), kde=True, ax=axes[1], color="#54A24B"); axes[1].set_title("After log1p")
plt.tight_layout(); plt.show()
```

---

#### 6) Feature selection overview
- Filter methods: variance threshold, correlation filters, mutual information.
- Wrapper/embedded: recursive feature elimination, regularization (L1/L2), tree-based importance.

Example figure/code:
```python
import numpy as np, pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel

X, y = make_classification(n_samples=400, n_features=10, n_informative=4, random_state=5)
clf = LogisticRegression(penalty="l1", solver="liblinear", random_state=5)
clf.fit(X, y)
selector = SelectFromModel(clf, prefit=True, max_features=6)
selected_idx = selector.get_support(indices=True)
print("Selected feature indices:", selected_idx)
```

---

#### 7) Dimensionality reduction (PCA)
- PCA summarizes variance across correlated features; aids visualization and modeling.
- Standardize features before PCA; inspect explained variance ratio.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
np.random.seed(6)
X = np.random.randn(400, 5)
X[:,2] += 0.8*X[:,0]  # induce correlation
X[:,3] += 0.5*X[:,1]
sc = StandardScaler(); Xs = sc.fit_transform(X)
pca = PCA(n_components=2, random_state=6).fit(Xs)
Xp = pca.transform(Xs)
print("Explained variance ratio:", pca.explained_variance_ratio_)
plt.figure(figsize=(5,4))
plt.scatter(Xp[:,0], Xp[:,1], s=15, alpha=0.6)
plt.title("PCA projection to 2D"); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.show()
```

---

#### 8) EDA to modeling handoff checklist
- Lock data definitions; freeze cleaning/feature steps in code/pipelines.
- Re-check leakage risks; ensure train/validation/test separation.
- Document chosen features, transformations, and rationale.

Example figure/code:
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(7)
df = pd.DataFrame({
    "feat1": np.random.randn(200),
    "feat2": np.random.randn(200)*0.8 + 0.2,
    "target": np.random.choice([0,1], size=200)
})
sns.pairplot(df, hue="target", corner=True)
plt.suptitle("Handoff: final feature review", y=1.02); plt.show()
```

---

#### 9) Citation
- Coursera: IBM Exploratory Data Analysis for Machine Learning – Module 3. Link: `https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/3`
