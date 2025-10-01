### Module 4: Inferential Statistics and Hypothesis Testing for EDA/ML

Reference: [Coursera - IBM Exploratory Data Analysis for Machine Learning (Module 4)](https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/4)

---

#### 1) Sampling, estimates, and uncertainty
- Populations vs. samples; sampling distributions and the Law of Large Numbers.
- Point estimates (mean, proportion) and interval estimates (confidence intervals).
- Central Limit Theorem (CLT): sample means approximate normality for large n.

Example figure/code (CLT simulation):
```python
import numpy as np, matplotlib.pyplot as plt, seaborn as sns
np.random.seed(0)
pop = np.random.exponential(scale=1.0, size=100000)
means = [np.mean(np.random.choice(pop, size=50, replace=False)) for _ in range(5000)]
fig, axes = plt.subplots(1,2, figsize=(12,4))
sns.histplot(pop, kde=True, ax=axes[0], color="#4C78A8"); axes[0].set_title("Population (Exponential)")
sns.histplot(means, kde=True, ax=axes[1], color="#54A24B"); axes[1].set_title("Sampling distribution of mean (n=50)")
plt.tight_layout(); plt.show()
```

---

#### 2) Confidence intervals (CI)
- A 95% CI for the mean under normality/known variance: \( \bar{x} \pm z_{0.975} \cdot \sigma/\sqrt{n} \).
- With unknown variance, use t-distribution: \( \bar{x} \pm t_{0.975,\,df} \cdot s/\sqrt{n} \).
- Interpretation: if we repeated sampling many times, ~95% of such CIs would contain the true mean.

Example figure/code (CI for mean):
```python
import numpy as np, matplotlib.pyplot as plt
from scipy import stats
np.random.seed(1)
x = np.random.normal(loc=10, scale=2, size=80)
mean, se = np.mean(x), np.std(x, ddof=1)/np.sqrt(len(x))
ci = stats.t.interval(0.95, df=len(x)-1, loc=mean, scale=se)
print("Mean:", mean, "95% CI:", ci)
plt.errorbar([0], [mean], yerr=[[mean-ci[0]], [ci[1]-mean]], fmt='o')
plt.xlim(-1,1); plt.title("95% CI for the mean"); plt.show()
```

---

#### 3) Hypothesis testing: concepts
- Null (H0) vs. Alternative (H1); test statistic, p-value, significance level (alpha).
- Type I error (false positive) and Type II error (false negative); test power.
- One-tailed vs two-tailed; assumptions matter (normality, independence, equal variance).

Example figure/code (p-value idea via simulation):
```python
import numpy as np
np.random.seed(2)
mu0 = 0
x = np.random.normal(mu0, 1, 50)
obs_t = (np.mean(x) - mu0) / (np.std(x, ddof=1)/np.sqrt(len(x)))
print("Observed t-statistic:", round(obs_t, 3))
# Under H0, t follows t-dist with df=49; small |t| => large p-value
```

---

#### 4) t-tests and nonparametric alternatives
- One-sample t-test (compare mean to constant), independent two-sample t-test, paired t-test.
- If normality/equal variance fail: use nonparametric tests (Mann–Whitney U, Wilcoxon signed-rank).

Example figure/code:
```python
import numpy as np, seaborn as sns, matplotlib.pyplot as plt
from scipy import stats
np.random.seed(3)
a = np.random.normal(0.0, 1.0, 100)
b = np.random.normal(0.4, 1.0, 100)
print("Two-sample t-test:", stats.ttest_ind(a, b, equal_var=False))
fig, ax = plt.subplots(figsize=(6,4))
sns.kdeplot(a, fill=True, alpha=0.4, label='A')
sns.kdeplot(b, fill=True, alpha=0.4, label='B')
ax.set_title("Group distributions"); ax.legend(); plt.show()
```

---

#### 5) Proportion tests and chi-square tests
- One-proportion z-test (compare observed proportion to hypothesized p0).
- Two-proportion z-test (compare proportions across groups).
- Chi-square test of independence for contingency tables (categorical association).

Example figure/code (chi-square):
```python
import numpy as np, pandas as pd
from scipy import stats
obs = np.array([[30, 20, 10], [25, 22, 13]])  # 2x3 contingency
echi2 = stats.chi2_contingency(obs)
print("Chi-square test:", echi2)
print("p-value:", echi2.pvalue)
print("Expected counts:\n", echi2.expected_freq)
```

---

#### 6) ANOVA and effect size
- One-way ANOVA compares means across 3+ groups; H0: all means equal.
- If significant, use post-hoc tests (e.g., Tukey HSD) to find differing pairs.
- Report effect sizes (e.g., eta-squared, Cohen’s d for pairwise) alongside p-values.

Example figure/code (one-way ANOVA):
```python
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from scipy import stats
np.random.seed(4)
df = pd.DataFrame({
    "group": np.repeat(["A","B","C"], 60),
    "y": np.r_[np.random.normal(0.0, 1.0, 60),
               np.random.normal(0.5, 1.0, 60),
               np.random.normal(1.0, 1.0, 60)]
})
print("ANOVA:", stats.f_oneway(df.query('group=="A"')['y'],
                              df.query('group=="B"')['y'],
                              df.query('group=="C"')['y']))
sns.boxplot(data=df, x="group", y="y", palette="Set2"); plt.title("Group means comparison"); plt.show()
```

---

#### 7) Assumption checks and robust options
- Check normality (Q-Q plots, Shapiro–Wilk), equal variances (Levene’s/Bartlett’s), independence (design).
- Robust alternatives: Welch’s t-test, rank-based tests, bootstrap CIs, permutation tests.

Example figure/code (normal Q-Q):
```python
import numpy as np, scipy.stats as stats, matplotlib.pyplot as plt
np.random.seed(5)
x = np.random.normal(0,1,200)
fig = plt.figure(figsize=(4,4))
stats.probplot(x, dist="norm", plot=plt)
plt.title("Normal Q-Q plot"); plt.show()
```

---

#### 8) Multiple testing and reproducibility
- Multiple comparisons inflate Type I error; control FWER (Bonferroni) or FDR (Benjamini–Hochberg).
- Pre-register analysis plans; record seeds, environment, and code for reproducibility.

Example figure/code (p-value adjustment demo):
```python
import numpy as np
from statsmodels.stats.multitest import multipletests
np.random.seed(6)
pvals = np.random.rand(20) * 0.1  # pretend 20 tests
rej, p_adj, *_ = multipletests(pvals, alpha=0.05, method='fdr_bh')
print("Original p-values:\n", pvals)
print("FDR-adjusted p-values:\n", p_adj)
print("Rejected (FDR 5%):\n", rej)
```

---

#### 9) Practical notes for EDA/ML workflow
- Prefer estimation and effect sizes over dichotomous significance decisions.
- Use visualization to interpret differences practically, not just statistically.
- Integrate tests into cross-validation where appropriate (avoid leakage from test set).

Example figure/code (effect size illustration):
```python
import numpy as np, seaborn as sns, matplotlib.pyplot as plt
np.random.seed(7)
a = np.random.normal(0, 1, 300)
b = np.random.normal(0.5, 1, 300)
fig, ax = plt.subplots(figsize=(6,4))
sns.kdeplot(a, fill=True, alpha=0.4, label='A')
sns.kdeplot(b, fill=True, alpha=0.4, label='B')
ax.set_title("Practical difference visualization"); ax.legend(); plt.show()
```

---

#### 10) Citation
- Coursera: IBM Exploratory Data Analysis for Machine Learning – Module 4. Link: `https://www.coursera.org/learn/ibm-exploratory-data-analysis-for-machine-learning/home/module/4`
