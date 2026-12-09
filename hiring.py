import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.postprocessing import EqOddsPostprocessing

# ---------- 0. CHANGE THESE TO MATCH YOUR CSV ----------
CSV_PATH = "hiring.csv"
TARGET = "income"       # column to predict
FAVORABLE = ">50K"      # favorable outcome (treated as "hired")
PROTECTED = "sex"       # sensitive column
PRIVILEGED = "Male"     # advantaged group
# fnlwgt = survey weight, education = duplicate of education.num,
# relationship = contains Husband/Wife, which leaks sex (a proxy)
DROP_COLUMNS = ["fnlwgt", "education", "relationship"]

# ---------- 1. LOAD AND CLEAN ----------
df = pd.read_csv(CSV_PATH).drop(columns=DROP_COLUMNS)
df = df.replace("?", np.nan).dropna()      # this dataset marks missing values with "?"
y = (df[TARGET].astype(str).str.strip() == FAVORABLE).astype(int)
a = (df[PROTECTED].astype(str).str.strip() == PRIVILEGED).astype(int)
assert y.nunique() == 2, "Check TARGET / FAVORABLE"
assert a.nunique() == 2, "Check PROTECTED / PRIVILEGED"

X = pd.get_dummies(df.drop(columns=[TARGET, PROTECTED]), drop_first=True, dtype=float)
X[PROTECTED] = a
print("Selection rate in data (1 = privileged):")
print(y.groupby(a).mean())

# ---------- 2. SPLIT 60/20/20 AND SCALE ----------
strata = a.astype(str) + y.astype(str)
train, rest = train_test_split(X.index, test_size=0.4, random_state=42, stratify=strata)
val, test = train_test_split(rest, test_size=0.5, random_state=42, stratify=strata[rest])

scaler = StandardScaler().fit(X.loc[train])
def scale(idx):
    return pd.DataFrame(scaler.transform(X.loc[idx]), columns=X.columns, index=idx)
X_train, X_val, X_test = scale(train), scale(val), scale(test)

# ---------- 3. AIF360 HELPERS ----------
priv = [{PROTECTED: 1}]
unpriv = [{PROTECTED: 0}]

def to_aif(idx, labels):
    data = pd.DataFrame({PROTECTED: a.loc[idx].values, TARGET: labels})
    return BinaryLabelDataset(df=data, label_names=[TARGET],
                              protected_attribute_names=[PROTECTED],
                              favorable_label=1, unfavorable_label=0)

true_test = to_aif(test, y.loc[test].values)

def audit(pred):
    m = ClassificationMetric(true_test, to_aif(test, pred),
                             unprivileged_groups=unpriv, privileged_groups=priv)
    return {
        "Accuracy": accuracy_score(y.loc[test], pred),
        "Demographic parity diff": m.statistical_parity_difference(),
        "Disparate impact": m.disparate_impact(),
        "TPR diff": m.true_positive_rate_difference(),
        "FPR diff": m.false_positive_rate_difference(),
        "Equalized odds gap": max(abs(m.true_positive_rate_difference()),
                                  abs(m.false_positive_rate_difference())),
    }

results = {}

# ---------- 4. BASELINE MODEL ----------
base = LogisticRegression(max_iter=1000).fit(X_train, y.loc[train])
base_test = base.predict(X_test)
results["Baseline"] = audit(base_test)

# ---------- 5. REWEIGHING (before training) ----------
rw = Reweighing(unprivileged_groups=unpriv, privileged_groups=priv)
weights = rw.fit_transform(to_aif(train, y.loc[train].values)).instance_weights
fair = LogisticRegression(max_iter=1000).fit(X_train, y.loc[train], sample_weight=weights)
results["Reweighing"] = audit(fair.predict(X_test))

# ---------- 6. POST-PROCESSING (after prediction) ----------
post = EqOddsPostprocessing(unprivileged_groups=unpriv, privileged_groups=priv, seed=42)
post.fit(to_aif(val, y.loc[val].values), to_aif(val, base.predict(X_val)))
post_test = post.predict(to_aif(test, base_test)).labels.ravel()
results["Post-processing"] = audit(post_test)

# ---------- 7. COMPARE ----------
table = pd.DataFrame(results).T.round(3)
print("\n", table.to_string())
table.to_csv("fairness_results.csv")
table[["Demographic parity diff", "Equalized odds gap"]].abs().plot.bar(rot=0)
plt.title("Bias before and after (lower is better)")
plt.tight_layout()
plt.savefig("fairness_comparison.png")
plt.close()

# ---------- 8. SHAP: EXPLAIN DECISIONS ----------
explainer = shap.LinearExplainer(fair, X_train)
sv = explainer(X_test)

shap.plots.beeswarm(sv, show=False)       # overall picture
plt.savefig("shap_summary.png", bbox_inches="tight")
plt.close()

preds = fair.predict(X_test)
for decision, name in [(1, "selected"), (0, "rejected")]:
    found = (preds == decision).nonzero()[0]
    if len(found):
        shap.plots.waterfall(sv[found[0]], show=False)   # one person
        plt.savefig(f"shap_{name}.png", bbox_inches="tight")
        plt.close()

print("\nDone. Check the CSV and PNG files in this folder.")
