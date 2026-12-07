import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

df = pd.read_parquet("../hc3.parquet")

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    gss.split(df, groups=df["qid"])
)

train_df = df.iloc[train_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

X_train = train_df["text"].to_numpy(dtype=object)
y_train = train_df["label"].to_numpy()

X_test = test_df["text"].to_numpy(dtype=object)
y_test = test_df["label"].to_numpy()

group_counts = train_df.groupby(
    ["source", "label"]
)["label"].transform("size")

n_groups = train_df.groupby(
    ["source", "label"]
).ngroups

weights = len(train_df) / (n_groups * group_counts)

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))
print("Number of groups:", n_groups)

print("\nGroup weights:")
print(
    train_df.assign(weight=weights)
    .groupby(["source", "label"])
    .agg(
        samples=("label", "size"),
        mean_weight=("weight", "mean"),
        total_weight=("weight", "sum")
    )
    .round(4)
)

text_clf = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        max_df=0.5,
        min_df=5,
        ngram_range=(3, 5),
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

text_clf.fit(
    X_train,
    y_train,
    clf__sample_weight=weights.to_numpy()
)

y_pred = text_clf.predict(X_test)
y_proba = text_clf.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"\nAccuracy: {accuracy:.2%}")
print(f"ROC-AUC: {roc_auc:.4f}")

print("\nClassification report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Human", "AI"]
))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

joblib.dump(
    text_clf,
    "model_v4.joblib"
)
