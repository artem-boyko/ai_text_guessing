import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from lightgbm import LGBMClassifier
import joblib


df = pd.read_parquet("../raid_train_15000.parquet")

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(gss.split(df, groups=df["qid"]))

train_df = df.iloc[train_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

X_train = train_df["text"].to_numpy(dtype=object)
y_train = train_df["label"].to_numpy()

X_test = test_df["text"].to_numpy(dtype=object)
y_test = test_df["label"].to_numpy()

text_clf = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        max_df=0.5,
        min_df=5,
        ngram_range=(3, 5),
    )),
    ("clf", LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=-1,
        random_state=42,
        n_jobs=4,
        verbosity=-1
    ))
])

text_clf.fit(X_train, y_train)

y_pred = text_clf.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

joblib.dump(text_clf, "model.joblib")