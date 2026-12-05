import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib


df = pd.read_parquet("../raid_train_15000.parquet")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df, groups=df["qid"]))

train_df = df.iloc[train_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

text_clf = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_df=0.5,
        min_df=5,
        ngram_range=(1, 2),
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

X_train = train_df["text"].to_numpy(dtype=object)
y_train = train_df["label"].to_numpy()

X_test = test_df["text"].to_numpy(dtype=object)
y_test = test_df["label"].to_numpy()

text_clf.fit(X_train, y_train)

y_pred = text_clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.2%}")

joblib.dump(text_clf, "model.joblib")