from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from audit_dataset import DATASET_PATH, load_records
from prepare_data import deduplicate_records, split_records

from itertools import zip_longest
from textwrap import wrap


def main():
    records = deduplicate_records(load_records(DATASET_PATH))
    X_train, X_test, y_train, y_test = split_records(records)

    model = make_pipeline(TfidfVectorizer(), MultinomialNB())
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=["ham", "spam"]
    ).ravel()

    print(f"Spam caught:          {tp}")
    print(f"Spam missed:          {fn}")
    print(f"Ham wrongly flagged:  {fp}")
    print(f"Ham correctly passed: {tn}")

    examples = {}
    for text, actual, predicted in zip(X_test, y_test, predictions):
        if actual == "spam" and predicted not in examples:
            examples[predicted] = text

    missed = wrap(examples.get("ham", "(none missed)"), width=36)
    caught = wrap(examples.get("spam", "(none caught)"), width=36)

    print(f"\n{'MISSED SPAM':<36} | CAUGHT SPAM")
    for left, right in zip_longest(missed, caught, fillvalue=""):
        print(f"{left:<36} | {right}")

if __name__ == "__main__":
    main()