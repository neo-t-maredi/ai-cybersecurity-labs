"""Compare two spam classifiers on one held-out set of SMS messages."""

import argparse
from collections import defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB

from audit_dataset import DATASET_PATH, audit, load_records
from prepare_data import deduplicate_records, split_records


def train_models(texts, labels):
    """Fit one vocabulary and two classifiers on training messages only."""
    tfidf = TfidfVectorizer()
    train = tfidf.fit_transform(texts)
    nb = MultinomialNB().fit(train, labels)
    lr = LogisticRegression().fit(train, labels)
    return tfidf, nb, lr


def report(name, actual, predictions):
    tn, fp, fn, tp = confusion_matrix(
        actual, predictions, labels=["ham", "spam"]
    ).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predictions, average="binary", pos_label="spam", zero_division=0
    )
    print(f"\n{name}")
    print(f"Spam caught:          {tp}")
    print(f"Spam missed:          {fn}")
    print(f"Ham wrongly flagged:  {fp}")
    print(f"Ham correctly passed: {tn}")
    print(f"Spam precision {precision:.1%} | Recall {recall:.1%} | F1 {f1:.3f}")
    print(f"Accuracy {(tn + tp) / len(actual):.1%}")


def error_groups(actual, nb_predictions, lr_predictions):
    """Group test indices by the true label and both predictions."""
    groups = defaultdict(list)
    for i, (label, nb, lr) in enumerate(
        zip(actual, nb_predictions, lr_predictions, strict=True)
    ):
        if not (label == nb == lr):
            groups[label, nb, lr].append(i)
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true", help="Show one raw SMS per error group")
    parser.add_argument("--message-file", type=Path, help="Classify one local UTF-8 text file")
    args = parser.parse_args(argv)

    records = deduplicate_records(load_records(DATASET_PATH))
    if audit(records)["conflicting_texts"]:
        parser.error("Resolve conflicting labels before splitting the dataset.")

    train_texts, test_texts, y_train, y_test = split_records(records)
    tfidf, nb, lr = train_models(train_texts, y_train)
    test = tfidf.transform(test_texts)
    nb_pred = nb.predict(test)
    lr_pred = lr.predict(test)

    print(f"Training: {len(y_train)} | Test: {len(y_test)} | Test spam: {y_test.count('spam')}")
    report("Multinomial Naive Bayes", y_test, nb_pred)
    report("Logistic Regression", y_test, lr_pred)

    print("\nErrors by group")
    for (label, n, l), indices in error_groups(y_test, nb_pred, lr_pred).items():
        print(f"{len(indices)} | actual={label} | Naive Bayes={n} | Logistic Regression={l}")
        if args.examples:
            print(f"  {test_texts[indices[0]]}")

    if args.message_file:
        try:
            message = args.message_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            parser.error(str(error))
        sample = tfidf.transform([message])
        if sample.nnz == 0:
            parser.error("No words from the training vocabulary in this message.")
        print("\nLocal message (excluded from metrics)")
        print(f"Naive Bayes: {nb.predict(sample)[0]}")
        print(f"Logistic Regression: {lr.predict(sample)[0]}")


if __name__ == "__main__":
    main()
