# ai-cybersecurity-labs
Reproducible experiments in AI-driven cybersecurity, threat detection, classification and model eval


# Lab 01: SMS Spam Classification

Baseline spam classification on the UCI SMS Spam Collection. The dataset audit is complete. The first TF-IDF and Multinomial Naive Bayes baseline is evaluated below.

## Status

- [x] Dataset audit
- [x] Resolve row-count discrepancy (see below)
- [x] TF-IDF and Multinomial Naive Bayes baseline
- [ ] Compare Logistic Regression on the same split
- [ ] Error analysis of false positives and false negatives

## Dataset

SMS Spam Collection, UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Each record is a label (`ham` or `spam`) and the message text, tab-separated. The raw file is not committed to this repository. Download it from UCI and place it at:

```
labs/01-spam-classification/data/SMSSpamCollection
```

Citation: Almeida, T. A., Gómez Hidalgo, J. M., and Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. Proceedings of the 2011 ACM Symposium on Document Engineering.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the audit

From the repository root:

```bash
python labs/01-spam-classification/src/audit_dataset.py
```

The script reads the raw file without modifying it and reports class counts, missing values, invalid labels, duplicates and conflicting labels.

## Audit summary

| Metric | Result |
|---|---:|
| Messages parsed | 5,574 |
| Ham | 4,827 (86.6%) |
| Spam | 747 |
| Unique messages | 5,171 |
| Redundant duplicate rows | 403 |
| Conflicting labels | 0 |

The line-based parser preserves literal quotation marks and recovers the two ham messages missing from the initial audit. [Full dataset audit](labs/01-spam-classification/DATASET_AUDIT.md)

## Planned method

1. Remove exact duplicate messages.
2. Split into training and test sets with stratification. The test set uses 20% of the records with random seed 42.
3. Fit TF-IDF on the training set only.
4. Train Multinomial Naïve Bayes and Logistic Regression on the same split.
5. Report precision, recall, F1 and confusion matrices. Accuracy is not the primary metric because predicting `ham` for every message scores about 86.6%.

## Limitations

The dataset is historical SMS traffic and does not represent current phishing campaigns or email. Removing exact duplicates does not catch near-duplicates or messages built from the same campaign template. A single train/test split gives a limited estimate of performance.

## Baseline result

From the repository root, run `python labs/01-spam-classification/src/train_baseline.py` to reproduce the result.

TF-IDF with Multinomial Naive Bayes caught 82 of 131 spam messages
(62.6% recall) and missed 49. It flagged none of the 904 legitimate
messages, giving 100% spam precision on this test split.

One missed message asked the recipient to reply “WILD” and listed a
150p charge. One correctly flagged message repeated “£350 award” twice.
