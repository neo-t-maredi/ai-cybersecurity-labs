# AI Cybersecurity Labs

![Industrial steelwork and orange SMS icon on the cover of Neo Maredi's first lab](assets/ai-cybersecurity-labs.jpg)

## Lab 01 · SMS spam classification

How many legitimate messages would a filter flag to catch more spam?

On the same 1,035 test messages, Logistic Regression caught **16 more spam texts** than Multinomial Naive Bayes and flagged **4 more legitimate texts**. I would use Logistic Regression to queue messages for review. Automatically hiding them could cost someone an important call.

| Model | Spam caught | Spam missed | Ham flagged | Ham passed | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 82 | 49 | 0 | 904 | 100.0% | 62.6% | 0.770 |
| Logistic Regression | 98 | 33 | 4 | 900 | 96.1% | 74.8% | 0.841 |

Precision, recall and F1 treat spam as positive. Always predicting `ham` would score 87.3% accuracy on this split while missing all 131 spam messages.

### What the models missed

- **20 gains and 4 losses.** Logistic Regression caught 20 spam messages that Naive Bayes missed, including a request to call a number to collect a message. Naive Bayes alone caught four, including a paid quiz offering a DVD player.
- **29 shared misses.** Both passed a message asking for a reply of “WILD” despite a 150p charge. A price in a message does not guarantee detection.
- **4 false alarms.** In two of the legitimate texts that Logistic Regression flagged, “free” meant available to take a call. The word-level features record “free” and “call” without the phrase that connects them.

In a separate check, both models labelled a giveaway message asking the recipient to sign in to claim money as `ham`. The example stayed outside the UCI dataset and the reported metrics. A prediction of `ham` does not verify a sender or a link.

### Reproduce the comparison

Use Python 3.12 from the repository root. Download the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) and extract `SMSSpamCollection` to `labs/01-spam-classification/data/`. Git ignores that directory.

For a new environment, run `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python labs/01-spam-classification/src/audit_dataset.py
python labs/01-spam-classification/src/train_baseline.py
```

The tests use small fixtures and run without the UCI file. The audit and training commands need the dataset. Add `--examples` to the training command to print one raw test message per error group. Some contain explicit language.

To check a new message, save it as a UTF-8 text file inside the ignored data folder. This command prints the two labels without echoing the message or changing the benchmark.

```bash
python labs/01-spam-classification/src/train_baseline.py --message-file labs/01-spam-classification/data/sample.txt
```

### Method and limits

The [dataset audit](labs/01-spam-classification/DATASET_AUDIT.md) counted 5,574 records and 403 redundant rows. Removing exact duplicates left 5,171 distinct texts. A stratified 80/20 split with seed 42 put 4,136 messages in training and 1,035 in testing. Both classifiers used the same TF-IDF vocabulary and weights, learned from training texts only, with scikit-learn 1.9.1 defaults.

Similar campaign templates can still appear on both sides of the split. One random split of historical SMS data cannot establish performance on current phishing campaigns or email.

**Source** · Almeida, T. A., Gómez Hidalgo, J. M., and Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. ACM Symposium on Document Engineering.
