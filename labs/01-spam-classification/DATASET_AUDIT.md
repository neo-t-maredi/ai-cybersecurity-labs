# SMS Spam Collection audit

The [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) contains one labelled message per line. The audit checks the input before deduplication or model training.

## Why the first read lost two messages

The first pandas import returned 5,572 records from 5,574 physical lines. Two legitimate messages were missing from the count. The CSV reader treated quotation marks in the SMS text as field delimiters. Disabling that interpretation restored the expected totals.

The [current reader](src/audit_dataset.py) splits the file on line feeds and separates the label from the message at the first tab. It preserves quotes, subsequent tabs and literal strings such as `NA`. It rejects invalid UTF-8, blank records, missing separators, unexpected labels and empty messages.

## Findings

| Check | Result |
| --- | ---: |
| Physical lines and parsed records | 5,574 |
| Ham | 4,827 (86.6%) |
| Spam | 747 (13.4%) |
| Missing labels or text | 0 |
| Invalid labels | 0 |
| Distinct groups of repeated records | 281 |
| Records in those groups | 684 |
| Redundant duplicate rows | 403 |
| Identical texts with conflicting labels | 0 |
| Unique message texts | 5,171 |

Keeping the first record of each repeated group removes 684 − 281 = 403 rows. Doing this before splitting prevents an identical message from appearing in both sets. Training stops if a text carries conflicting labels. Near-duplicates, such as the same offer with a different phone number, can still cross the split.

## Reproduce

Follow the [setup instructions and results](../../README.md#reproduce-the-comparison) and run the audit from the repository root.

```bash
python labs/01-spam-classification/src/audit_dataset.py
```

The audit checks the parsed count against a separate physical line count, the published total and the class counts from the UCI archive. It also checks for conflicting labels. The raw file stays local and unchanged.
