from sklearn.model_selection import train_test_split


def deduplicate_records(records):
    seen = set()
    unique_records = []

    for record in records:
        if record not in seen:
            seen.add(record)
            unique_records.append(record)

    return unique_records


def split_records(records):
    labels = [label for label, text in records]
    texts = [text for label, text in records]

    return train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
