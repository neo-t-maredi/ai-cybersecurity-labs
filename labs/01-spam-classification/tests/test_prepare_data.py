from prepare_data import deduplicate_records, split_records


def test_removes_duplicates_preserving_order():
    records = [ 
        ("ham", "Coffee at six?"),
        ("spam", "WIN £1000 NOW"),
        ("ham", "Coffee at six?"),
        ("ham", "See you tomorrow"),
    ]

    result = deduplicate_records(records)
    assert result == [
    ("ham", "Coffee at six?"),
    ("spam", "WIN £1000 NOW"),
    ("ham", "See you tomorrow"),
]

def test_empty_input_returns_empty_list():
    assert deduplicate_records([]) == []

def test_split_is_reproducible():
    records = [
        ("ham", f"Message {i}") for i in range(15)
    ] + [
        ("spam", f"Prize {i}") for i in range(5)
    ]

    first_split = split_records(records)
    second_split = split_records(records)

    assert first_split == second_split

def test_split_preserves_class_proportions():
    records = [
        ("ham", f"Message {i}") for i in range(15)
    ] + [
        ("spam", f"Prize {i}") for i in range(5)
    ]

    X_train, X_test, y_train, y_test = split_records(records)

    assert len(X_train) == 16
    assert len(X_test) == 4

    assert y_train.count("ham") == 12
    assert y_train.count("spam") == 4

    assert y_test.count("ham") == 3
    assert y_test.count("spam") == 1

def test_no_text_overlap_after_deduplication():
    records = [("ham", f"Message {i}") for i in range(5)]
    records += [("spam", f"Prize {i}") for i in range(5)]

    unique = deduplicate_records(records * 2)
    X_train, X_test, _, _ = split_records(unique)

    assert set(X_train).isdisjoint(X_test)
    assert len(X_train) + len(X_test) == 10