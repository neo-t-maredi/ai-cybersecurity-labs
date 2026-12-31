import pytest

import train_baseline as baseline


def test_test_only_word_has_no_feature():
    tfidf, nb, lr = baseline.train_models(["hello friend", "win prize"], ["ham", "spam"])
    assert tfidf.transform(["unseen"]).nnz == 0
    assert nb.n_features_in_ == lr.n_features_in_ == len(tfidf.vocabulary_) == 4


def test_spam_is_positive_and_misses_are_distinct_from_false_alarms(capsys):
    actual = ["ham", "ham", "spam", "spam", "spam"]
    predicted = ["ham", "spam", "spam", "ham", "ham"]
    baseline.report("model", actual, predicted)
    output = " ".join(capsys.readouterr().out.split())
    assert "Spam missed: 2" in output
    assert "Ham wrongly flagged: 1" in output
    assert "Spam precision 50.0% | Recall 33.3% | F1 0.400" in output


def test_no_spam_predictions(capsys):
    baseline.report("model", ["ham", "spam"], ["ham", "ham"])
    assert "Spam precision 0.0% | Recall 0.0% | F1 0.000" in capsys.readouterr().out


def test_disagreements_are_counted_in_both_directions():
    groups = baseline.error_groups(
        ["spam", "spam", "spam", "spam", "ham", "ham"],
        ["ham", "ham", "spam", "ham", "ham", "ham"],
        ["ham", "ham", "ham", "spam", "spam", "ham"],
    )
    assert groups == {
        ("spam", "ham", "ham"): [0, 1],
        ("spam", "spam", "ham"): [2],
        ("spam", "ham", "spam"): [3],
        ("ham", "ham", "spam"): [4],
    }


def test_conflicting_labels_stop_training(tmp_path, monkeypatch, capsys):
    data = tmp_path / "messages"
    data.write_bytes(b"spam\tsame\nham\tsame\n")
    monkeypatch.setattr(baseline, "DATASET_PATH", data)
    with pytest.raises(SystemExit):
        baseline.main([])
    assert "conflicting labels" in capsys.readouterr().err


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    data = tmp_path / "messages"
    rows = [f"ham\tmeet for dinner {i}\nspam\twin prize now {i}\n" for i in range(20)]
    data.write_text("".join(rows), encoding="utf-8")
    monkeypatch.setattr(baseline, "DATASET_PATH", data)


def test_private_message_does_not_change_metrics_or_echo_text(dataset, tmp_path, capsys):
    baseline.main([])
    original = capsys.readouterr().out
    message = tmp_path / "sample.txt"
    message.write_text("win prize now privateword", encoding="utf-8")
    baseline.main(["--message-file", str(message)])
    output = capsys.readouterr().out
    assert output.startswith(original)
    assert "privateword" not in output
    assert "Naive Bayes: spam" in output
    assert "Logistic Regression: spam" in output


def test_unknown_vocabulary_does_not_default_to_ham(dataset, tmp_path, capsys):
    message = tmp_path / "sample.txt"
    message.write_text("unseenword", encoding="utf-8")
    with pytest.raises(SystemExit):
        baseline.main(["--message-file", str(message)])
    assert "No words from the training vocabulary" in capsys.readouterr().err
