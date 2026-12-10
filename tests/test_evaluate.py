from src.utils.evaluate import evaluate


class EchoModel:
    """Predicts the first token of the text as a person when prompted for persons."""

    def predict_entities(self, text, labels, threshold=0.5):
        if "person" not in labels:
            return []
        return [{"text": text.split()[0], "label": "person", "score": 0.9}]


DATASET = [
    {"text": "Ana Novak", "tokenized_text": ["Ana", "Novak"], "ner": [[0, 1, "person"]], "language": "en"},
    {"text": "Rain today", "tokenized_text": ["Rain", "today"], "ner": [], "language": "en"},
    {"text": "Ljubljana is", "tokenized_text": ["Ljubljana", "is"], "ner": [[0, 0, "location"]], "language": "sl"},
]


def test_evaluate_returns_each_sentence_gold_and_prediction_in_order():
    _, sentences = evaluate(EchoModel(), DATASET, selected_labels=["person"])

    assert [s["index"] for s in sentences] == [0, 1, 2]
    assert [s["language"] for s in sentences] == ["en", "en", "sl"]
    assert sentences[0]["gold"] == [{"text": "Ana Novak", "label": "person"}]
    assert sentences[0]["pred"] == [{"text": "Ana", "label": "person", "score": 0.9}]
    assert sentences[2]["gold"] == [] and sentences[2]["pred"] == []
