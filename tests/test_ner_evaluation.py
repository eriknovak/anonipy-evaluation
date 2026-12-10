from src.utils.ner_evaluation import count_lost_entities, count_ner_matches, evaluate_ner_performance

PERSON = {"text": "Ana Novak", "label": "person"}
ORG = {"text": "Acme", "label": "organization"}


def test_fixed_scoring_counts_nothing_for_empty_examples():
    counts = count_ner_matches([[]], [[]], "exact", scoring="fixed-scoring")
    assert counts.tolist() == [[0, 0, 0]]


def test_paper_scoring_keeps_one_match_for_empty_examples():
    counts = count_ner_matches([[]], [[]], "exact", scoring="paper-scoring")
    assert counts.tolist() == [[1, 0, 0]]


def test_fixed_scoring_lowers_exact_f1_on_a_worked_example():
    # one hit, one miss, one empty sentence
    true_ents = [[PERSON], [ORG], []]
    pred_ents = [[PERSON], [], []]

    _, _, paper_f1 = evaluate_ner_performance(true_ents, pred_ents, "exact", scoring="paper-scoring")
    _, _, fixed_f1 = evaluate_ner_performance(true_ents, pred_ents, "exact", scoring="fixed-scoring")

    assert round(paper_f1, 4) == round(2 * 1.0 * (2 / 3) / (1.0 + 2 / 3), 4)
    assert round(fixed_f1, 4) == round(2 * 1.0 * 0.5 / 1.5, 4)


def test_lost_entities_counts_distinct_source_pairs_missing_from_substituted_gold():
    # two people given one shared substitute, and an organisation the search could not find
    source = [[PERSON, {"text": "Ivan Kos", "label": "person"}, ORG], [PERSON]]
    substituted = [[{"text": "Eva Horvat", "label": "person"}], [PERSON, ORG]]

    assert count_lost_entities(source, substituted).tolist() == [2, 0]
