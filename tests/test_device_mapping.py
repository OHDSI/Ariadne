import pandas as pd
from sqlalchemy import create_engine, text

from ariadne.evaluation.concept_selection_evaluator import evaluate
from ariadne.llm_mapping.llm_mapper import split_predicate
from ariadne.utils.config import Config
from ariadne.utils.settings import StandardConceptFilter, VerbatimMappingSettings
from ariadne.vector_search.parent_candidate_expander import merge_parent_candidates
from ariadne.verbatim_mapping.term_downloader import _create_query


def test_device_config_restricts_to_standard_device_concepts():
    config = Config("config_device_mapping.yaml")
    concept_filter = config.verbatim_mapping.standard_concept_filter

    assert concept_filter.domain_ids == ["Device"]
    assert concept_filter.standard_concept is True
    assert concept_filter.include_classification_concepts is False
    assert concept_filter.exclude_synonym_vocabularies == ["HCPCS", "NDC"]
    assert "NDC" not in concept_filter.vocabularies
    assert "Physical Object" in concept_filter.concept_class_ids
    assert config.verbatim_mapping.preferred_vocabulary_ids[0] == "SNOMED"
    assert config.verbatim_mapping.terms_folder.endswith("terms_device")
    assert config.term_cleaning.system_prompt
    assert len(config.llm_mapping.system_prompts) == 1
    assert "broadMatch: " in config.llm_mapping.system_prompts[0]


def test_download_query_skips_synonyms_of_excluded_vocabularies(monkeypatch):
    monkeypatch.setenv("VOCAB_SCHEMA", "main")
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE concept (concept_id INTEGER, concept_name TEXT, domain_id TEXT, vocabulary_id TEXT, "
            "concept_class_id TEXT, standard_concept TEXT)"
        ))
        connection.execute(text("CREATE TABLE concept_synonym (concept_id INTEGER, concept_synonym_name TEXT)"))
        connection.execute(text(
            "INSERT INTO concept VALUES "
            "(1, 'Blood glucose testing strips', 'Device', 'SNOMED', 'Physical Object', 'S'), "
            "(2, 'Blood glucose test strips, for dialysis, per 50', 'Device', 'HCPCS', 'HCPCS', 'S')"
        ))
        connection.execute(text(
            "INSERT INTO concept_synonym VALUES (1, 'Blood glucose test strip'), (2, 'Blood glucose test strips')"
        ))
    settings = VerbatimMappingSettings(
        standard_concept_filter=StandardConceptFilter(domain_ids=["Device"], exclude_synonym_vocabularies=["HCPCS"])
    )

    with engine.connect() as connection:
        rows = connection.execute(_create_query(engine=engine, settings=settings)).fetchall()

    assert sorted((row.concept_id, row.term) for row in rows) == [
        (1, "Blood glucose test strip"),
        (1, "Blood glucose testing strips"),
        (2, "Blood glucose test strips, for dialysis, per 50"),
    ]


def _candidates():
    return pd.DataFrame(
        {
            "source_code": ["A", "A", "B"],
            "source_term": ["Foley catheter female 18Ch", "Foley catheter female 18Ch", "Atrial lead"],
            "cleaned_term": ["Foley catheter female 18Ch", "Foley catheter female 18Ch", "Atrial lead"],
            "matched_concept_id": [11, 12, 21],
            "matched_concept_name": ["Foley catheter female 16Ch", "Foley catheter", "Atrial pacemaker lead"],
            "match_score": [0.9, 0.8, 0.95],
            "match_rank": [1, 2, 1],
        }
    )


def test_merge_parent_candidates_adds_missing_parents_with_source_columns():
    parents = pd.DataFrame(
        {
            "child_concept_id": [11, 21],
            "parent_concept_id": [12, 30],
            "parent_concept_name": ["Foley catheter", "Cardiac pacemaker lead"],
        }
    )

    result = merge_parent_candidates(_candidates(), parents)

    # Parent 12 is already a candidate for A, so only parent 30 is added for B
    assert len(result) == 4
    added = result.iloc[-1]
    assert added["source_code"] == "B"
    assert added["source_term"] == "Atrial lead"
    assert added["matched_concept_id"] == 30
    assert added["matched_concept_name"] == "Cardiac pacemaker lead"
    assert pd.isna(added["match_rank"])
    assert list(result.columns) == list(_candidates().columns)


def test_merge_parent_candidates_respects_max_rank_and_deduplicates():
    parents = pd.DataFrame(
        {
            "child_concept_id": [11, 12, 12],
            "parent_concept_id": [40, 40, 50],
            "parent_concept_name": ["Urinary catheter", "Urinary catheter", "Catheter"],
        }
    )

    result = merge_parent_candidates(_candidates(), parents, max_rank=1)

    # Only rank-1 candidate 11 is expanded, so parent 50 (of rank-2 candidate 12) is not added
    added = result.iloc[len(_candidates()):]
    assert added["matched_concept_id"].tolist() == [40]
    assert added["source_code"].tolist() == ["A"]


def test_merge_parent_candidates_without_parents_returns_input():
    parents = pd.DataFrame(columns=["child_concept_id", "parent_concept_id", "parent_concept_name"])

    result = merge_parent_candidates(_candidates(), parents)

    assert result.equals(_candidates())


def test_split_predicate():
    assert split_predicate("exactMatch: Same device.") == ("exactMatch", "Same device.")
    assert split_predicate("BroadMatch:Closest parent.") == ("broadMatch", "Closest parent.")
    assert split_predicate("noMatch: Not a device.") == ("noMatch", "Not a device.")
    assert split_predicate("No prefix here.") == (None, "No prefix here.")
    assert split_predicate(None) == (None, "")


def _write_gold_standard(tmp_path):
    gold_standard_file = tmp_path / "gs.csv"
    pd.DataFrame(
        {
            "source_code": ["A", "B", "C"],
            "source_term": ["a", "b", "c"],
            "target_concept_id": [1, 2, 3],
            "target_concept_name": ["one", "two", "three"],
            "predicate": ["exactMatch", "broadMatch", "broadMatch"],
            "target_concept_id_b": [None, None, None],
            "target_concept_name_b": [None, None, None],
            "predicate_b": [None, None, None],
        }
    ).to_csv(gold_standard_file, index=False)
    return gold_standard_file


def test_evaluate_accepts_broad_matches_when_enabled(tmp_path):
    gold_standard_file = _write_gold_standard(tmp_path)
    results = pd.DataFrame(
        {
            "source_code": ["A", "B", "C"],
            "cleaned_term": ["a", "b", "c"],
            "mapped_concept_id": [1, 2, 3],
            "mapped_concept_name": ["one", "two", "three"],
            "map_predicate": ["exactMatch", "broadMatch", "exactMatch"],
        }
    )

    evaluation = evaluate(
        results.copy(),
        gold_standard_file=gold_standard_file,
        mapped_predicate_column="map_predicate",
        accept_broad_matches=True,
    )

    # C maps to the right concept, but claims an exact match where the gold standard has a broad match
    assert evaluation["is_correct"].tolist() == [True, True, False]
    assert evaluation["map_predicate"].tolist() == ["exactMatch", "broadMatch", "exactMatch"]


def test_evaluate_default_still_expects_no_match_for_broad_matches(tmp_path):
    gold_standard_file = _write_gold_standard(tmp_path)
    results = pd.DataFrame(
        {
            "source_code": ["A", "B", "C"],
            "cleaned_term": ["a", "b", "c"],
            "mapped_concept_id": [1, 2, -1],
            "mapped_concept_name": ["one", "two", "no_match"],
        }
    )

    evaluation = evaluate(results, gold_standard_file=gold_standard_file)

    assert evaluation["is_correct"].tolist() == [True, False, True]
