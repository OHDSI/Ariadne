from ariadne.vector_search.hecate_concept_searcher import (
    HecateConceptSearcher,
    _HECATE_SEARCH_STANDARD_URL,
    _HECATE_SEARCH_URL,
)
from ariadne.utils.settings import ConceptFilterSettings, HecateSearchSettings


def test_non_standard_uses_search_endpoint():
    searcher = HecateConceptSearcher(
        settings=HecateSearchSettings(filter=ConceptFilterSettings(standard_concept=["None"]))
    )

    assert searcher.default_url == _HECATE_SEARCH_URL
    assert searcher.default_params.get("standard_concept") == "None"


def test_standard_override_uses_search_standard_endpoint():
    searcher = HecateConceptSearcher(
        settings=HecateSearchSettings(filter=ConceptFilterSettings(standard_concept=["S"]))
    )

    assert searcher.default_url == _HECATE_SEARCH_STANDARD_URL
    assert "standard_concept" not in searcher.default_params


def test_exclude_vocabularies_are_joined_for_hecate_query_params():
    searcher = HecateConceptSearcher(
        settings=HecateSearchSettings(
            filter=ConceptFilterSettings(
                standard_concept=["S"],
                exclude_vocabulary_ids=["ICD10", "Read"],
            )
        )
    )

    assert searcher.default_params.get("exclude_vocabulary_id") == "ICD10,Read"


def test_mixed_standard_values_use_search_endpoint_and_separate_requests():
    searcher = HecateConceptSearcher(
        settings=HecateSearchSettings(
            filter=ConceptFilterSettings(standard_concept=["S", "None"])
        )
    )

    assert searcher.default_url == _HECATE_SEARCH_URL
    assert "standard_concept" not in searcher.default_params
    assert searcher._standard_concept_values == ["S", "None"]

def test_multiple_standard_values_are_queried_separately_and_merged(monkeypatch):
    responses = {
        "S": [{"score": 1.0, "concepts": [{"concept_id": 1, "concept_name": "A"}]},
              {"score": 0.5, "concepts": [{"concept_id": 2, "concept_name": "B"}]}],
        "C": [{"score": 0.9, "concepts": [{"concept_id": 3, "concept_name": "C"}]},
              {"score": 0.5, "concepts": [{"concept_id": 2, "concept_name": "B"}]}],
    }
    sent = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def fake_get(url, params, timeout):
        sent.append(params["standard_concept"])
        return Response(responses[params["standard_concept"]])

    monkeypatch.setattr("ariadne.vector_search.hecate_concept_searcher.requests.get", fake_get)
    searcher = HecateConceptSearcher(
        settings=HecateSearchSettings(max_candidates=3, filter=ConceptFilterSettings(standard_concept=["S", "C"]))
    )
    result = searcher.search_term("term")
    assert sent == ["S", "C"]
    assert result["concept_id"].tolist() == [1, 3, 2]