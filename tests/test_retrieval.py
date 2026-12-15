import pytest

from tests.conftest import user

RELEVANCE = [
    ("How many days do we have to respond to a chargeback?", ("support",), "SOP-001"),
    ("What evidence should I collect for a fraud dispute?", ("support",), "GUIDE-002"),
    ("Can I refund a transaction that has an open chargeback?", ("support",), "POL-003"),
    ("A payment was applied to the wrong transaction because the customer has two accounts", ("support",), "RUN-004"),
    ("What is the chargeback reserve percentage?", ("finance",), "FIN-005"),
    ("What happens under a litigation hold?", ("legal",), "LEG-006"),
    ("When should I escalate a dispute ticket?", ("support",), "RUN-007"),
]


@pytest.mark.parametrize("query,groups,expected_doc", RELEVANCE)
def test_relevant_document_in_top_3(service, query, groups, expected_doc):
    result = service.retriever.search(query, frozenset(groups), top_k=3)
    assert result.hits, query
    assert expected_doc in [h.chunk.doc_id for h in result.hits]


@pytest.mark.parametrize("query", ["What is the capital of France?", "best pizza recipe", "!!!", "the and of"])
def test_off_topic_queries_retrieve_nothing(service, query):
    assert service.retriever.search(query, frozenset({"admin"})).hits == []


def test_results_are_deterministic(service):
    q = "duplicate processing two customer ids"
    a = [h.chunk.chunk_id for h in service.retriever.search(q, frozenset({"support"})).hits]
    b = [h.chunk.chunk_id for h in service.retriever.search(q, frozenset({"support"})).hits]
    assert a == b and a


def test_top_k_respected(service):
    assert len(service.retriever.search("dispute chargeback evidence", user("admin").groups, top_k=2).hits) <= 2
