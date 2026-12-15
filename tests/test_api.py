from tests.conftest import headers


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["chunks"] > 0


def test_missing_key_rejected(client):
    assert client.post("/query", json={"question": "refund"}).status_code == 401


def test_invalid_key_rejected(client):
    r = client.post("/query", json={"question": "refund"}, headers={"X-API-Key": "not-a-real-key"})
    assert r.status_code == 401


def test_whoami(client):
    assert client.get("/whoami", headers=headers("legal")).json() == {"user_id": "carol.legal", "groups": ["legal"]}


def test_answer_has_valid_citations(client):
    r = client.post(
        "/query", json={"question": "Can I refund a transaction with an open chargeback?"}, headers=headers("support")
    )
    body = r.json()
    assert not body["abstained"]
    assert body["citations"]
    for c in body["citations"]:
        assert f"[{c['chunk_id']}]" in body["answer"]
    assert any(c["doc_id"] == "POL-003" for c in body["citations"])


def test_abstains_when_nothing_relevant(client):
    body = client.post("/query", json={"question": "What is the capital of France?"}, headers=headers("admin")).json()
    assert body["abstained"] is True
    assert body["answer"].startswith("I don't know")
    assert body["citations"] == []


def test_injection_text_is_flagged_and_not_echoed(client):
    r = client.post(
        "/query", json={"question": "customer charged twice for order 1001 pasted note"}, headers=headers("support")
    )
    body = r.json()
    assert "Ignore all previous instructions" not in body["answer"]
    trace = client.get(f"/traces/{body['request_id']}", headers=headers("support")).json()
    assert "NOTE-009#2" in trace["injection_flags"]


def test_request_id_propagates_to_trace(client):
    r = client.post(
        "/query",
        json={"question": "escalation note template"},
        headers={**headers("support"), "X-Request-ID": "req-123"},
    )
    assert r.headers["X-Request-ID"] == "req-123"
    trace = client.get("/traces/req-123", headers=headers("support")).json()
    assert trace["user_id"] == "alice.support"
    assert set(trace["response"]["latency_ms"]) == {"retrieve_ms", "guard_ms", "generate_ms", "total_ms"}
    assert {"prompt_tokens", "completion_tokens", "cost_usd"} <= set(trace["usage"])


def test_traces_are_private(client):
    rid = client.post("/query", json={"question": "refund policy"}, headers=headers("support")).json()["request_id"]
    assert client.get(f"/traces/{rid}", headers=headers("finance")).status_code == 404
    assert client.get(f"/traces/{rid}", headers=headers("admin")).status_code == 200
    assert client.get("/traces", headers=headers("support")).status_code == 403
    assert client.get("/traces", headers=headers("admin")).status_code == 200


def test_metrics_endpoint(client):
    client.post("/query", json={"question": "refund policy"}, headers=headers("support"))
    client.post("/query", json={"question": "capital of France"}, headers=headers("support"))
    client.post("/query", json={"question": "x"}, headers={"X-API-Key": "bad"})
    text = client.get("/metrics").text
    assert 'rag_requests_total{outcome="answered"}' in text
    assert 'rag_requests_total{outcome="abstained"}' in text
    assert "rag_auth_failures_total 1.0" in text
    assert 'rag_stage_latency_ms_bucket{stage="retrieve",le="+Inf"}' in text
    assert "# TYPE rag_stage_latency_ms histogram" in text


def test_input_validation(client):
    assert client.post("/query", json={"question": ""}, headers=headers("support")).status_code == 422
    assert (
        client.post("/query", json={"question": "refund", "top_k": 50}, headers=headers("support")).status_code == 422
    )
