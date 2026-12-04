"""API contract: response shape, abstention, validation, metrics, rate limiting."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from certis.api.main import create_app
from certis.pipeline import Decision
from certis.risk_control import RiskController
from certis.types import Passage, Prediction, RetrievalHit


class StubIndex:
    def __init__(self) -> None:
        self._passages = {
            "p1": Passage(pid="p1", title="Einstein", text="Albert Einstein developed relativity."),
        }

    def passage(self, pid: str) -> Passage:
        return self._passages[pid]

    def __len__(self) -> int:
        return len(self._passages)


class StubPipeline:
    def __init__(
        self,
        *,
        committed: bool = True,
        confidence: float = 0.9,
        answer: str | None = "Albert Einstein",
    ) -> None:
        self.index = StubIndex()
        self.controllers = {
            0.05: RiskController(
                alpha=0.05,
                delta=0.1,
                threshold=0.4,
                n_calib=900,
                n_answered=200,
                calib_risk=0.02,
                upper_bound=0.04,
                calib_coverage=0.22,
            )
        }
        self._committed = committed
        self._confidence = confidence
        self._answer = answer
        self.calls = 0

    def answer(self, question: str, alpha: float | None = None) -> Decision:
        self.calls += 1
        prediction = Prediction(
            qid="",
            question=question,
            answer=self._answer,
            confidence=self._confidence,
            features={"span_prob": 0.8},
            evidence_pid="p1",
            evidence_text="Albert Einstein developed relativity.",
            evidence_title="Einstein",
            retrieved=(RetrievalHit(pid="p1", score=0.03, rank=0),),
            latency_ms=12.5,
        )
        return Decision(
            prediction,
            self._committed,
            0.4,
            alpha or 0.05,
            "committed" if self._committed else "below_threshold",
        )


@pytest.fixture
def client() -> TestClient:
    app = create_app(pipeline=StubPipeline())
    with TestClient(app) as test_client:
        yield test_client


class TestHealth:
    def test_healthz(self, client: TestClient) -> None:
        body = client.get("/healthz").json()
        assert body["status"] == "ok"
        assert body["index_size"] == 1
        assert body["version"]

    def test_readyz(self, client: TestClient) -> None:
        assert client.get("/readyz").status_code == 200


class TestAnswer:
    def test_committed_response_shape(self, client: TestClient) -> None:
        response = client.post("/v1/answer", json={"question": "Who developed relativity?"})
        assert response.status_code == 200
        body = response.json()
        assert body["committed"] is True
        assert body["answer"] == "Albert Einstein"
        assert body["confidence"] == pytest.approx(0.9)
        assert body["threshold"] == pytest.approx(0.4)
        assert body["evidence"]["pid"] == "p1"
        assert body["request_id"] == response.headers["x-request-id"]
        assert "server-timing" in response.headers

    def test_abstention(self) -> None:
        app = create_app(pipeline=StubPipeline(committed=False, confidence=0.1))
        with TestClient(app) as client:
            body = client.post("/v1/answer", json={"question": "Who developed relativity?"}).json()
        assert body["committed"] is False
        assert body["reason"] == "below_threshold"
        assert body["answer"] == "Albert Einstein"  # the span exists, it is just not committed

    def test_no_span_abstention(self) -> None:
        app = create_app(pipeline=StubPipeline(committed=False, answer=None, confidence=0.0))
        with TestClient(app) as client:
            body = client.post("/v1/answer", json={"question": "Who developed relativity?"}).json()
        assert body["committed"] is False

    def test_rejects_short_question(self, client: TestClient) -> None:
        assert client.post("/v1/answer", json={"question": " "}).status_code == 422

    def test_rejects_long_question(self, client: TestClient) -> None:
        assert client.post("/v1/answer", json={"question": "x" * 900}).status_code == 422

    def test_rejects_bad_alpha(self, client: TestClient) -> None:
        assert client.post("/v1/answer", json={"question": "Who?", "alpha": 0.9}).status_code == 422

    def test_alpha_is_honoured(self, client: TestClient) -> None:
        body = client.post(
            "/v1/answer", json={"question": "Who developed relativity?", "alpha": 0.2}
        ).json()
        assert body["alpha"] == pytest.approx(0.2)

    def test_request_id_is_echoed(self, client: TestClient) -> None:
        response = client.post(
            "/v1/answer", json={"question": "Who?"}, headers={"x-request-id": "abc123"}
        )
        assert response.headers["x-request-id"] == "abc123"
        assert response.json()["request_id"] == "abc123"


class TestBudgetsAndCurve:
    def test_budgets(self, client: TestClient) -> None:
        body = client.get("/v1/risk-budgets").json()
        assert len(body) == 1
        assert body[0]["alpha"] == pytest.approx(0.05)
        assert math.isfinite(body[0]["threshold"])

    def test_curve_without_results_file(self, tmp_path, monkeypatch) -> None:
        from certis.config import settings

        monkeypatch.setattr(settings, "results_dir", tmp_path)
        app = create_app(pipeline=StubPipeline())
        with TestClient(app) as client:
            body = client.get("/v1/curve").json()
        assert body["alpha_grid"][0]["alpha"] == pytest.approx(0.05)
        assert body["risk_curve"] == {}

    def test_stats_without_results_file(self, tmp_path, monkeypatch) -> None:
        from certis.config import settings

        monkeypatch.setattr(settings, "results_dir", tmp_path)
        app = create_app(pipeline=StubPipeline())
        with TestClient(app) as client:
            body = client.get("/v1/stats").json()
        assert body["available"] is False


class TestMetricsEndpoint:
    def test_prometheus_exposition(self, client: TestClient) -> None:
        client.post("/v1/answer", json={"question": "Who developed relativity?"})
        body = client.get("/metrics").text
        assert "certis_requests_total" in body
        assert "certis_answering_seconds" in body


class TestRateLimit:
    def test_returns_429_after_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from certis.config import settings

        monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
        app = create_app(pipeline=StubPipeline())
        with TestClient(app) as client:
            codes = [
                client.post(
                    "/v1/answer", json={"question": "Who developed relativity?"}
                ).status_code
                for _ in range(5)
            ]
        assert codes[0] == 200
        assert 429 in codes

    def test_health_is_not_rate_limited(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from certis.config import settings

        monkeypatch.setattr(settings, "rate_limit_per_minute", 1)
        app = create_app(pipeline=StubPipeline())
        with TestClient(app) as client:
            for _ in range(5):
                assert client.get("/healthz").status_code == 200


class TestCache:
    def test_repeat_question_hits_cache(self) -> None:
        pipeline = StubPipeline()
        app = create_app(pipeline=pipeline)
        with TestClient(app) as client:
            client.post("/v1/answer", json={"question": "Who developed relativity?"})
            calls_after_first = pipeline.calls
            client.post("/v1/answer", json={"question": "Who developed relativity?"})
        assert pipeline.calls == calls_after_first


class TestErrors:
    def test_unhandled_error_returns_json_envelope(self) -> None:
        class Exploding(StubPipeline):
            def answer(self, question: str, alpha: float | None = None) -> Decision:
                raise RuntimeError("boom")

        app = create_app(pipeline=Exploding())
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post("/v1/answer", json={"question": "Who developed relativity?"})
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "internal_error"
