"""The Gemini tool-calling loop, with the HTTP layer mocked (no key / network needed)."""
from drone_agent.agent import SecurityAgent
from drone_agent.analyst import Analyst, TOOLS
from drone_agent.simulator import build_demo_day


def test_tool_loop_executes_calls_and_returns_answer(monkeypatch):
    an = Analyst(SecurityAgent().run(*build_demo_day().run()))
    sent = []
    replies = iter([
        {"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "object_events", "args": {"object": "truck"}}}]}}]},
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "The blue Ford F150 (V-003) entered 3 times."}]}}]},
    ])

    def fake_post(body):
        sent.append(body)
        return next(replies)

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(an.llm, "_post", fake_post)
    res = an.answer("show all truck events")
    assert "F150" in res["answer"]
    assert res["trace"][0]["tool"] == "object_events" and "blue Ford F150" in res["trace"][0]["result_preview"]
    # second request must carry the model's functionCall turn and our functionResponse
    second = sent[1]["contents"]
    assert "functionCall" in second[-2]["parts"][0]
    assert second[-1]["parts"][0]["functionResponse"]["name"] == "object_events"
    assert {t["name"] for t in TOOLS} >= {"search_frames", "list_alerts", "entity_history"}


def test_no_key_falls_back_to_router(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    an = Analyst(SecurityAgent().run(*build_demo_day().run()))
    assert an.answer("What objects were in the video?")["mode"] == "offline router"
