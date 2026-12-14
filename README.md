---
title: Drone Security Analyst
emoji: 🛰️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Drone Security Analyst Agent (prototype)

A docked drone patrols a property; this agent ingests simulated telemetry + text-described video frames,
detects objects/events, keeps memory across the whole day, raises rule-based alerts, indexes every frame
(SQLite + FTS5), and answers follow-up questions with a Gemini tool-calling agent.

Pipeline: `ALIGN → PERCEIVE → REMEMBER → JUDGE → INDEX → ASK` (see the "How it works" tab).

## Run locally
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt pytest
export GEMINI_API_KEY=...        # optional: free key from Google AI Studio; app works without it
.venv/bin/streamlit run app.py
.venv/bin/python -m pytest -q    # 52 behavioural tests
```

## Layout
| file | role |
|---|---|
| `drone_agent/simulator.py` | scripted day + random scenarios → `telemetry.jsonl`, `frames.jsonl` |
| `drone_agent/perception.py` | frame text → structured detections |
| `drone_agent/memory.py` | entity re-identification, visits, dwell |
| `drone_agent/rules.py` | deterministic alert rules |
| `drone_agent/index.py` | SQLite frame index + queries |
| `drone_agent/agent.py` | streaming orchestrator |
| `drone_agent/analyst.py`, `llm.py` | Gemini summary, alert assessment, tool-calling Q&A |
| `app.py` | Streamlit dashboard |

---
title: Drone Security Analyst
emoji: 😻
colorFrom: blue
colorTo: pink
sdk: static
pinned: false
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
