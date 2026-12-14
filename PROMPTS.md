# Process log (for the report and the 20% "process" part of the video)

Record each meaningful prompt, what the AI produced, and what *you* decided or changed.

| # | My prompt (summary) | What the AI did | My decision / correction |
|---|---|---|---|
| 1 | "Go through this file, it's for an agentic AI project" (attached the FlytBase PDF) | Summarised deliverables, scoring weights, submission rules; proposed an architecture | — |
| 2 | "Rate your understanding of the requirements" | Self-rated 8.5/10; separated explicit vs inferred requirements; flagged that the video must be recorded via the portal | Kept note of the ambiguities (real video vs text) |
| 3 | "High-level plan, how it functions, what simulated telemetry looks like" | Scenario day, telemetry/frame JSON schemas, 6-stage pipeline, phased plan | — |
| 4 | Answered: real video yes, no API key, free hosting | Proposed hybrid local-VLM plan | — |
| 5 | "No real videos — the PDF suggests simulated text only, right?" | Agreed: the brief explicitly says simulate frames as text + telemetry | **Scoped down to text-only**; innovation moved to memory/context, scenario generator, telemetry fusion |
| 6 | "Go with a free Gemini key; finish the implementation and give me a preview" | Built simulator, perception, memory, rules, index, agent, Gemini layer, dashboard, 52 tests | _add: what you reviewed / changed_ |

## Things to mention in the report
- Rules decide, the LLM explains (alerts are reproducible & tested; Gemini adds assessment + Q&A via tools).
- Bugs found while iterating: "Transit over open ground" parsed as a Ford Transit; "loading bay" matched both
  PARKING and a "loading = working" action; a delivery driver triggered loitering → added purposeful-activity exclusion;
  paraphrase "blue Ford pickup truck" needed entity memory to resolve to the F150.
- Randomised scenario tests (25 seeds) check every injected incident is detected and registered vehicles never alert.

| 7 | "I don't see any movement in the map" (screenshot) + "drive through the preview with the Chrome extension" | Diagnosed merged Altair colour scales (objects inherited zone colours) and 5-min replay steps; rebuilt replay (10 s steps in flight), heading-rotated drone, live feed panel; drove the UI in Chrome | Browser run exposed a crash when the drone was between zones (NaN zone) → fixed + swept all 388 replay steps; added in-panel play controls and staggered labels |
| 8 | "Is this done completely as per requirements?" → "yes, start (except the Gemini key)" | Audited against the brief; wrote the report (feature spec, architecture + scalability diagrams, testing, results, AI usage), added spec + scaling to the app, deployment steps, video script | Report claims were checked against the code (corrected flight minutes and test counts) |
