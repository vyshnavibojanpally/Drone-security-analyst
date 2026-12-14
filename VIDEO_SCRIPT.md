# 5-minute walkthrough: script and shot list

Record through the assignment portal, in your own voice. About 80 % demo, 20 % process.
Before recording: app open on the deployed link, paused at the full day; the report doc and VS Code open in other tabs.

| Time | On screen | What to say (in your own words) |
|---|---|---|
| 0:00–0:20 | Overview tab, full day | What it is: an agent that watches a property through a docked drone, from simulated telemetry and text-described frames. One line on the AI summary at the top. |
| 0:20–1:30 | Sidebar → **23:55**, play at 2×, map + live feed | The drone launches and hovers over the gate. Read one frame aloud and show what was parsed from it. Point out that three different wordings become one person, P-005. At **00:01** the loitering alert fires; show the "context used" line. |
| 1:30–2:40 | Sidebar → **02:13**, play | The F150 enters with its lights off. The alert cites the **12:00 and 14:30 visits**: this is context across the whole day. Then the perimeter breach, the people in the warehouse, and the low-battery return. Mention that rules decide alerts and Gemini only explains. |
| 2:40–3:10 | Alerts tab (sort by severity) | Recommended actions; Gemini assessment per alert. Registered cars, the delivery driver and the fox raised no alert. |
| 3:10–3:40 | Frame index → "All truck events"; Ask the agent → "How many times did the blue F150 visit?" | Indexed frame by frame; querying by object and by time. Open the tool-call expander to show the answer comes from the index. |
| 3:40–4:05 | How it works tab → scaling table | How it scales: vision on the dock behind a keyframe gate, a message bus split by site, per-site memory; about 7 frames/s at 1,000 docks; the LLM is never on the alert path. |
| 4:05–5:00 | VS Code: the Claude Code chat, `PROMPTS.md`, terminal running `pytest` (52 passed) | **Process:** your first prompt (the brief), asking it to rate its understanding, then the plan *before* any code. The scope call: real video, then back to text as the brief says. Catching the static map and having it drive the app in Chrome, which found a crash the tests missed. |

Tips: rehearse once with a timer; at 2× playback each mission takes about 40–60 s, so press pause while you talk.
