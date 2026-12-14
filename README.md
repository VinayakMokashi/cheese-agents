# Cheese Agents: three LLM agent notebooks on Cerebras

> Based on the AC215 (Harvard) Lecture 6 agent notebooks. Added here: [changes so they run locally on Cerebras](#changes-from-the-course-versions), [running notes](#running-notes) and [findings](#findings).

Three notebooks that build LLM agents step by step. They run locally on Cerebras `gpt-oss-120b` (free tier) instead of OpenAI in Google Colab, and each one is saved with the outputs of a full run.

| Notebook | Framework | What it builds |
|---|---|---|
| [1_cheese_quiz_guild.ipynb](1_cheese_quiz_guild.ipynb) | OpenAI Agents SDK | From a plain LLM call to a prompt-built reasoning workflow and a tool-using agent; how the model's input shapes the answer (system prompt, retrieved documents, short- and long-term memory, tool results, structured output); tools and MCP servers; and the multi-agent "Cheese Quiz Guild", where a boss agent calls a researcher, a writer, a critic and a formatter to produce an interactive quiz |
| [2_travel_planner.ipynb](2_travel_planner.ipynb) | OpenAI Agents SDK | A travel-planning agent with mock search tools, where Python does all the budget math, the human must approve the final plan, guardrails check each reply and `assert`s test a scripted four-turn conversation |
| [3_cheese_newsletter.ipynb](3_cheese_newsletter.ipynb) | Microsoft Agent Framework | A newsletter "harness": a boss agent directs a researcher (web search) and an editor, while Python keeps the sources and the draft, validates every step and accepts only a saved (mock) e-mail |

Recommended order: 1 → 2 → 3. The same ideas in Google's Agent Development Kit (sequential agents, MCP tools, a FastAPI service, custom agents, RAG) are in the companion repository [google-adk-agents](https://github.com/VinayakMokashi/google-adk-agents).

## Setup

You need Python 3.12 (tested with 3.12.3) and a free Cerebras API key from [cloud.cerebras.ai](https://cloud.cerebras.ai).

**1. Clone and add your key**

```bash
git clone https://github.com/VinayakMokashi/cheese-agents.git
cd cheese-agents
cp .env.example .env        # then put your key in .env (it is git-ignored)
```

`provider_setup.py` also accepts `CEREBRAS_API_KEY` from your environment.

**2. Make one virtual environment per notebook**

The travel planner pins an older `openai-agents` (0.3.2, which needs `openai` 1.x) than the quiz notebook (0.27.0), so the notebooks cannot share one environment. With [uv](https://docs.astral.sh/uv/), for the quiz notebook:

```bash
uv venv .venv-quiz --python 3.12 --seed      # --seed adds pip, which the notebook's %pip cell uses
source .venv-quiz/bin/activate               # Windows PowerShell: .venv-quiz\Scripts\Activate.ps1
uv pip install -r requirements-quiz.txt
python -m ipykernel install --user --name cheese-quiz
deactivate
```

Repeat with `travel` and `newsletter` (`.venv-travel` + `requirements-travel.txt`, `.venv-newsletter` + `requirements-newsletter.txt`). With plain pip: `python -m venv .venv-quiz`, activate it, then `pip install -r requirements-quiz.txt` and the `ipykernel` line.

**3. Run**

Open a notebook in Jupyter or VS Code, choose its kernel (`cheese-quiz`, `cheese-travel` or `cheese-newsletter`) and run all cells. The first code cell installs the same pinned requirements into that kernel, so do not run these notebooks with your system Python.

## Changes from the course versions

Every changed code cell starts with `# CHANGED:`, and each notebook opens with a short list of its changes.

- **Provider.** Cerebras `gpt-oss-120b` through its OpenAI-compatible API ([provider_setup.py](provider_setup.py)), instead of OpenAI `gpt-4o` (quiz) and `gpt-5.6-luna` (travel, newsletter). The newsletter uses `OpenAIChatCompletionClient`, because `OpenAIChatClient` now uses OpenAI's Responses API, which Cerebras does not offer.
- **Tools + structured output.** Cerebras (and Groq) reject a request that has both tools and a strict JSON schema. For that case `provider_setup.py` moves the schema into the system prompt; the frameworks still validate the reply against it.
- **Web search.** DuckDuckGo function tools (`ddgs`, no key) instead of OpenAI's hosted web search: `WebSearchTool` in the quiz notebook, `get_web_search_tool()` in the newsletter (where every result is registered as a source). A function-tool search takes one agent turn, so the quiz's search agents get 30 turns instead of 10, and the guild 20 instead of 12.
- **Local instead of Colab.** No Colab secrets; `%pip` installs pinned requirements; the quiz's two support files are downloaded with `gdown` from Python only when missing (they are included here); local output folder; UTF-8 file reading; a wait until the local MCP server accepts connections.
- **Fixes.** Quiz Step 2 sent the system prompt as a user message and the question as a system message; the roles are now the right way round. The hosted-MCP cell prints a message instead of stopping the notebook when that server is down. The newsletter's reader e-mail addresses are `example.com` placeholders, and its saved-file paths stay relative (`newsletter_output/...`), so the outputs do not show your folder names.
- **Newsletter reminder.** If the orchestrator ends without calling `send_email`, it gets one reminder run with the same research and draft. The course's receipt check still decides whether the run succeeded (see [Findings](#findings)).
- **Interactive chat.** The travel planner's final `await chat_loop()` is commented out so that "run all" finishes; uncomment it to chat.

## Running notes

- **Tested** in December 2026 on Windows 11 with Python 3.12.3 and Cerebras `gpt-oss-120b`. The saved outputs come from full runs on 14 December 2026, all without errors: about 4 minutes for the quiz, 25 seconds for the travel planner and 2 minutes for the newsletter.
- **Rate limits.** Cerebras' free tier allowed 500K tokens per minute, which is plenty. Groq's free tier for `openai/gpt-oss-120b` allowed 8K tokens per minute, too little for these notebooks.
- **Search results vary.** DuckDuckGo results change between runs, and a search can fail or be rate-limited; the tool then returns an error message to the model instead of crashing.
- **Hosted MCP server.** The quiz notebook's `pavlos-fun-facts.dlops.io` server returned HTTP 500 or 503 every time we tried it in December 2026, so the saved output shows the notebook's message instead of fun facts. The local FastMCP server in the next section shows the same idea; it uses port 8001.
- **The newsletter never sends e-mail.** Its "send" saves HTML previews to `newsletter_output/` (git-ignored).
- **Defaults.** Agents created without a model use `gpt-oss-120b` (`OPENAI_DEFAULT_MODEL`). Tracing, which would upload to OpenAI, is off.

## Findings

- **Newsletter: the orchestrator sometimes stopped before saving.** In 3 of 6 runs on 14 December (before the reminder was added), gpt-oss-120b's orchestrator ended by writing the newsletter in its reply instead of calling `send_email`. The course's receipt check caught every case: the notebook raised "No successful tool receipt" instead of reporting success. A separate test ran the orchestrator once, then sent the reminder with the same research and draft. The first run ended without saving 3 times out of 3, after 2, 5 and 7 editor calls (its instructions allow four). Each time, the reminder run asked the editor for one more revision and then saved a valid newsletter. The three full notebook runs after the change did not need the reminder.
- **Newsletter: a cited source is not a checked fact.** As the notebook itself warns, the validator only checks that each story cites a source that search returned (and that offers have not expired). The saved run, made on 14 December, shows what gets through:
  - The Summerville issue invites readers to "join" a Lowes Foods wine-and-cheese tasting on 8 December, six days earlier, "at 5 PM"; the ticket page says 6:00 PM.
  - The Charlotte issue says "grab a seat" at a beer-and-cheese pairing whose Eventbrite page said "Sold out" (checked on 10 and 14 December; the 10 December run picked the same event). It also adds details that are not on that page (eight cheeses, water and crackers).
  - The Summerville closing gives the brand an e-mail address and a 1-800 number that come from none of its sources.
- **Quiz: search as a function tool needs more turns.** Each DuckDuckGo search is one agent turn, so the course's limits were too low: on 10 December the `SimpleAgent` researcher and Professor Stilton stopped at 10 turns, and the "Greek cheeses" guild at 12 (`MaxTurnsExceeded`). With 30 and 20 turns, every later run finished.
- **Quiz: an internal reference reached the final quiz.** In the saved "Cheeses from Star Wars" quiz, question 4 starts "According to fact 4, ...", which refers to the writer's numbered fact list that players never see. Nothing in the guild's review removed it. The quiz heading is always "Quiz" because the quiz JSON schema has no topic field for `render_quiz_html` to show.
- **Travel: the soft guardrail fired.** In the saved run, the model wrote flight prices ("$220 per person") in its options message, so the notebook printed "[warning] The model repeated a monetary amount in narrative output." This guardrail only warns. The final costs come from Python ($2,690 of the $6,000 budget), and all four scripted turns passed their `assert`s.
