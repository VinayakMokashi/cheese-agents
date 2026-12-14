"""Provider setup shared by the three notebooks.

The original AC215 notebooks call OpenAI (gpt-4o / gpt-5.6-luna) from Google Colab.
These versions use Cerebras' OpenAI-compatible API (gpt-oss-120b, free tier) instead.
Three gaps are bridged here:

1. Key: CEREBRAS_API_KEY from the environment, or from a .env file in this folder
   (or in a `secrets/` folder next to this repository). It is never printed.
2. Cerebras (like Groq) rejects a request that has BOTH tools and a strict
   json_schema response_format ("tools is incompatible with response_format").
   For exactly that case the client drops response_format, puts the schema in
   the system message, and strips code fences from the final reply. The agent
   frameworks still validate the reply against the same schema afterwards.
3. OpenAI's hosted web search tool does not exist on Cerebras: search_web() is a
   plain DuckDuckGo search (ddgs, no key) that the notebooks wrap as a tool.
"""
import json
import os
import re
from pathlib import Path

from dotenv import dotenv_values
from openai import AsyncOpenAI, OpenAI

HERE = Path(__file__).resolve().parent
BASE_URL = "https://api.cerebras.ai/v1"
MODEL = "gpt-oss-120b"


def _load_key():
    key = os.getenv("CEREBRAS_API_KEY")
    for env_file in (HERE / ".env", HERE.parent / "secrets" / ".env"):
        if not key and env_file.is_file():
            key = dotenv_values(env_file).get("CEREBRAS_API_KEY")
    if not key:
        raise RuntimeError("CEREBRAS_API_KEY not found: set it in your environment or in a .env "
                           "file next to the notebooks (copy .env.example). See README.md.")
    return key


_KEY = _load_key()

# Counts how often the tools+schema workaround was used.
STATS = {"requests": 0, "schema_moved_to_prompt": 0}

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def _adapt(kw):
    STATS["requests"] += 1
    rf, tools = kw.get("response_format"), kw.get("tools")
    if not (rf and tools and isinstance(rf, dict) and rf.get("type") == "json_schema"):
        return kw, False
    STATS["schema_moved_to_prompt"] += 1
    schema = rf.get("json_schema", {}).get("schema", {})
    note = ("\n\nOUTPUT FORMAT: when you have finished using tools, your final reply must be "
            "ONLY a JSON value (no prose, no Markdown, no code fences) that validates against "
            "this JSON schema:\n" + json.dumps(schema))
    msgs = [dict(m) if isinstance(m, dict) else m for m in kw["messages"]]
    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") in ("system", "developer") \
            and isinstance(msgs[0].get("content"), str):
        msgs[0]["content"] += note
    else:
        msgs.insert(0, {"role": "system", "content": note.strip()})
    kw = {k: v for k, v in kw.items() if k != "response_format"}
    kw["messages"] = msgs
    return kw, True


def _clean(resp):
    for ch in getattr(resp, "choices", None) or []:
        m = ch.message
        if m.content and not m.tool_calls:
            mm = _FENCE.match(m.content)
            if mm:
                m.content = mm.group(1)
    return resp


def make_clients():
    """Sync + async OpenAI SDK clients pointed at Cerebras, with the workaround installed."""
    sync_c = OpenAI(base_url=BASE_URL, api_key=_KEY, max_retries=4)
    async_c = AsyncOpenAI(base_url=BASE_URL, api_key=_KEY, max_retries=4)

    s_orig = sync_c.chat.completions.create

    def s_create(*a, **kw):
        kw, adapted = _adapt(kw)
        r = s_orig(*a, **kw)
        return _clean(r) if adapted else r

    a_orig = async_c.chat.completions.create

    async def a_create(*a, **kw):
        kw, adapted = _adapt(kw)
        r = await a_orig(*a, **kw)
        return _clean(r) if adapted else r

    sync_c.chat.completions.create = s_create
    async_c.chat.completions.create = a_create
    return sync_c, async_c


def setup_openai_agents():
    """Point the OpenAI Agents SDK at Cerebras (Chat Completions API, tracing off)."""
    from agents import set_default_openai_api, set_default_openai_client, set_tracing_disabled

    sync_c, async_c = make_clients()
    set_default_openai_client(async_c, use_for_tracing=False)
    set_default_openai_api("chat_completions")
    set_tracing_disabled(True)  # tracing would upload to OpenAI and needs an OpenAI key
    os.environ["OPENAI_DEFAULT_MODEL"] = MODEL  # for agents created without a model
    return sync_c, async_c


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """DuckDuckGo text search (stand-in for OpenAI's hosted web search tool)."""
    from ddgs import DDGS

    try:
        hits = DDGS().text(query, max_results=max_results) or []
    except Exception as e:  # rate limits / network: report to the model instead of crashing
        return [{"error": f"search failed: {type(e).__name__}: {e}"}]
    return [{"title": h.get("title", ""), "url": h.get("href", ""), "snippet": h.get("body", "")}
            for h in hits]
