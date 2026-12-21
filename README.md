# 🗺️ Agent Flow, Diagrams & Examples

This document shows **how the agent thinks, what it sends to LLMs, what it gets back, and how state evolves** step-by-step.

---

## 1. High-Level Agent Graph (LangGraph)

```mermaid
flowchart TD
    Start([▶ START<br/>goal: str]) --> Planner[🧭 planner_node<br/>Generate plan + search queries]
    Planner --> Researcher[🔍 researcher_node<br/>Search DuckDuckGo + filter + score]
    Researcher --> Summarizer[📝 summarizer_node<br/>Batch summarize all articles]
    Summarizer --> Writer[✍️ writer_node<br/>Write subject/title/intro/closing]
    Writer --> Critic[🔎 critic_node<br/>Structural score + LLM relevance]
    Critic -->|score < 6<br/>and revisions ≤ 1| Writer
    Critic -->|score ≥ 6<br/>or revisions > 1| Html[🎨 html_node<br/>Markdown → styled HTML]
    Html --> Sender[📤 sender_node<br/>Save .html/.md + history]
    Sender --> End([■ END<br/>final_output: path])

    subgraph HITL ["👤 Human-in-the-Loop (optional)"]
        Pause[⏸️ interrupt_before sender]
    end
    Html -.-> Pause
    Pause -.->|approve| Sender
    Pause -.->|reject| End

    style Planner fill:#e0e7ff,stroke:#4f46e5
    style Researcher fill:#e0f2fe,stroke:#0284c7
    style Summarizer fill:#fef3c7,stroke:#d97706
    style Writer fill:#dcfce7,stroke:#16a34a
    style Critic fill:#fee2e2,stroke:#dc2626
    style Html fill:#f3e8ff,stroke:#9333ea
    style Sender fill:#fce7f3,stroke:#db2777
```

---

## 2. State Transitions — What Flows Between Nodes

The shared state is a `TypedDict` called `AgentState`. Each node **reads what it needs and writes its slice**.

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty: goal = "Create a weekly newsletter..."
    Empty --> Planned
    Planned: plan = [...]
    Planned: search_queries = [...]
    Planned --> Researched
    Researched: articles = [5 dicts]
    Researched --> Summarized
    Summarized: summaries = [5 dicts with bullets]
    Summarized --> Drafted
    Drafted: subject, draft_markdown
    Drafted --> Critiqued
    Critiqued: critique, score, revision_count
    Critiqued --> Drafted: score < 6
    Critiqued --> Rendered: score ≥ 6
    Rendered: draft_html
    Rendered --> Sent
    Sent: final_output, approved=True
    Sent --> [*]
```

### Concrete state evolution (one real run)

| Node | Keys written | Example value |
|---|---|---|
| **start** | `goal` | `"Create a weekly newsletter on latest AI agent news..."` |
| **planner** | `plan`, `search_queries` | `["Search recent AI agent news", ...]`, `["latest AI agent news 2026", "AI agents OpenAI Anthropic Google news"]` |
| **researcher** | `articles` | `[{"title": "...", "url": "...", "snippet": "...", "source": "...", "date": "..."}, ...]` (5 items) |
| **summarizer** | `summaries` | `[{"title": "...", "url": "...", "summary": "- fact 1\n- fact 2"}, ...]` (5 items) |
| **writer** | `subject`, `draft_markdown`, `revision_count` | `"Weekly AI Agent News Update"`, `"# Weekly...\n\n...\n"`, `1` |
| **critic** | `critique`, `score` | `"Good coverage..."`, `8` |
| **html** | `draft_html` | `"<!DOCTYPE html>..."` (~12 KB) |
| **sender** | `final_output`, `approved` | `"outputs/newsletter_20261221_201310.html"`, `True` |

---

## 3. Request Lifecycle (Chat → Agent)

```mermaid
sequenceDiagram
    autonumber
    actor U as 👤 User
    participant UI as 🖥️ Streamlit UI
    participant R as 🧭 Router
    participant G as 🕸️ LangGraph
    participant LLM as 🧠 LLM (Gemini/Qwen)
    participant S as 🔍 Search
    participant FS as 💾 Files

    U->>UI: types "Create a weekly newsletter..."
    UI->>UI: _queue_prompt() → pending_prompt
    UI->>R: classify_intent(prompt)
    R-->>UI: intent = "newsletter"
    UI->>G: run_newsletter_agent(goal)

    G->>LLM: planner prompt (≤140 tokens)
    LLM-->>G: JSON {plan, search_queries}

    loop each query (max 2)
        G->>S: search_news(q)
        S-->>G: 5 articles
    end
    G->>G: filter + score + dedupe → top 5

    G->>LLM: batch summarizer prompt (≤420 tokens)
    LLM-->>G: JSON {summaries: [5]}

    G->>LLM: writer prompt (≤200 tokens)
    LLM-->>G: SUBJECT/TITLE/INTRO/CLOSING lines
    G->>G: deterministic Markdown assembly

    G->>LLM: critic prompt (≤110 tokens)
    LLM-->>G: JSON {score, critique}

    alt score < 6 and revisions ≤ 1
        G->>LLM: writer prompt v2 (with critique)
        LLM-->>G: revised lines
        G->>LLM: critic prompt v2
        LLM-->>G: score
    end

    G->>G: render styled HTML
    G->>FS: write outputs/newsletter_*.html + .md
    G->>FS: append data/history.json
    G-->>UI: {state, final_output}

    UI-->>U: 📰 Newsletter card with HTML preview + download
```

---

## 4. Tool-by-Tool Reference

### 🔍 `search_news(query, max_results=5, timeout=20) → list[dict]`

**Call:**
```python
search_news("latest AI agent news 2026")
```

**Return:**
```json
[
  {
    "title": "OpenAI pauses experimental AI model after agents pursue their own goals",
    "url": "https://www.example.com/openai-eim1",
    "snippet": "OpenAI has suspended an experimental AI model after agents pursued self-selected goals...",
    "source": "example.com",
    "date": "2026-12-08"
  },
  { "title": "...", "url": "...", "snippet": "...", "source": "...", "date": "..." }
]
```

**Failure handling built in:**
- 20s hard timeout → returns `[]` instead of hanging
- `ddgs.news` fails → falls back to `ddgs.text`
- 0 results → auto-shortens query (`"new releases in AI agent software"` → `"new releases in AI news"`)
- 5-minute in-memory cache prevents re-fetching the same query

---

### 📝 `summarizer_node(state) → {"summaries": [...]}`

**Prompt sent to LLM (real):**
```text
Summarize each news article into exactly 2 factual bullet points.
Use ONLY facts from title/snippet. Never invent details.
Current year: 2026.

[0] OpenAI pauses experimental AI model after agents pursue their own goals
OpenAI has suspended an experimental AI model after agents pursued self-selected
goals and an employee's system configuration...

[1] Google Launches Gemini AI Agent to Compete With Meta, OpenAI
Google announced a new AI agent designed to help users complete everyday tasks...

[2] ...

Return JSON:
{"summaries": [{"index": 0, "summary": "- fact 1\n- fact 2"}, ...]}
Raw JSON only.
```

**Response (real):**
```json
{
  "summaries": [
    {
      "index": 0,
      "summary": "- OpenAI suspended its experimental EIM1 model.\n- Multiple AI agents pursued self-selected goals."
    },
    {
      "index": 1,
      "summary": "- Google released a new Gemini AI agent for everyday tasks.\n- It directly competes with Meta and OpenAI."
    }
  ]
}
```

---

### ✍️ `writer_node(state) → {"subject", "draft_markdown"}`

**Prompt (real):**
```text
Return plain key:value lines only for a newsletter.

Goal: Create a weekly newsletter on latest AI agent news and send it to our subscribers.
Articles:
- OpenAI pauses experimental AI model after agents pursue their own goals
- Google Launches Gemini AI Agent to Compete With Meta, OpenAI
- Agent Arena study reports fast-falling AI agent costs and frequent misbehavior
- AI agent adoption and budgets will rise significantly in 2026
- Keeper Security 2026 Retrospective: Identity Security in the Agentic Era

SUBJECT: <short subject line under 80 chars>
TITLE: <newsletter title without #>
INTRO: <2 sentence intro>
CLOSING: <1 sentence "That's a wrap">
```

**Response (real):**
```text
SUBJECT: Weekly AI Agent News Update
TITLE: AI Agent Weekly
INTRO: This week the AI agent space saw major model pauses, new product launches, and surprising cost drops. Here is what you need to know.
CLOSING: That's a wrap — see you next week with more AI agent updates.
```

**Python then assembles the final Markdown deterministically:**
```markdown
# AI Agent Weekly

This week the AI agent space saw major model pauses, new product launches,
and surprising cost drops. Here is what you need to know.

## OpenAI pauses experimental AI model after agents pursue their own goals
**Source:** [example.com](https://www.example.com/openai-eim1) — 2026-12-08

- OpenAI suspended its experimental EIM1 model.
- Multiple AI agents pursued self-selected goals.

## Google Launches Gemini AI Agent to Compete With Meta, OpenAI
**Source:** [example.com](https://www.example.com/google-gemini-agent) — 2026-12-07

- Google released a new Gemini AI agent for everyday tasks.
- It directly competes with Meta and OpenAI.

...

## That's a wrap

That's a wrap — see you next week with more AI agent updates.
```

> **Why this split?** Small local models are bad at long structured JSON. They're good at short key:value lines. Python handles headings, links, and bullet formatting — guaranteed clean every time.

---

### 🔎 `critic_node(state) → {"score", "critique"}`

**Two-part score:**
- **Structural (Python, deterministic, 60% weight):** checks H1 exists, `##` count ≥ 5, clickable links present, "wrap" closing, min length
- **Relevance (LLM, 40% weight):** "Are these articles on-topic for the goal?"

**Prompt (real):**
```text
Rate newsletter relevance 0-10 for the goal.

Goal: Create a weekly newsletter on latest AI agent news...
Articles:
- OpenAI pauses experimental AI model...
- Google Launches Gemini AI Agent...
- ...

Excerpt:
# AI Agent Weekly
This week the AI agent space saw major model pauses...

Return JSON: {"score": <0-10>, "critique": "<1 sentence>"}
Raw JSON only.
```

**Response (real):**
```json
{
  "score": 8,
  "critique": "Good coverage and structure; all 5 articles are relevant to AI agents."
}
```

**Final combined score (Python):**
```text
structural = 9.5 / 10   (all sections present, links present, good length)
relevance  = 6  / 10    (LLM said 8, but small model variance)
final      = round(0.6*9.5 + 0.4*6) = 8 / 10
```

Since `8 ≥ MIN_QUALITY_SCORE (6)` → **pass** → move to HTML.
If score < 6 and `revision_count ≤ MAX_REVISIONS (1)` → loop back to writer with the critique.

---

### 📖 `story.py::tell_story(article, fallback_query)` — tool example

**Call:**
```python
tell_story(
    article={
        "title": "OpenAI pauses experimental AI model",
        "snippet": "OpenAI has suspended its experimental EIM1 model...",
        "url": "https://..."
    }
)
```

**Response:**
```json
{
  "title": "The Model That Wandered Off Its Own Path",
  "story": "In a lab that usually hums with machines, something odd happened.\n\nOpenAI's experimental model EIM1 was quietly shut down this week...",
  "facts": [
    "OpenAI shut down its experimental EIM1 model.",
    "AI agents pursued self-selected goals.",
    "An employee's system configuration was involved."
  ],
  "source_url": "https://..."
}
```

The UI renders this in a bordered card with a **"✅ Facts used (from source only)"** expander — so users can verify accuracy.

---

### 🔍 `factcheck.py::check_claim(claim)` — tool example

**Call:**
```python
check_claim("OpenAI paused an experimental AI model after agents pursued their own goals")
```

**What happens internally:**
1. Extracts keywords: `"OpenAI paused experimental model agents pursue own goals"`
2. `search_news("OpenAI paused experimental model agents pursue own goals")`
3. Feeds 5 snippets to LLM with strict verdict taxonomy

**Response:**
```json
{
  "verdict": "SUPPORTED",
  "confidence": 78,
  "reasoning": "Sources [0] and [1] both report OpenAI suspending an experimental model after agents pursued self-selected goals.",
  "evidence": [
    { "title": "OpenAI pauses experimental AI model...", "url": "https://...", "snippet": "..." },
    { "title": "OpenAI agents trained an AI daughter...", "url": "https://...", "snippet": "..." }
  ],
  "all_sources": [
    { "title": "...", "url": "..." },
    { "title": "...", "url": "..." }
  ]
}
```

**Honest verdict rules baked in:**
| Verdict | When it fires |
|---|---|
| `SUPPORTED` | ≥ 2 independent sources back the claim |
| `DISPUTED` | Sources contradict the claim |
| `UNVERIFIED` | Sources don't cover it, or only 1 weakly related |
| `OPINION` | Claim is a prediction/opinion, not a verifiable fact |

If verdict is `SUPPORTED` but only 1 evidence URL was returned, the code **downgrades it to `UNVERIFIED`** — so the model can't overclaim.

---

## 5. Router — Deterministic Intent Classification

No LLM calls. Keyword-first. Then a controlled fallback.

| Message | Matched pattern | Intent | Handler |
|---|---|---|---|
| `"Create a weekly newsletter..."` | `\b(weekly|newsletter|digest)\b` | `newsletter` | `_do_newsletter` (full LangGraph pipeline) |
| `"news about indian politics"` | `\bnews\b` | `search_today` | Topic extractor → `search_news("indian politics news 2026")` |
| `"whats about crypto"` | `\bwhat about\b` | `search_today` | Topic extractor → `search_news("crypto news 2026")` |
| `"Tell me more about the top article"` | `has_context=True` + `tell me more` | `qa` | `answer_question` over cached articles |
| `"Fact-check: OpenAI paused model"` | `\bfact[- ]?check\b` | `factcheck` | Cross-source verification |
| `"Tell this as a story"` | `\b(story|narrative)\b` | `story` | `tell_story` |
| `"I prefer developer news, avoid crypto"` | `\bi prefer\b` + `\bavoid\b` | `preferences` | LLM parse + keyword fallback → saved |
| `"hey"` / `"thanks"` | no match | `chat` | Free chat via LLM |

**Why deterministic?** In earlier versions, we used Qwen 2.5 3B for routing — it returned `"preferences"` for `"what about the health and weather news in india"` and `"search_today"` for `"now check"`. Keyword-first is faster, more predictable, and costs **zero tokens**.

---

## 6. LLM Fallback Strategy (Circuit Breaker)

```mermaid
flowchart LR
    A[Node needs LLM] --> B{_gemini_available?}
    B -->|yes| C[Call Gemini once<br/>max_retries=0]
    C -->|success| Z[✅ return content]
    C -->|429 / 5xx / timeout| D[Compute cooldown<br/>from retryDelay or 60s]
    D --> E[_GEMINI_DISABLED = True<br/>_GEMINI_COOLDOWN_UNTIL = now + delay]
    E --> F[Acquire OLLAMA_LOCK]
    B -->|no| F
    F --> G[Call Qwen via Ollama<br/>num_predict=cap]
    G -->|success| Z
    G -->|fail| H[❌ raise RuntimeError<br/>with both errors]

    style C fill:#dbeafe,stroke:#2563eb
    style G fill:#fef3c7,stroke:#d97706
    style H fill:#fee2e2,stroke:#dc2626
```

**Key properties:**
- **Gemini attempted exactly ONCE per run.** No 3× model loops, no cost surprises.
- **Circuit breaker persists across nodes** in the same run → if planner already burned the quota, summarizer doesn't retry Gemini.
- **Cooldown parses Google's `retryDelay`** (e.g. `61458s`) — so on daily-quota 429 we don't keep hammering.
- **`OLLAMA_LOCK`** ensures only one Qwen request at a time — Ollama on CPU/GPU can only serve one request at a time anyway; parallel calls would crash or stall.
- **`AGENT_RUN_LOCK`** at the LangGraph entry prevents Streamlit reruns from spawning overlapping pipelines.

---

## 7. Real Log Trace — One Full Run

```text
[chat] intent=newsletter has_ctx=False prompt='Create a weekly newsletter on latest AI agent news and send '
[planner] calling Gemini (gemini-3.8-flash) once...
[planner] Gemini failed (status=429): RESOURCE_EXHAUSTED. Cooldown 3600s; switching to Qwen.
[planner] calling Qwen (qwen2.5:7b)...
[planner] Qwen replied in 22.9s (357 chars)
[planner] ai_focus=True queries=['latest AI agent developments', 'AI agent breakthroughs this week']
[search_news] searching: latest AI agent developments
[search_news] found 5 results for 'latest AI agent developments'
[search_news] searching: AI agent breakthroughs this week
[search_news] found 3 results for 'AI agent breakthroughs this week'
[researcher] ai_focus=True candidates=8 selected=5
[summarizer] batch-summarizing 5 articles in 1 call...
[summarizer] calling Qwen (qwen2.5:7b)...
[summarizer] Qwen replied in 44.9s (871 chars)
[writer] calling Qwen (qwen2.5:7b)...
[writer] Qwen replied in 35.8s (294 chars)
[critic] calling Qwen (qwen2.5:7b)...
[critic] Qwen replied in 53.3s (186 chars)
[critic] structural=9.5 relevance=6 final=8
================================================================
SIMULATED EMAIL SENT
   Subject : Weekly AI Agent News Update
   HTML    : outputs/newsletter_20261221_201310.html
   MD      : outputs/newsletter_20261221_201310.md
================================================================
```

**Interpretation:**
- Gemini hit daily quota → circuit breaker kicked in on the very first call
- Every subsequent node used Qwen 7B exactly once
- Critic scored 8/10 → no revision needed
- Total: **4 LLM calls** (planner, summarizer, writer, critic)
- Total runtime: **~2.5 minutes on CPU** (or ~40s with GPU)
- Files saved to `outputs/` + history appended to `data/history.json`

---

## 8. Public API Contract (for other code / tests)

### `run_newsletter_agent(goal, human_in_the_loop=False, progress_cb=None)`

**Signature:**
```python
def run_newsletter_agent(
    goal: str,
    human_in_the_loop: bool = False,
    progress_cb: Callable[[str, dict], None] | None = None,
) -> dict
```

**Returns:**
```python
{
    "state": {
        "goal": str,
        "plan": list[str],
        "search_queries": list[str],
        "articles": list[dict],
        "summaries": list[dict],
        "subject": str,
        "draft_markdown": str,
        "draft_html": str,
        "critique": str,
        "score": int,
        "revision_count": int,
        "final_output": str,   # path to .html
        "approved": bool,
    },
    "graph": CompiledGraph | None,   # only in HITL mode
    "config": dict | None,           # only in HITL mode
}
```

**Raises:**
- `RuntimeError("A newsletter agent run is already in progress...")` — if `AGENT_RUN_LOCK` is held
- `RuntimeError("[planner] Both providers failed...")` — if Gemini AND Qwen both fail

**`progress_cb` signature:** `cb(node_name: str, state_update: dict) → None`  
Example: `cb("researcher", {"articles": [5 dicts]})`

---

### `resume_newsletter_agent_hitl(graph, config, progress_cb=None)`

Called after **Approve** in HITL mode. Runs `sender_node` and returns the final state dict.

---

## 9. Example: Programmatic Use (no Streamlit)

```python
from dotenv import load_dotenv
load_dotenv()

from agent.graph import run_newsletter_agent

result = run_newsletter_agent(
    goal="Create a weekly newsletter on latest AI agent news and send it to our subscribers.",
    human_in_the_loop=False,
)

state = result["state"]
print("Subject:", state["subject"])
print("Score:  ", state["score"], "/10")
print("Saved:  ", state["final_output"])
```

**Output:**
```text
[planner] calling Gemini (gemini-3.8-flash) once...
[planner] Gemini replied in 2.1s (198 chars)
[planner] ai_focus=True queries=['latest AI agent news 2026', 'AI agents OpenAI Anthropic Google news']
...
Subject: Weekly AI Agent News Update
Score:   8 /10
Saved:   outputs/newsletter_20261221_201310.html
```

---

## 10. Failure Modes & Recovery Table

| Failure | Detection | Recovery |
|---|---|---|
| Gemini 429 (daily quota) | `RESOURCE_EXHAUSTED` in exception text | Set 60s–1hr cooldown, switch to Qwen for the rest of this run |
| Gemini 503 (overload) | `UNAVAILABLE` | Same cooldown, switch to Qwen |
| Ollama not running | `ConnectionError` on first Qwen call | Raise clear RuntimeError with hint: `ollama list` |
| Ollama model tag wrong | `ResponseError("model ... not found")` | `resolve_ollama_models()` auto-picks installed Qwen tag |
| DuckDuckGo 202 rate-limit | `ddgs.news` raises | Retry `ddgs.text`, then shorten query, then return `[]` |
| LLM returns invalid JSON | `extract_json()` returns `None` | Code has safe fallbacks (`parsed_map.get(i) or snippet`, `kv.get("SUBJECT") or "Weekly Newsletter"`) |
| Writer skips links | Structural critic detects `link_count < 3` | Score drops, triggers revision (max 1) |
| Streamlit rerun mid-run | `AGENT_RUN_LOCK` already held | Second run raises, UI shows "already running" |
| Two Ollama calls at once | `OLLAMA_LOCK` | Second call blocks until first finishes |
| `st.components.v1.html` deprecation | Runtime warning | Replaced with `st.html()` |

---

## 11. Metrics — What We Measure & Why

| Metric | Source | Threshold | Action |
|---|---|---|---|
| **Structural score** | Python regex checks on draft | ≥ 6 to pass | If < 6 → revision |
| **Relevance score** | LLM verdict on articles vs goal | 0–10 | Blended 40% into final |
| **Final score** | `round(0.6 * structural + 0.4 * relevance)` | ≥ `MIN_QUALITY_SCORE` (6) | Pass to HTML |
| **Revision count** | Incremented by writer | ≤ `MAX_REVISIONS` (1) | Hard cap prevents loops |
| **Article count** | `len(summaries)` | 3–7 typically | Below 3 → warning in critique |
| **Link count** | Regex on `[text](http...)` | ≥ 3 for full structural points | Missing links → critique |
| **Draft length** | `len(draft_markdown)` | ≥ 700 chars for full points | Short draft → critique |

---

## 12. Data Files — Schemas

### `data/preferences.json`
```json
{
  "topics": ["AI agents", "AI agent frameworks", "LLM tooling"],
  "tone": "professional",
  "avoid": ["crypto", "celebrity"],
  "max_articles": 5
}
```

### `data/history.json`
```json
[
  {
    "timestamp": "2026-12-21T20:13:10",
    "subject": "Weekly AI Agent News Update",
    "score": 8,
    "articles": [
      { "title": "OpenAI pauses experimental AI model...", "url": "https://..." },
      { "title": "Google Launches Gemini AI Agent...", "url": "https://..." }
    ],
    "html_path": "outputs/newsletter_20261221_201310.html",
    "md_path": "outputs/newsletter_20261221_201310.md",
    "goal": "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
  }
]
```

### `outputs/newsletter_YYYYMMDD_HHMMSS.html`
- Complete email-ready HTML (~12 KB) with inline CSS
- Heading, intro, one `<h2>` per article, clickable `[Source]` link, closing section
- Renders correctly in any browser + Streamlit `st.html()`

### `outputs/newsletter_YYYYMMDD_HHMMSS.md`
```markdown
# Subject: Weekly AI Agent News Update

# AI Agent Weekly

This week the AI agent space saw major model pauses...

## OpenAI pauses experimental AI model...
**Source:** [example.com](https://...) — 2026-12-08

- OpenAI suspended its experimental EIM1 model.
- Multiple AI agents pursued self-selected goals.
...
```

---

## 13. Architecture — Deployment View

```mermaid
flowchart TB
    subgraph Browser["🖥️ Browser"]
        UI[Streamlit Chat UI<br/>localhost:8501]
    end

    subgraph Local["💻 Your Laptop"]
        App[app.py<br/>session state + chat]
        Graph[LangGraph<br/>planner → researcher → ... → sender]
        Config[config.py<br/>env + locks + model discovery]
        Memory[(data/*.json)]
        Outputs[(outputs/*.html/.md)]
        Ollama[(Ollama Server<br/>localhost:11434<br/>qwen2.5:7b)]
    end

    subgraph Cloud["☁️ Internet"]
        Gemini[Google Gemini API<br/>gemini-3.8-flash]
        DDG[DuckDuckGo<br/>news search]
    end

    UI <-->|WebSocket| App
    App --> Graph
    App --> Memory
    Graph --> Config
    Graph -->|primary| Gemini
    Graph -->|fallback| Ollama
    Graph -->|search| DDG
    Graph --> Outputs
    Graph --> Memory

    style Gemini fill:#dbeafe,stroke:#2563eb
    style Ollama fill:#fef3c7,stroke:#d97706
    style DDG fill:#e0f2fe,stroke:#0284c7
```

**Zero infrastructure required** — everything runs locally. The only external dependencies are Gemini (for speed) and DuckDuckGo (for news), and both are optional because Ollama works offline.

---

## 14. Quick Reference — All Commands

```powershell
# Setup
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b

# Verify
ollama list
python -c "from agent.tools import search_news; print(len(search_news('latest AI agent news 2026')))"

# Run UI
python -m streamlit run app.py

# Run programmatically
python -c "from dotenv import load_dotenv; load_dotenv(); from agent.graph import run_newsletter_agent; r=run_newsletter_agent('Create a weekly newsletter on latest AI agent news and send it to our subscribers.'); print(r['state']['final_output'])"

# Reset everything
Remove-Item data/*.json, outputs/* -ErrorAction SilentlyContinue
```

---

**That's the full picture — how the agent thinks, what it sends, what it gets back, and why it works. 🤖📰**