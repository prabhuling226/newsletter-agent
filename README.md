# 🧠 AI Newsletter Agent

An autonomous AI agent that researches, summarizes, writes, critiques, and generates professional newsletters from a simple natural-language instruction.

Built using **Python, LangGraph, LangChain, Gemini, Groq, and Streamlit**, this project demonstrates practical Agentic AI concepts such as multi-step reasoning, tool usage, self-reflection, conditional workflows, Human-in-the-Loop (HITL), memory, and LLM fallback mechanisms.

🌐 **Live Demo:** https://newsagentprabhu.streamlit.app/

---

## 🚀 Project Overview

Creating a quality newsletter manually involves searching for articles, reading multiple sources, selecting relevant stories, summarizing information, formatting content, and reviewing everything before distribution.

The AI Newsletter Agent automates this workflow.

Simply provide a natural-language goal:

> Create a weekly newsletter on the latest AI agent news and send it to our subscribers.

The agent autonomously executes:

**Plan → Research → Summarize → Write → Critique → Revise → Format → Simulate Send**

Unlike a traditional chatbot that generates an answer from a single prompt, this application uses a multi-node LangGraph state machine to execute an entire workflow.

---

## ✨ Key Features

### 1. Autonomous Newsletter Generation
- Accepts plain-English newsletter goals.
- Generates research plans and search queries.
- Searches news using DuckDuckGo.
- Removes duplicate articles.
- Filters outdated and irrelevant content.
- Selects the five most relevant articles.
- Generates summaries and assembles a structured newsletter.

### 2. Agentic Workflow with LangGraph
- Seven specialized processing nodes.
- Shared state management using `TypedDict`.
- Conditional routing between workflow nodes.
- Self-reflection and revision loops.
- Checkpointing with `MemorySaver`.
- Single-function execution of the complete pipeline.

### 3. Self-Reflection and Critique
The agent evaluates its generated newsletter using a hybrid scoring mechanism:

- 60% Structural evaluation using Python.
- 40% Relevance evaluation using an LLM.

If the score is below 6, the writer receives feedback and gets one opportunity to improve the newsletter.

### 4. Human-in-the-Loop (HITL)
Users can choose between:

- **Autonomous Mode:** Executes the complete workflow automatically.
- **Human-in-the-Loop Mode:** Pauses before the sender node and waits for user approval.

Users can approve or cancel the newsletter before the simulated sending step.

### 5. Multiple LLM Providers
- Primary model: Google Gemini.
- Fallback model: Groq (`openai/gpt-oss-120b`).
- Automatic fallback when Gemini encounters quota, timeout, or availability errors.
- Circuit breaker to prevent repeated failed requests.

### 6. Additional AI Assistant Capabilities

| Feature | Description |
|---|---|
| Today's Top News | Searches and displays current news based on the requested topic. |
| Q&A | Answers questions using cached articles and source references. |
| Fact-Checking | Cross-references claims against multiple sources. |
| Story Mode | Converts news articles into readable narratives. |
| Preferences | Stores preferred topics, excluded topics, and writing tone. |

### 7. Cost Optimization
- Batched article summarization.
- One-hour response caching.
- Daily LLM request limits.
- Daily newsletter generation limits.
- Session-based rate limiting.
- Minimum request pacing.
- Free-tier model safeguards.

### 8. Security and Reliability
- Prompt-injection detection.
- User input sanitization.
- URL validation.
- API key redaction in error messages.
- Input length restrictions.
- Concurrency locks.
- Fallback handling for malformed LLM responses.

---

## 🏗️ System Architecture

The newsletter generation workflow consists of seven LangGraph nodes.

```text
              USER INPUT
                   |
                   v
             PLANNER NODE
                   |
                   v
           RESEARCHER NODE
                   |
                   v
          SUMMARIZER NODE
                   |
                   v
             WRITER NODE
                   |
                   v
             CRITIC NODE
                   |
             Quality Score
                   |
          +--------+--------+
          |                 |
       Score < 6         Score >= 6
          |                 |
          v                 |
      WRITER NODE           |
       (Revision)           |
          |                 |
          +-----------------+
                   |
                   v
              HTML NODE
                   |
                   v
             SENDER NODE
             (Simulated)
                   |
                   v
             FINAL OUTPUT
```

### Workflow Explanation

| Node | Responsibility |
|---|---|
| Planner | Understands the user's goal and generates a research plan. |
| Researcher | Searches DuckDuckGo, filters articles, and selects the top five. |
| Summarizer | Summarizes all selected articles in a single LLM call. |
| Writer | Generates newsletter metadata and constructs Markdown using Python. |
| Critic | Evaluates structure and relevance using a hybrid scoring algorithm. |
| HTML | Converts the newsletter into styled HTML. |
| Sender | Simulates email delivery and displays the final output. |

---

## 🧠 Technical Implementation

### 1. Relevance Scoring

The researcher uses deterministic keyword-based scoring rather than calling an LLM for every article.

The scoring system considers:

- Strong topic keywords.
- General topic keywords.
- Keyword presence in article titles.
- Article publication year.
- Topic-specific relevance.

Articles older than two years are filtered out.

This reduces LLM usage and makes article selection predictable.

### 2. Batched Summarization

Instead of making five separate LLM calls for five articles, the system combines all article snippets into one prompt.

The LLM generates structured summaries containing two factual bullet points per article.

This reduces latency and API consumption.

### 3. Deterministic Markdown Generation

LLMs can sometimes generate malformed JSON or incorrectly formatted Markdown.

To avoid this, the writer generates only four fields:

- SUBJECT
- TITLE
- INTRO
- CLOSING

Python then constructs the complete Markdown newsletter, including article headings, source links, summaries, and closing sections.

### 4. Hybrid Critic

The critic combines deterministic Python checks with LLM-based relevance evaluation.

**Structural evaluation (60%):**
- Subject availability.
- Newsletter title.
- Article sections.
- Clickable source links.
- Closing section.
- Minimum content length.

**Relevance evaluation (40%):**
- Checks whether selected articles match the user's original goal.

The system performs one revision when the score falls below the configured threshold.

### 5. LLM Fallback and Circuit Breaker

Gemini is the primary LLM provider.

When Gemini encounters quota exhaustion, overload, or timeout errors:

1. The error is detected.
2. The Gemini circuit breaker is activated.
3. Further Gemini calls are disabled for the current run.
4. The system switches to Groq.
5. The circuit is reset at the beginning of the next run.

This prevents repeated failed requests and unnecessary API consumption.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Agent Framework | LangGraph |
| LLM Framework | LangChain |
| Primary LLM | Google Gemini |
| Fallback LLM | Groq |
| News Search | DuckDuckGo (`ddgs`) |
| Frontend | Streamlit |
| Workflow State | TypedDict, MemorySaver |
| Caching | In-memory and JSON disk cache |
| Persistence | JSON |
| Configuration | Python dotenv, Streamlit Secrets |
| Deployment | Streamlit Community Cloud |

---

## 📂 Project Structure

```text
newsletter-agent/
│
├── agent/
│   ├── state.py
│   ├── tools.py
│   ├── nodes.py
│   ├── graph.py
│   ├── router.py
│   ├── qa.py
│   ├── factcheck.py
│   ├── story.py
│   ├── security.py
│   ├── cache.py
│   ├── ratelimit.py
│   └── memory.py
│
├── data/
│   ├── preferences.json
│   └── usage.json
│
├── app.py
├── config.py
├── requirements.txt
├── runtime.txt
├── .env
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `app.py` | Streamlit interface, chat handling, and user interactions. |
| `config.py` | LLM configuration, environment variables, API clients, and usage safeguards. |
| `agent/state.py` | Defines the shared AgentState structure. |
| `agent/tools.py` | News search, JSON extraction, HTML generation, and utility functions. |
| `agent/nodes.py` | Implements the seven workflow nodes. |
| `agent/graph.py` | Builds and executes the LangGraph workflow. |
| `agent/router.py` | Classifies user messages into different intents. |
| `agent/qa.py` | Implements source-grounded question answering. |
| `agent/factcheck.py` | Implements cross-source fact-checking. |
| `agent/story.py` | Generates narrative versions of news articles. |
| `agent/security.py` | Implements security and input validation. |
| `agent/cache.py` | Handles response caching. |
| `agent/ratelimit.py` | Manages API usage limits. |
| `agent/memory.py` | Handles preferences and history persistence. |

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Gemini API Key
- Groq API Key

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd newsletter-agent
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

Use the exact environment variable names expected by your `config.py`.

**Important:** Never commit API keys or your `.env` file to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit.

---

## 💰 Free-Tier Optimization

The project implements multiple safeguards to control API usage.

| Configuration | Limit |
|---|---|
| Daily LLM Calls | 18 |
| Daily Newsletter Runs | 4 |
| Session Runs | 5 per hour |
| Cache TTL | 1 hour |
| LLM Call Pacing | Minimum 0.3 seconds |

Identical newsletter requests can return cached results without additional LLM calls during the cache period.

These limits are application-level safeguards, not guarantees of external provider quotas.

---

## 🔐 Security Features

- Prompt-injection detection.
- Input sanitization.
- URL scheme validation.
- API key pattern redaction.
- Maximum input length of 500 characters.
- Concurrency protection.
- Safe error handling.

The system treats user goals as input data rather than trusted instructions and blocks unsafe URL schemes such as `javascript:`, `data:`, and `file:`.

---

## 🐛 Development Challenges and Solutions

Some of the significant issues encountered and resolved during development:

| Challenge | Solution |
|---|---|
| DuckDuckGo rate limiting | Migrated to `ddgs`, added timeout handling and query shortening. |
| Gemini API quota errors | Implemented a circuit breaker and Groq fallback. |
| Groq reasoning models returning empty responses | Increased the token floor and configured low reasoning effort. |
| Invalid JSON from smaller models | Replaced long JSON generation with short key-value outputs. |
| Broken Markdown formatting | Implemented deterministic Markdown assembly using Python. |
| AI bias in unrelated news searches | Added topic detection and topic-aware scoring. |
| Outdated article results | Implemented publication-year filtering. |
| Multiple overlapping agent executions | Added concurrency locks. |
| Streamlit module reload issues | Pinned the deployment runtime to Python 3.12. |

---

## 🎬 Live Demo

**Try the application here:**

🌐 https://newsagentprabhu.streamlit.app/

### Suggested Demo Flow

1. Open the Streamlit application.
2. Select **Today's Top News** and search for a topic.
3. Select **Weekly Newsletter**.
4. Enter a goal such as:

   `Create a weekly newsletter on the latest AI agent news.`

5. Observe the agent execute its multi-step workflow.
6. Enable Human-in-the-Loop mode.
7. Generate another newsletter and demonstrate the approval process.
8. Try the fact-checking, Q&A, story mode, and preferences features.

---

## ⚠️ Current Limitations

- Email sending is currently simulated; real email delivery is not implemented.
- Research quality depends on search results and accessible article content.
- LLM-generated summaries and fact-check results may contain errors.
- Preferences and usage information are stored using JSON persistence.
- Model availability and free-tier quotas depend on external providers.

Always verify important information against original sources.

---

## 🔮 Future Improvements

- Integrate real email delivery using Resend or SendGrid.
- Replace JSON persistence with PostgreSQL or Redis.
- Implement user authentication.
- Add LangSmith tracing and observability.
- Introduce vector-based memory for previous newsletters.
- Improve workflow efficiency by reducing LLM calls.
- Add newsletter scheduling and subscriber management.

---

## 🎤 Project Summary

**AI Newsletter Agent** demonstrates how autonomous AI systems can perform complex, multi-step tasks using agent orchestration, external tools, structured state management, and self-reflection.

The project combines LangGraph workflows, LLM fallback mechanisms, deterministic processing, Human-in-the-Loop approval, and production-oriented safeguards to build a practical AI-powered news assistant.

Rather than relying on a single LLM prompt, the system separates responsibilities into specialized nodes, making the workflow easier to maintain, debug, and extend.

---

**Built with ❤️ using Python, LangGraph, Gemini, Groq, and Streamlit.**
