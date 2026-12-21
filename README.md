# 📰 AI Newsletter Agent

An autonomous LangGraph agent that researches the latest AI agent news, writes a newsletter, critiques and improves itself, and "sends" the result.

## Features
- Multi-step reasoning: **plan → research → summarize → write → critique → send**
- Self-reflection loop: writer iterates if critic score is below threshold
- Tool use: DuckDuckGo search, HTML generator, file writer
- Toggle: **Fully Autonomous** vs **Human-in-the-Loop**
- Streamlit UI with live progress and HTML preview

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt