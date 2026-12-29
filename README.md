# 🧠 DataMind AI

**An agentic GenAI platform for automated data science.** Upload a dataset, explore it, clean it, train and compare models, try predictions, ask a LangGraph agent questions about your data, and chat with PDFs, all in the browser, no code needed.

[![CI](https://github.com/NaveenM7777/DataMindAI/actions/workflows/ci.yml/badge.svg)](https://github.com/NaveenM7777/DataMindAI/actions/workflows/ci.yml)

## 🚀 Live Demo

🔗 https://datamindai-agentic-ai-platform.streamlit.app

---

## 🏗 Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit UI]
    S --> P[Pipeline pages<br/>Preview, EDA, Preprocessing,<br/>Feature Engineering, ML, Prediction]
    S --> A[AI Agent<br/>LangGraph ReAct]
    S --> R[RAG over PDFs]
    API[FastAPI backend<br/>upload, train, predict] --> P

    TEAM[Analyst Team<br/>planner, explorer,<br/>modeler, reporter] --> A
    S --> TEAM
    MCP[MCP server] --> T
    A --> T[Tools: overview, correlations,<br/>leakage check, train, predict, PDF search]
    A --> G[Guardrails<br/>PII masking, human approval,<br/>rate limit]
    R --> H[Hybrid search<br/>BM25 + FAISS + RRF<br/>optional reranker]
    R --> G

    A --> W[LLM gateway<br/>retries, fallback, cache,<br/>usage and cost tracking]
    R --> W
    W --> M[(Groq<br/>gpt-oss-120b -> gpt-oss-20b)]
```

**The agent loop** (`app/agent_graph.py`): `START → agent → approval → tools → agent … → END`. The model picks a tool, a person approves heavy ones, the tool result goes back to the model, and it repeats until it can answer. A checkpointer keeps the conversation per `thread_id`.

---

## 📌 Features

| Area | What it does |
| --- | --- |
| **Data pipeline** | Upload CSV/Excel, preview, summary, EDA charts, preprocessing and feature engineering. Each step builds on the previous one. |
| **AutoML** | Trains up to 14 models (linear, tree, boosting, SVM, KNN…), compares them, picks the best, tunes hyperparameters. |
| **Trust checks** | Detects ID columns and single-feature **data leakage**, compares the model with a **"just guess" baseline**, warns about perfect or useless scores. |
| **Prediction** | Auto-generated input form, probabilities or typical error, test scores, feature importance. |
| **AI Agent** | LangGraph ReAct agent with typed tools, conversation memory, step-by-step transparency, retries and a step limit. |
| **RAG** | PDF Q&A with page citations, hybrid search (BM25 + vectors with Reciprocal Rank Fusion), follow-up query rewriting, optional cross-encoder reranking. |
| **Guardrails** | PII masking (emails, phones, cards, PAN, Aadhaar, IPs), prompt-injection removal from PDFs, human approval before training, rate limiting. |
| **LLM gateway** | Retries with backoff, automatic fallback to a second model, response cache, token/latency/cost tracking. |
| **Evaluation** | Retrieval metrics (Hit@K, Precision, Recall, MRR), LLM-as-a-judge answer scores (faithfulness, relevance, correctness), agent tool-selection test cases. |
| **Analyst Team** | Multi-agent: a planner splits the request, an explorer studies the data, a modeler trains (after your approval), a reporter writes the final report. Each agent only gets the tools it needs. |
| **Persistence** | Save and reload trained models; optional SQLite memory so agent conversations survive restarts and can be resumed. |
| **MCP server** | The same analysis tools exposed over the Model Context Protocol for Claude Desktop or any MCP client. |
| **REST API** | FastAPI backend: `/datasets/upload`, `/datasets/{id}/train`, `/models/{id}/predict`, Swagger at `/docs`. |

---

## 🛠 Tech Stack

Streamlit · FastAPI · Pandas · NumPy · scikit-learn · XGBoost · LightGBM · CatBoost · LangGraph · LangChain · Groq (GPT-OSS 120B / 20B) · Sentence-Transformers · FAISS · PyMuPDF · Plotly · Pytest · Docker · GitHub Actions

---

## 📂 Project Structure

```
DataMindAI
├── app.py                 Streamlit entry point
├── app/
│   ├── data_flow.py       raw -> preprocessing -> feature engineering -> ML
│   ├── ml_pipeline.py     data preparation shared by the app and the API
│   ├── model_trainer.py   model zoo + comparison
│   ├── leakage.py         ID and leakage detection
│   ├── prediction*.py     prediction page + helpers
│   ├── agent_*.py         LangGraph agent, tools, memory, chat page, evaluation
│   ├── agent_team.py      multi-agent analyst team (planner, explorer, modeler, reporter)
│   ├── model_store.py     save / load trained models
│   ├── guardrails.py      PII, prompt injection, rate limiting
│   ├── llm_client.py      single entry point for LLM calls
│   ├── llm_gateway.py     retries, fallback, cache, usage tracking
│   ├── rag_*.py           loader, chunker, BM25, hybrid retriever, rerank, eval
│   └── answer_eval.py     LLM-as-a-judge evaluation
├── backend/               FastAPI app (routers, schemas, services)
├── mcp_server/            MCP server (stdio or streamable HTTP)
├── evals/                 command-line evaluation runners
├── data/                  sample dataset for the MCP server
├── docs/                  RUN_GUIDE.md, INTERVIEW_GUIDE.md
├── config/settings.py     model names, limits
├── tests/                 270+ tests (pytest)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

---

## ⚡ Run Locally

```bash
git clone https://github.com/NaveenM7777/DataMindAI.git
cd DataMindAI
python -m venv venv
venv\Scripts\activate            # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env             # then put your GROQ_API_KEY in .env
streamlit run app.py
```

REST API (optional): `pip install -r requirements-api.txt` then `uvicorn backend.main:app --reload` and open http://127.0.0.1:8000/docs

### 🔌 MCP server (Claude Desktop or any MCP client)

```bash
pip install -r requirements-mcp.txt
python -m mcp_server.server                       # stdio
python -m mcp_server.server --transport streamable-http
```

Put datasets in the `data/` folder. See `docs/RUN_GUIDE.md` for the Claude Desktop configuration.

### 🐳 Run with Docker

```bash
cp .env.example .env             # add your GROQ_API_KEY
docker compose up --build
```

Streamlit app on http://localhost:8501, API docs on http://localhost:8000/docs.

---

## ✅ Tests and Evaluation

```bash
pip install -r requirements-dev.txt
pytest                                           # 270+ tests, no API key needed
python -m evals.run_agent_eval data.csv --target Churn     # agent tool-selection pass rate (real model)
python -m evals.run_rag_eval report.pdf cases.txt          # RAG answer quality (real model)
```

Tests use a scripted fake LLM and fake embeddings, so they run offline and in CI on every push.

---

## 🧭 Design Decisions

- **Shared pipeline code.** The Streamlit page and the FastAPI backend use the same `ml_pipeline.py`, so they can never prepare data differently.
- **Honest ML.** A perfect score is treated as a bug to investigate, not a result: leakage scan, baseline comparison and weak-model warnings are built in.
- **Guardrails in layers.** Rule-based PII masking and injection removal (fast, free, predictable) plus a human approval step for heavy actions. Not perfect, and documented as such.
- **Small gateway, not a framework.** Everything runs on Groq, so a ~200-line gateway gives retries, fallback, caching and cost tracking without a new dependency. For several providers I would use LiteLLM.

## ⚠️ Limitations

- By default conversation memory lives in RAM and resets on restart (set `AGENT_DB_PATH` for SQLite persistence). Saved model files are pickles: only load files you saved yourself.
- PII detection is pattern based: names inside free text are not caught (a NER model such as Presidio would be the next step).
- The free Groq tier has rate limits; the gateway retries and falls back, but heavy use can still hit them.

## 🎯 Future Improvements

- Postgres-backed memory and per-user accounts
- Parallel sub-agents and a report-export (PDF) step
- PDF report export and user authentication
- Vectorless / PageIndex retrieval for very long documents

---

## 👨‍💻 Author

**Naveen Mahasamudram**

LinkedIn: https://www.linkedin.com/in/naveen101022/
GitHub: https://github.com/NaveenM7777

⭐ If you like this project, give it a star on GitHub.
