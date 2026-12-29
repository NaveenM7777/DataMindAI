# DataMind AI: Interview Guide

## 30-second pitch
"DataMind AI is a no-code data science platform I built end to end. A user uploads a dataset, explores and cleans it, and trains and compares up to 14 models. On top of that I added GenAI: a LangGraph agent and a multi-agent analyst team that inspect the data and train models with human approval, and a RAG module for PDFs with hybrid search. I added guardrails, an LLM gateway with fallback, a FastAPI backend, an MCP server, 270+ tests, Docker and CI."

## Course topic -> where it lives in the project
| Topic | In the project |
| --- | --- |
| LangChain | Chat model wrapper, structured tools, callbacks, `with_retry`, `with_fallbacks` |
| LangGraph | `agent_graph.py`: StateGraph, ToolNode, `tools_condition`, checkpointer, `thread_id`, interrupt for approval |
| RAG | `rag_*.py`: chunking, embeddings, FAISS, conversational query rewriting |
| Advanced RAG | BM25 + vector + Reciprocal Rank Fusion, reranker, metadata (pages), Hit@K / MRR evaluation |
| MCP | `mcp_server/server.py`: the same tools served over MCP (stdio / streamable HTTP), with path and PII safeguards |
| Multi-agent / deep agents | `agent_team.py`: planner, explorer, modeler, reporter as a LangGraph graph; sub-agents with least-privilege tools; human approval before modeling |
| Guardrails | `guardrails.py`: PII masking, injection removal, approval, rate limit |
| LLM evaluation | `answer_eval.py` (LLM-as-a-judge), `agent_eval.py`, retrieval metrics, `evals/` runners |
| LLM gateways | `llm_gateway.py`: retries, fallback, cache, cost tracking |
| Backend | FastAPI app with Pydantic schemas, status codes, Swagger |
| Deployment | Streamlit Cloud, Dockerfile, docker-compose, GitHub Actions CI |

## Questions you should be able to answer
1. **What framework is the backend?** Streamlit for the UI and FastAPI for the REST API; both call the same ML pipeline module.
2. **Why LangGraph and not a simple chain?** The agent needs a loop (model -> tool -> model), state, memory and a pause for approval. A graph gives all of that explicitly.
3. **What does `bind_tools` do and what runs the tool?** `bind_tools` only tells the model which tools exist. `ToolNode` executes the calls the model requests.
4. **How does memory work?** A checkpointer saves the graph state per `thread_id`; same thread id = same conversation. It is in memory, so it resets on restart (SQLite/Postgres would persist it).
5. **How does human-in-the-loop work?** An approval node calls `interrupt()`, the state is checkpointed, the UI shows Approve/Reject, and `Command(resume=...)` continues the run.
6. **Why hybrid search?** Vectors capture meaning, BM25 captures exact terms (codes, names). Reciprocal Rank Fusion merges both rankings. I measured the difference with Hit@K and MRR.
7. **How do you evaluate RAG?** Retrieval: Hit@K, Precision@K, Recall@K, MRR. Answers: an LLM judge scores faithfulness, relevance and correctness. Judges can be wrong, so scores are signals.
8. **How did you handle data leakage?** My first model scored 100%. A perfect score is a red flag, so I scanned for it: a Customer ID column sorted by gender was leaking the target. IDs are now excluded by default and a single-feature scan warns about leaks.
9. **How do you know a model is actually good?** Compare with a baseline (always guess the majority class, or the mean). My gender model was only ~5 points better than guessing, and the app says so.
10. **How do you protect privacy?** PII is detected and masked before text reaches the LLM, personal columns are hidden from the agent, and PDF text is cleaned of hidden instructions.
11. **What is prompt injection and how do you handle it?** Text inside a document that tries to give the model orders. I strip such sentences, tell the model that tool output is data, and require approval for heavy actions. It is layered defence, not a guarantee.
12. **What happens when Groq rate-limits you?** The gateway retries with exponential backoff, then falls back to gpt-oss-20b; a per-session rate limiter protects the quota.
13. **How does your multi-agent team work?** A planner LLM returns a JSON plan (validated: only known agents, max 4 steps). A router sends each step to the explorer or modeler sub-agent, each a small LangGraph agent with only its own tools. The modeler step pauses for approval. A reporter writes the report from the findings only.
14. **Why give each agent fewer tools?** Least privilege: the explorer physically cannot call the training tool (a test proves it), so a confused or manipulated model has a smaller blast radius.
15. **What is MCP and why did you add a server?** MCP is a standard protocol for connecting AI apps to tools. Instead of writing a custom integration per app, my analysis tools are exposed once and any MCP client (Claude Desktop, IDEs, other agents) can use them. Dataset access is limited to one folder.
16. **How is persistence done and is it safe?** Models are saved with joblib; the file also stores the test data for the score cards. Pickles can execute code when loaded, so models are only loaded from the server's own folder, never from uploads. Agent memory uses a SQLite checkpointer so a conversation can be resumed by thread id.
17. **What would you improve?** A NER-based PII detector, Postgres memory with user accounts, parallel sub-agents, PDF report export.

## Be honest about
- The agent's memory and trained models are in memory only.
- PII detection is rule-based and misses names in free text.
- Tests use fake LLMs; the evaluation scripts are how I check real-model behaviour.
