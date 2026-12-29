# DataMind AI: How to Run Everything

## 0. What you need
- Python 3.11, Git
- A free Groq API key (https://console.groq.com)
- Windows PowerShell commands are shown; on Mac/Linux use `source venv/bin/activate` and `cp`.

## 1. First-time setup
```powershell
cd D:\PROJECTAI\DATAMINDAI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-api.txt -r requirements-agent.txt -r requirements-mcp.txt -r requirements-dev.txt
copy .env.example .env
```
Open `.env` and set `GROQ_API_KEY=...`. If PowerShell blocks the activate script:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`

## 2. Run the tests (no API key needed)
```powershell
pytest
```
Expected: about 274 passed (the first run is slower).

## 3. Run the app
```powershell
streamlit run app.py
```
Open http://localhost:8501.

### Demo walkthrough (about 6 minutes)
1. **Upload** `data/sample_customers.csv` (or your own file).
2. **Preview / Summary / EDA**: look at the data and charts.
3. **Preprocessing** then **Feature Engineering**: apply a step; later pages use your changes.
4. **Machine Learning**: pick a target (try `Churn`), leave ID-like columns out, click Train Models. Read the leakage and baseline warnings.
5. **Prediction**: change values and click Predict. Click "Calculate feature importance". Open "Save and reuse models" and save the model.
6. **AI Agent**: ask "Give me an overview", "Check leakage for Churn", then "Train a quick model for Churn" (approve the card). Open "How the agent got this answer" and the usage panel.
7. **Analyst Team**: "Analyse this dataset and tell me whether Churn can be predicted reliably." Approve the modeling step and read the final report.
8. **RAG (PDF)**: upload a PDF, ask questions, try the three search modes, then run "Evaluate retrieval" and "Evaluate answer quality".

## 4. Optional settings (in `.env`)
| Setting | Effect |
| --- | --- |
| `AGENT_DB_PATH=agent_memory.db` | Agent conversations are saved to SQLite. Note the conversation id shown on the Agent page; after a restart use "Resume a saved conversation". |
| `MODEL_DIR=saved_models` | Folder used by "Save model on the server". |
| `LLM_MODEL`, `LLM_FALLBACK_MODELS` | Main and fallback Groq models. |

## 5. REST API
```powershell
uvicorn backend.main:app --reload
```
Open http://127.0.0.1:8000/docs. Try in order: `POST /datasets/upload` -> `POST /datasets/{id}/train` (body `{"target": "Churn"}`) -> `GET /models/{id}` -> `POST /models/{id}/predict`.

## 6. MCP server
Quick check from a terminal (the server waits for a client, press Ctrl+C to stop):
```powershell
python -m mcp_server.server
```
### Use it in Claude Desktop
Edit `%APPDATA%\Claude\claude_desktop_config.json` and add (adjust the paths):
```json
{
  "mcpServers": {
    "datamind": {
      "command": "D:\\PROJECTAI\\DATAMINDAI\\venv\\Scripts\\python.exe",
      "args": ["-m", "mcp_server.server"],
      "env": {
        "PYTHONPATH": "D:\\PROJECTAI\\DATAMINDAI",
        "DATAMIND_DATA_DIR": "D:\\PROJECTAI\\DATAMINDAI\\data"
      }
    }
  }
}
```
Restart Claude Desktop, then ask: "Load sample_customers.csv and check whether Churn has data leakage."
Only `.csv` / `.xlsx` files inside `DATAMIND_DATA_DIR` can be opened.

## 7. Evaluation scripts (use the real model)
```powershell
python -m evals.run_agent_eval data\sample_customers.csv --target Churn
python -m evals.run_rag_eval yourfile.pdf cases.txt
```
`cases.txt` lines look like: `What is the refund period? | 4 | 14 days`

## 8. Docker
```powershell
docker compose up --build
```
App: http://localhost:8501, API docs: http://localhost:8000/docs (needs Docker Desktop and your `.env`).

## 9. Deploy on Streamlit Community Cloud
1. Push to GitHub (never commit `.env`).
2. `requirements.txt` must also contain: `langgraph`, `langchain-core`, `langchain-groq`, `langgraph-checkpoint-sqlite`.
3. In the app's Settings -> Secrets add: `GROQ_API_KEY = "your key"`.
4. Reboot the app. Saved models and SQLite files disappear when Streamlit Cloud restarts the app.

## 10. Troubleshooting
| Problem | Fix |
| --- | --- |
| `GROQ_API_KEY not found` | Create `.env` from `.env.example` and add the key (or add the secret on Streamlit Cloud). |
| "Groq rate limit was reached" | Wait a minute. The gateway already retries and falls back to the second model. |
| `ModuleNotFoundError: langgraph` | `pip install -r requirements-agent.txt` (and add the lines to `requirements.txt` for deployment). |
| Streamlit says the port is busy | `streamlit run app.py --server.port 8502` |
| `cleanup.ps1 ... not digitally signed` | `powershell -ExecutionPolicy Bypass -File .\cleanup.ps1` |
| Pytest is slow | Normal on the first run: model-training tests take a minute on a laptop. |
| MCP server not visible in Claude Desktop | Check the JSON paths, restart Claude Desktop fully, read its MCP log. |
