# Product catalog clerk

A LangChain agent that searches a hardware catalog, asks when the match is unclear, and keeps a shortlist across turns.

Python 3.11. The pinned agent libraries are `langchain==1.0.4` and `langgraph==1.0.3`.

## Setup

From this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and set `GOOGLE_API_KEY`. A free key is at https://aistudio.google.com/apikey. The default model is `google_genai:gemini-3.5-flash`. Do not commit `.env`.

## Run the clerk

```powershell
.\.venv\Scripts\python.exe chat.py
```

Type a request. Type `quit` to stop. The shortlist lives in memory for that process. Starting the program again clears it.

Each thing you type usually waits on Gemini twice: once to choose a tool, then again to write the reply. The catalog lookup itself is local.

## Checks you can run without an API key

CatalogService, read only. One check is expected to fail: `search("hex bolt", category="Plumbing")` still returns fasteners. Exit code 1 is that failure.

```powershell
.\.venv\Scripts\python.exe scripts\verify_catalog.py
```

The 20 fixed queries, before and after the weight change. Writes `eval_results/before.json` and `eval_results/after.json`.

```powershell
.\.venv\Scripts\python.exe eval_search.py
```

The extra weight and threshold comparisons. Writes `eval_results/scoring_comparison.json`.

```powershell
.\.venv\Scripts\python.exe scripts\compare_scoring.py
```

Tool and shortlist checks, still without Gemini:

```powershell
.\.venv\Scripts\python.exe scripts\try_tools.py
.\.venv\Scripts\python.exe scripts\try_shortlist.py
.\.venv\Scripts\python.exe scripts\try_agent.py
```

## What to try in the chat

Ambiguous search. Type `hex bolt`. The clerk should list several bolts and wait. Then name the one you want.

Shortlist across turns. Add a quantity, add more of the same product in a later message, then ask to see the list. The quantities should be one row, not two.

A bad request. Ask to add a product id that is not in the catalog, such as `P-9999`, or a quantity such as `-1`. The clerk should repeat the tool's refusal.

One category. Ask for `power tools`. The clerk loads that category only.

Two products in one message. After both have shown up in a search or a category list, ask to add a quantity of each. The list keeps both rows.
