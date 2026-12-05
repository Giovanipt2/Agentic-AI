# Agentic AI with local LLMs — from a hand-written ReAct loop to LangGraph and MCP

Six notebooks that build LLM agents step by step — tool calling, retrieval-augmented generation with RAGAS evaluation, multi-agent systems and stateful graphs with human approval — running entirely on a laptop with Ollama (`qwen2.5:3b`), applied to my own research paper.

*Coursework — module 2IAiasd 9.7 "Agentic AI", IMT Mines Alès, October–November 2026.*

## Highlights

- **ReAct agent from scratch**: a reusable reason → act → observe loop with tool-error handling and a step limit, then a 5-tool personal-finance agent that answered its 6 test queries correctly (normal, multi-step, invalid-input and no-tool cases).
- **RAG over a 12-page research paper** (ChromaDB, `nomic-embed-text`): recursive vs semantic chunking, hybrid BM25 + vector search, and a fixed similarity metric — Chroma returns squared L2 distances, so cosine = 1 − d/2. Smaller chunks raise the average top-1 cosine similarity from 0.570 to 0.606.
- **Classic vs agentic RAG evaluated with RAGAS**: the agentic version scores higher on faithfulness (0.556 vs 0.250), answer relevancy (0.532 vs 0.455) and context precision (0.773 vs 0.375). The per-question failure analysis shows that part of this gain comes from a prompt asymmetry (the classic chain may answer "I don't know") rather than from better retrieval.
- **Agentic patterns and CrewAI**: reflection with a structured critic and code-based checks, Plan-and-Execute, Tree of Thoughts, and a researcher → writer → reviewer crew. I traced one hallucinated figure (86.08% instead of the paper's 84.55%) back to a garbled PDF table.
- **LangGraph + MCP**: a conditional router, a ReAct agent as a graph, human-in-the-loop approval (approve / edit / reject) with checkpointed threads, and an MCP server (FastMCP) exposing the paper index to any MCP host.

## Contents

| # | Notebook | Topic | Key methods / libraries |
|---|----------|-------|-------------------------|
| TD1 | [01-react-agents/td1_llm_basics.ipynb](01-react-agents/td1_llm_basics.ipynb) | Working with a local LLM | `invoke` / `stream` / `batch`, few-shot prompts, Pydantic structured output, `@tool`, mini ReAct loop — LangChain, Ollama |
| TP1 | [01-react-agents/tp1_react_agent.ipynb](01-react-agents/tp1_react_agent.ipynb) | ReAct agent from scratch | Tool dispatch, error handling, step limit, domain agent design and evaluation |
| TP2.1 | [02-rag/tp2_part1_indexing.ipynb](02-rag/tp2_part1_indexing.ipynb) | Indexing a PDF for semantic search | `PyPDFLoader`, recursive vs semantic chunking, ChromaDB, metadata filters, PCA / UMAP |
| TP2.2 | [02-rag/tp2_part2_agentic_rag_ragas.ipynb](02-rag/tp2_part2_agentic_rag_ragas.ipynb) | Answering and evaluating | LCEL RAG chain, BM25 + vector ensemble, retrieval as a tool, RAGAS |
| TP3 | [03-crewai-multi-agent/tp3_crewai.ipynb](03-crewai-multi-agent/tp3_crewai.ipynb) | Agentic patterns and multi-agent systems | Reflection, Plan-and-Execute, Tree of Thoughts, CrewAI agents / tasks / crews |
| TP4 | [04-langgraph-mcp/tp4_langgraph.ipynb](04-langgraph-mcp/tp4_langgraph.ipynb) | Stateful agents and tool protocols | LangGraph `StateGraph`, `ToolNode`, `interrupt()` / `Command`, checkpointer, LangSmith, MCP |

The document used from TP2 onwards is my first-author paper *How Well Do Small Language Models Understand the Brazilian Educational Context? An Evaluation on ENEM, FUVEST and Unicamp* ([data/paper.pdf](data/paper.pdf)).

## Activities

### TD1 — Working with LLMs in practice
**Problem.** Learn the LangChain interface to a local model and the building blocks of an agent.
**Approach.** Chat calls, system prompts and few-shot examples, a code-review prompt template with an explicit output contract, Pydantic schemas for sentiment, code review and entity extraction, custom tools and a first hand-written ReAct loop.
**Result.** Structured output always respects the schema but not the content: the extractor misses *Tesla* and *SpaceX* as organisations and reports 100% confidence for every entity. The naive ReAct loop needs 9 steps for `(3 + 5) * 12` and stops one operation early on a three-step calculation. These failures motivate TP1.

### TP1 — A ReAct agent from scratch
**Problem.** Turn the loop into a reusable agent that solves multi-step tasks autonomously.
**Approach.** `react_agent(query, tools, system_prompt, max_steps)` with tool errors returned to the model as `ToolMessage`s, mixed-category tools with edge-case validation, and a *Smart Personal Finance Assistant* (50/30/20 budget, emergency fund, rate conversion, compound interest, inflation).
**Result.** The finance agent answered its 6 test queries correctly, e.g. 2,000 € at 12%/year for 6 months → 2,123.04 €, and it refused a −500 € income before calling any tool. The trace analysis documents the typical failure of a 3B model: speculative parallel calls with placeholder arguments for dependent steps.

### TP2 — Retrieval-Augmented Generation
**Problem.** Make the paper searchable by meaning, answer questions from it, and measure the quality of the answers.
**Approach.** 84 recursive chunks (500 characters) vs 34 semantic chunks, persisted in ChromaDB; side-by-side retrieval; hybrid BM25 + vector retrieval with Reciprocal Rank Fusion; agentic RAG where `retrieve` is a tool; RAGAS faithfulness, answer relevancy and context precision on 6 questions, judged by the same local model.

| Chunking (average top-1 cosine similarity, 4 queries) | Score |
|---|---|
| Recursive, 500 characters | 0.570 |
| Semantic (85th percentile breakpoint) | 0.556 |
| Recursive, 300 characters | 0.606 |

![Classic vs agentic RAG on RAGAS metrics](figures/ragas_comparison.png)

**Result.** The agentic RAG wins on the three averages, but the failure-case study shows how fragile these numbers are. On *"Which models were evaluated?"* the classic chain correctly answers "I don't know" (the model names only appear in tables that the PDF loader turned into noise) and gets 0 on every metric, while the agent invents a list of model categories and scores 0.67 faithfulness. Proposed fixes: the same refusal rule for both pipelines, scoring the agent on the chunks it actually read, and reference answers.

![Embedding space of the recursive chunks](figures/embedding_space.png)

### TP3 — Agentic patterns and multi-agent systems (CrewAI)
**Problem.** Go beyond ReAct with reflection, planning and collaborating agents.
**Approach.** A generate → critique → revise loop, then a structured critic (score + issues) whose stopping rule and word / emoji limits are enforced by code; Plan-and-Execute; Tree of Thoughts with structured scoring; a CrewAI researcher (with a search tool over the paper index) → writer → fact-checking reviewer, and an experiment on the effect of the writer's backstory.
**Result.** The three-agent crew used 21 LLM requests and about 30k tokens. The researcher reported 86.08% accuracy for Qwen3.5-4B, a value that does not exist in the paper (84.55%): it was read from a heatmap whose numbers the PDF extraction glued together. The reviewer then approved the summary unchanged. Format contracts (`expected_output`, backstory) were followed; truthfulness was not. The generated summaries are in [03-crewai-multi-agent/outputs/](03-crewai-multi-agent/outputs/).

### TP4 — LangGraph, human-in-the-loop and MCP
**Problem.** Take back explicit control of the agent's flow and gate irreversible actions.
**Approach.** A `StateGraph` router (report / general / off-topic) with few-shot classification, the ReAct loop rebuilt with `ToolNode` and `tools_condition`, an email tool that pauses the graph with `interrupt()` and resumes with approve / edit / reject, `MemorySaver` threads, LangSmith run metadata and `@traceable` spans, and an MCP server ([paper_mcp_server.py](04-langgraph-mcp/paper_mcp_server.py)) with `search_paper`, `word_count`, `list_pages` and a resource, consumed through `langchain-mcp-adapters`.
**Result.** The off-topic branch fixed the misrouting of the first router. The email was sent only after human approval, and the thread kept its history across calls. The agent discovered the new MCP tool and called it without any code change. LangSmith tracing was off in the saved run (no API key).

![LangGraph router with an off-topic branch](figures/langgraph_router.png)

## Tech stack

Python 3.12 · LangChain · LangGraph · CrewAI · Ollama (`qwen2.5:3b`, `nomic-embed-text`) · ChromaDB · rank-bm25 · RAGAS · MCP (FastMCP, `langchain-mcp-adapters`) · LangSmith · Pydantic · pandas · scikit-learn · UMAP · Matplotlib · Jupyter · uv

## Installation and usage

Requirements: [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) running locally (about 2.2 GB for the two models, no API key).

```bash
uv sync                                              # Python 3.12 environment from uv.lock
ollama pull qwen2.5:3b && ollama pull nomic-embed-text
uv run jupyter lab
```

Run [02-rag/tp2_part1_indexing.ipynb](02-rag/tp2_part1_indexing.ipynb) first: it builds the vector index in `data/chroma_db/` (gitignored), which TP2 Part 2, TP3 and TP4 reload. LLM outputs vary slightly between runs and machines, so the written analyses refer to the outputs stored in the notebooks.

## Repository structure

```
├── 01-react-agents/          # TD1 (LLM basics) and TP1 (ReAct agent from scratch)
├── 02-rag/                   # TP2: indexing (part 1), agentic RAG + RAGAS (part 2)
├── 03-crewai-multi-agent/    # TP3: reflection, planning, CrewAI
│   └── outputs/              #   summaries written by the crews
├── 04-langgraph-mcp/         # TP4: LangGraph, human-in-the-loop, LangSmith, MCP server
├── data/
│   └── paper.pdf             # document indexed by the RAG (chroma_db/ is generated here)
├── figures/                  # figures used in this README
├── pyproject.toml            # dependencies (uv)
└── uv.lock
```

## Author and acknowledgements

**Giovani Mambrim Leme** — coursework for the module 2IAiasd 9.7 *Agentic AI* at IMT Mines Alès. The notebook skeletons and exercise statements were provided by the course; the exercise solutions, experiments and analyses are my own work.

The indexed paper is joint work with Matheus Ferracciú Scatolin, Anderson Luis Bento Soares, Leonardo Nascimento Ferreira, Ruben Interian and Zanoni Dias (Institute of Computing, University of Campinas).
