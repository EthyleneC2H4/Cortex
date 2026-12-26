<div align="center">

# Cortex

**Search local documents and inspect the citations in a generated report.** Five specialist roles share evidence through a research pipeline built on [Hello-Agents](https://github.com/jjyaoao/HelloAgents).

[Try a document](#try-a-document) · [Sample report](docs/examples/sample-research-report.md) · [Setup and evaluation](docs/guide.md) · [简体中文](README.zh-CN.md) · [![CI](https://github.com/EthyleneC2H4/Cortex/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/EthyleneC2H4/Cortex/actions/workflows/ci.yml)

</div>

## Can you trace a claim to its source?

Read the [hybrid retrieval example](docs/examples/sample-research-report.md) first. It records a verification failure. Five cited chunks returned `NOT_FOUND`, so the report lowers confidence and marks the claims for review.

```mermaid
flowchart LR
    D[Local files] --> K[Document index]
    K --> R[Research report]
    R --> C[Citation check]
    C --> S[Source passage]
    C --> U[Unverified claim]
```

The [citation tool](cortex-app/cortex/tools/citation_tool.py) checks indexed evidence. A missing source calls for restoring the index and checking the passage again.

## Try a document

Use Python 3.10+ in a new environment. The default local stores work without Docker. For a CPU-only PyTorch setup, see the [installation guide](docs/guide.md#quick-start).

```bash
git clone https://github.com/EthyleneC2H4/Cortex.git
cd Cortex/cortex-app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
test -e .env || cp .env.example .env
```

Configure `LLM_API_KEY` in `cortex-app/.env` for live research. Prewarming downloads model assets. Research can send document excerpts to the configured provider, so start with the [included sample](cortex-app/knowledge_base/samples/sample-hybrid-retrieval.md).

```bash
python -m cortex.prewarm
python -m cortex.app --ingest knowledge_base/samples/sample-hybrid-retrieval.md
python -m cortex.app --research "Compare hybrid retrieval strategies in RAG" --mode pipeline
```

## Explore the system

| Task | Entry point |
| --- | --- |
| Follow the specialist handoff | [Agent builders](cortex-app/cortex/agents/builders.py) · [Findings](cortex-app/cortex/agents/findings.py) |
| Stream a report over HTTP | [FastAPI and SSE](cortex-app/cortex/api/server.py) · [Frontend](cortex-app/frontend/) |
| Review the scoring setup | [Evaluation datasets](cortex-app/cortex/eval/datasets/) · [Sample scores](docs/examples/sample-eval-report.md) |

[App notes](cortex-app/README.md) · [Limitations and credits](docs/guide.md) · [License](LICENSE)
