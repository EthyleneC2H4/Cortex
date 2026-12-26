<div align="center">

# Cortex

**检索本地文档，沿着引用核对生成报告的证据。** 基于 [Hello-Agents](https://github.com/jjyaoao/HelloAgents)，五个角色在研究流程中共享检索结果。

[从一份文档开始](#从一份文档开始) · [报告示例](docs/examples/sample-research-report.md) · [部署与评测](docs/guide.zh-CN.md) · [English](README.md) · [![CI](https://github.com/EthyleneC2H4/Cortex/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/EthyleneC2H4/Cortex/actions/workflows/ci.yml)

</div>

## 一条结论能追溯到原文吗？

先打开[混合检索报告](docs/examples/sample-research-report.md)。这是一次引用核验失败的样例。五处引用都返回 `NOT_FOUND`，报告据此调低置信度，并标记需要人工复查的内容。

```mermaid
flowchart LR
    D[本地文档] --> K[文档索引]
    K --> R[研究报告]
    R --> C[引用核验]
    C --> S[原文片段]
    C --> U[待验证结论]
```

[引用工具](cortex-app/cortex/tools/citation_tool.py)依赖已建立的索引。若找不到来源，需恢复索引并重新核对相应片段。

## 从一份文档开始

准备 Python 3.10+。默认本地存储无需 Docker。仅使用 CPU 时可参阅[安装说明](docs/guide.zh-CN.md#快速开始)。

```bash
git clone https://github.com/EthyleneC2H4/Cortex.git
cd Cortex/cortex-app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
test -e .env || cp .env.example .env
```

在 `cortex-app/.env` 中配置 `LLM_API_KEY`。预热步骤会下载模型资源。在线研究可能把文档片段发送给所配置的提供商，建议先使用[随附样例](cortex-app/knowledge_base/samples/sample-hybrid-retrieval.md)。

```bash
python -m cortex.prewarm
python -m cortex.app --ingest knowledge_base/samples/sample-hybrid-retrieval.md
python -m cortex.app --research "Compare hybrid retrieval strategies in RAG" --mode pipeline
```

## 阅读源码

| 目标 | 入口 |
| --- | --- |
| 跟踪角色之间的交接 | [角色构建](cortex-app/cortex/agents/builders.py) · [发现记录](cortex-app/cortex/agents/findings.py) |
| 查看流式报告如何返回 | [FastAPI 与 SSE](cortex-app/cortex/api/server.py) · [前端](cortex-app/frontend/) |
| 核对评分口径 | [评测数据](cortex-app/cortex/eval/datasets/) · [评分样例](docs/examples/sample-eval-report.md) |

[应用说明](cortex-app/README.md) · [实现限制与致谢](docs/guide.zh-CN.md) · [许可](LICENSE)
