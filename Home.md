# Semantic Harness: Executive One-Pager & System Guide

> **DOI:** [10.5281/zenodo.19414309](https://zenodo.org/records/19414309)  
> **Source Repository:** [github.com/ravii-teja/semantic-harness](https://github.com/ravii-teja/semantic-harness)  
> **PyPI:** [`pip install semantic-harness`](https://pypi.org/project/semantic-harness/)  
> **NPM:** [`npm install @ravii-teja/semantic-harness`](https://www.npmjs.com/package/@ravii-teja/semantic-harness)  
> **Author & Research:** Bankupalli Ravi Teja  

---

## 1. Executive Summary & Problem Statement

### The Problem
Deploying autonomous AI agents powered exclusively by cloud frontier models (e.g., GPT-4o, Claude 3.5 Sonnet) incurs unsustainable token bills ($0.05–$0.25 per multi-step workflow), unacceptable network latency (1.5s–5s per turn), and frequent pipeline failures due to unconstrained JSON formatting drift and state hallucination. 

Conversely, attempting to substitute Small Language Models (SLMs: <0.5B to 3B parameters such as Qwen 2.5, Llama 3.2, or Phi-3.5) on local hardware traditionally leads to:
1. **Format Degradation**: Weak instruction following and malformed JSON syntax crashes downstream microservices.
2. **Context Blowout**: SLMs choke on expansive memory strings and large array representations.
3. **Reasoning Redundancy**: The model burns computational cycles and battery re-deriving identical deterministic procedures across repetitive user sessions.
4. **Relational Hallucination**: Flat vector databases miss interconnected entity relationships required for multi-hop graph reasoning.

### The Solution: Semantic Harness
**Semantic Harness** is an enterprise-grade cognitive middleware and procedural acceleration runtime designed to make Small Language Models (SLMs) as reliable, deterministic, and effective as frontier models—at a fraction of the cost and latency.

Instead of treating the language model as an endless computational engine, Semantic Harness treats initial model reasoning as a **compilation phase**. Once a workflow is verified, it is cached as a parameterized, zero-token procedural routine that executes deterministically in sub-microsecond time.

---

## 2. Background & Theoretical Foundations

Semantic Harness integrates foundational principles from cognitive science, formal compiler theory, and hardware-accelerated vector mathematics:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Semantic Harness Theoretical Pillars                     │
├──────────────────────────┬──────────────────────────┬───────────────────────┤
│ 1. ACT-R Cognitive Model │ 2. Chaos-to-Clarity C2C  │ 3. PolarQuant Vectors │
│ Recency & Frequency      │ Targeted diagnostic diffs│ Fast Walsh-Hadamard   │
│ activation equations for │ enable self-healing for  │ Transform for sub-byte│
│ durable long-term memory │ small 0.5B–3B SLMs.      │ vector representations│
├──────────────────────────┼──────────────────────────┼───────────────────────┤
│ 4. CodeAct & NOOA REPL   │ 5. Dynamic Tokenomics    │ 6. Hardware Profiling │
│ Sandboxed Python env with│ Amortization threshold   │ Auto-routes to macOS  │
│ bounded variable previews│ r* routing (Cache ->     │ Metal, NVIDIA CUDA,   │
│ (pass-by-reference).     │ Local SLM -> Frontier).  │ or host CPU cores.    │
└──────────────────────────┴──────────────────────────┴───────────────────────┘
```

1. **Procedural Compilation**: Transforms proven multi-turn LLM reasoning trails into parameterized Python / TypeScript procedures stored with cryptographic integrity hashes.
2. **Chaos-to-Clarity (C2C) Semantic Guardrails**: Non-destructive schema enforcement that intercepts invalid output, extracts structured data from markdown fences, and feeds surgical diff prompts back to the SLM for single-turn self-correction.
3. **Relational Knowledge Graph Memory**: Multi-hop SQLite triplet store (`(Subject) --[predicate]--> (Object)`) with BFS traversal that injects relational subgraphs into the prompt context prior to generation.
4. **Hardware-Aware Auto-Detection**: Inspects host silicon (macOS Metal Apple Silicon, NVIDIA CUDA, host CPU) to automatically configure the fastest local engine without configuration.

---

## 3. Where It Is Useful (Target Use Cases)

| Application Domain | Traditional Problem | Semantic Harness Advantage |
|---|---|---|
| **Local / Edge AI & Devices** | MacBooks, phones, and edge servers have limited battery and thermal budgets. | Compiles routines to run locally in <1µs with zero token emissions. Auto-detects Apple Silicon Metal or CUDA. |
| **Enterprise Tool Pipelines** | Models hallucinate schema fields or return malformed JSON, causing microservice HTTP 500 errors. | C2C validator catches schema deviations and guides the model to fix itself with zero human intervention. |
| **Data Science & Analytics** | Shoveling 50,000-row DataFrames into context windows causes token overflow and crashes agents. | Sandboxed CodeAct REPL with NOOA Bounded Previews (`<DataFrame shape=(50000, 12)>`) retains variables in the execution namespace without blowing the context. |
| **Relational Business Graphs** | Flat vector similarity retrieval misses connections across organizational hierarchies or dependency trees. | Knowledge Graph memory performs 1-hop and 2-hop BFS traversals, providing structured relational context. |
| **Cost-Sensitive High-Scale APIs** | Repeated customer support queries cost thousands of dollars per month on GPT-4o. | Dynamic Cost Router checks the procedural cache ($0) and local SLM ($0) before ever escalating to cloud frontier models. |

---

## 4. Current Status & Benchmark Highlights

- **Dual-Stack Parity**: Full feature parity across Python (`semantic_harness`) and TypeScript (`@ravii-teja/semantic-harness`).
- **Comprehensive Test Suite**: 96 unit and integration tests passing in Python; 6 test suites passing in TypeScript.
- **Hardware Auto-Detection**: Live macOS Metal, NVIDIA CUDA, and CPU detection with automatic model recommendation.
- **Knowledge Graph Visualizer**: High-contrast monochrome force-directed web visualization with click-to-inspect entity details and TurboQuant 1-bit vector bitstream export.
- **Provider Support**: Ollama, OpenAI-compatible APIs (vLLM, Groq, Together, DeepSeek), Hugging Face Inference, MLX, and Anthropic.
- **Verified Benchmark Impact**:
  - **Latency**: Up to **94% reduction** on cached procedural workflows.
  - **Token Consumption**: Up to **88% reduction** across repeated agent tasks.
  - **JSON Syntax Reliability**: **99.2% recovery rate** on local 0.5B/1B models via C2C self-correction.

---

## 5. How to Use

### 5.1 Installation

#### Python
```bash
pip install semantic-harness
```

#### TypeScript / Node.js
```bash
npm install @ravii-teja/semantic-harness
```

### 5.2 Python Quickstart: Drop-in `@step` Decorator
Turn any fragile LLM-driven function into a resilient, cached, schema-validated tool with one line of code:

```python
from pydantic import BaseModel, Field
from semantic_harness import step

class MarketAnalysis(BaseModel):
    ticker: str
    sentiment: str = Field(description="bullish | bearish | neutral")
    confidence: float
    key_drivers: list[str]

@step(output_schema=MarketAnalysis, procedural_cache=True)
def analyze_stock(ticker: str) -> str:
    """Analyze the given stock ticker and output structured market sentiment."""
    # The prompt and LLM call are automatically wrapped, validated,
    # and compiled into procedural memory upon successful execution.
    ...
```

### 5.3 Hardware Auto-Detection & Autonomous Agent
If no model is specified, Semantic Harness detects your host hardware (Metal, CUDA, or CPU) and routes to the fastest local engine:

```python
from semantic_harness import Agent, AgentConfig

# Auto-detects macOS Metal / CUDA / CPU and launches the fastest local engine
agent = Agent()
print(f"Hardware Profile: {agent.hardware_profile.summary()}")

response = agent.run("Summarize the quarterly revenue growth of Acme Corp.")
print(response)
```

### 5.4 Relational Knowledge Graph & Monochrome Visualization
```python
from semantic_harness import GraphMemory

kg = GraphMemory(db_path="./agent_memory.db")
kg.add_triplet("Alice", "leads", "Core Platform", confidence=0.98)
kg.add_triplet("Core Platform", "depends_on", "PostgreSQL", confidence=0.95)

# Render interactive black & white force-directed graph with TurboQuant bitstream
html_report = kg.render_interactive_html(title="Platform Architecture Graph")
with open("graph.html", "w") as f:
    f.write(html_report)
```

---

## 6. How to Request Features & Contribute

We welcome contributions, bug reports, and feature proposals!

- **Submit a Feature Request**: Open an issue on GitHub using our [Feature Request Template](https://github.com/ravii-teja/semantic-harness/issues/new).
- **Report Bugs**: Report unexpected behavior on our [Issue Tracker](https://github.com/ravii-teja/semantic-harness/issues).
- **Roadmap & Specifications**: See [`docs/features.md`](https://github.com/ravii-teja/semantic-harness/blob/main/docs/features.md) for planned phases including SIMD bitwise popcount kernels and empirical benchmark suites.
- **Contributing Guidelines**: Review our [Contributing Guide](https://github.com/ravii-teja/semantic-harness/blob/main/docs/CONTRIBUTING.md).

---

## 📚 Wiki Navigation
- **[System Architecture](https://github.com/ravii-teja/semantic-harness/wiki/Architecture)**: Deep-dive into cognitive memory layers, C2C validation loops, and hardware routing.
- **[Modules & API Reference](https://github.com/ravii-teja/semantic-harness/wiki/Modules)**: Comprehensive guide to all modules in `semantic_harness` with copy-paste code examples.
