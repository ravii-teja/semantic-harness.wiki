# Architecture Deep Dive: Semantic Harness

> **DOI:** [10.5281/zenodo.19414309](https://zenodo.org/records/19414309)  
> **Source Repository:** [github.com/ravii-teja/semantic-harness](https://github.com/ravii-teja/semantic-harness)  

---

## 1. High-Level Architectural Topology

Semantic Harness is structured as a modular cognitive middleware stack that wraps language models, execution sandboxes, and tiered memory stores. The overall control flow operates as follows:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                             Your Agent Loop                                 │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ User Intent / Query
                                       ▼
                        ┌─────────────────────────────┐
                        │   Procedural Memory Cache   │ ──(Cache Hit: Skip LLM!)──┐
                        └──────────────┬──────────────┘                           │
                                       │ (Miss)                                   │
                                       ▼                                          │
                        ┌─────────────────────────────┐                           │
                        │    Knowledge Graph Memory   │ ──(Multi-hop Traversal)   │
                        │   (Entity-Relation Subgraph)│                           │
                        └──────────────┬──────────────┘                           │
                                       ▼                                          │
                        ┌─────────────────────────────┐                           │
                        │     Context Token Budget    │                           │
                        │  & ACT-R LTM Memory Storage │ ──(PolarQuant Compressed) │
                        └──────────────┬──────────────┘                           │
                                       │ Token-Budgeted Prompt                    │
                                       ▼                                          │
                        ┌─────────────────────────────┐                           │
                        │    Hardware Engine Router   │ ──(Metal / CUDA / CPU)    │
                        │    & Tokenomics Router      │ ──(Local SLM vs Frontier) │
                        └──────────────┬──────────────┘                           │
                                       ▼                                          │
                        ┌─────────────────────────────┐                           │
                        │   CodeAct REPL Execution    │                           │
                        │   (with Bounded Previews)   │                           │
                        └──────────────┬──────────────┘                           │
                                       │ Raw Generation                           │
                                       ▼                                          │
                        ┌─────────────────────────────┐                           │
                        │   C2C Semantic Validator    │ ──(Invalid: Self-Correct) │
                        └──────────────┬──────────────┘                           │
                                       │ (Valid)                                  │
                                       ▼                                          │
                                Verified Output ◄─────────────────────────────────┘
```

---

## 2. Core Architectural Subsystems

### 2.1 Procedural Memory & Routine Compilation
- **Mechanism**: The harness observes successful multi-turn reasoning traces executed by language models. When a workflow succeeds, its AST (Abstract Syntax Tree), arguments, and tool sequences are compiled into a deterministic procedure indexed by intent embedding and argument schema.
- **Economic Value**: Subsequent invocations matching the intent bypass the LLM entirely, eliminating token costs and reducing execution latency from several seconds to under 1 microsecond.

### 2.2 Relational Knowledge Graph Memory (`GraphMemory`)
- **Structure**: An embedded SQLite property graph storing entities and directed relations as `(Subject, Predicate, Object)` triplets with associated timestamps and confidence ratings.
- **Multi-Hop Traversal**: Prior to model generation, root entities mentioned in the prompt are expanded via breadth-first search (BFS) up to $k=2$ hops. The connected subgraph is synthesized into compact markdown context injected into the prompt prefix, providing explicit relational grounding.

### 2.3 Chaos-to-Clarity (C2C) Semantic Guardrails
- **Self-Healing Loop**:
  1. The LLM produces raw text containing structured payloads (JSON or Python scripts).
  2. `extract_json()` handles markdown fences, unescaped quotes, and embedded commentary.
  3. Pydantic schema validation validates the structure against expected type constraints.
  4. If validation fails, `C2CValidator` creates a surgical diff detailing missing fields, expected types, and constraints, which is fed back to the model as an actionable retry prompt.

```
       [LLM Output]
            │
            ▼
    [extract_json()] ──(Fences, Cleaners)
            │
            ▼
   [Pydantic Validate]
     │             │
  (Pass)        (Fail)
     │             │
     ▼             ▼
[Return Value] [Diagnostic Diff] ──> [Self-Correction Prompt] ──> [LLM Retry]
```

### 2.4 Hardware Auto-Detection & Dynamic Cost Routing
- **Hardware Profiling (`HardwareDetector`)**:
  - Automatically identifies host execution silicon:
    - **macOS Apple Silicon**: Queries unified memory via `sysctl hw.memsize` and checks for `mlx` / `mlx-lm` libraries.
    - **NVIDIA GPU**: Probes CUDA capability and VRAM via PyTorch / `nvidia-smi`.
    - **CPU Host**: Measures available system RAM and core count.
  - Automatically configures the optimal quantized model for local execution without requiring user flags.
- **Dynamic Cost Routing (`DynamicCostRouter`)**:
  - **Tier 1 (Cache)**: Procedural cache hit ($0.00 / 0 tokens).
  - **Tier 2 (Local SLM)**: Hardware-accelerated local model (e.g. Qwen 2.5 0.5B/3B, Llama 3.2 1B via Ollama/MLX at $0.00).
  - **Tier 3 (Cloud Frontier)**: Escalates to GPT-4o or Claude 3.5 Sonnet only when local self-correction retries are exhausted or task complexity exceeds thresholds.

### 2.5 Sandboxed CodeAct & NOOA Pass-by-Reference REPL
- **Execution Strategy**: Rather than hallucinating multi-step calculations or issuing separate tool calls, the model writes standard Python code evaluated in an isolated execution scope (`PythonREPL`).
- **Bounded Previews**: Large objects (e.g., NumPy arrays, Pandas DataFrames, or large collections) are automatically summarized with bounded previews (e.g., `<DataFrame shape=(50000, 14), cols=['id', 'sales', ...]>`), keeping variables addressable in memory while avoiding context window overflow.

### 2.6 TurboQuant PolarQuant Vector Compression
- **Vector Space Quantization**: High-dimensional embeddings are rotated using a Fast Walsh-Hadamard Transform (FWHT) and compressed into 1-bit or 2-bit polar quantized bitstreams with Johnson-Lindenstrauss (QJL) dimension reduction.
- **Compactness**: Compresses dense 32-bit floating point vectors into sub-byte binary bitstreams, achieving up to a 32x reduction in vector storage overhead.

---

## 3. Data Flow Lifecycle: Turn & Step Sequence

```
1. Turn Initialization (turn/start)
   ├── Emit TURN_START event
   ├── Query Long-Term Memory (ACT-R spontaneous recall)
   └── Check Procedural Memory Cache
         ├── [HIT]  -> Return cached output (<1µs, 0 tokens) -> Emit TURN_END
         └── [MISS] -> Proceed to Step Loop

2. Context Assembly & Budgeting
   ├── Expand Knowledge Graph entities (1-hop / 2-hop BFS traversal)
   ├── Assemble static prompt, method schemas, and bounded REPL variables
   └── Trim conversation messages to fit context budget constraints

3. Execution Turn (step/start up to max_steps)
   ├── Route to local hardware accelerator or frontier provider
   ├── Invoke LLM generation
   ├── Extract and validate payload (C2C Validator)
   │     ├── [INVALID] -> Generate diff retry prompt -> Loop back to step/start
   │     └── [VALID]   -> Extract new knowledge triplets
   ├── If CodeAct execution requested -> Evaluate in PythonREPL
   └── If tool calls present -> Dispatch via ToolRegistry and record results

4. Turn Finalization (turn/end)
   ├── Record Tokenomics telemetry (prompt, completion, and dollar costs)
   ├── Commit new knowledge triplets to GraphMemory
   ├── Compile successful execution path into ProceduralMemory
   └── Emit TURN_END event with verified result
```

---

## 📚 Related Documentation
- **[Executive One-Pager](https://github.com/ravii-teja/semantic-harness/wiki)**: Problem statement, benchmarks, and quickstart.
- **[Modules & API Reference](https://github.com/ravii-teja/semantic-harness/wiki/Modules)**: Complete code reference for each subsystem.