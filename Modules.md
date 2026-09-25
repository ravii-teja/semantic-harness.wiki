# Modules & API Reference: Semantic Harness

> **DOI:** [10.5281/zenodo.19414309](https://zenodo.org/records/19414309)  
> **Source Repository:** [github.com/ravii-teja/semantic-harness](https://github.com/ravii-teja/semantic-harness)  

This document provides a comprehensive guide to the primary modules in `semantic_harness`, including purpose, key classes, and copy-paste code examples.

---

## 1. `semantic_harness.core.hardware`

### Purpose
Automatically inspects host hardware (macOS Metal / Apple Silicon M-series, NVIDIA CUDA GPU, or host CPU), detects core counts and unified RAM / VRAM, and recommends or configures the fastest local inference engine.

### Key Classes & Functions
- **`HardwareDetector.detect()`**: Returns a `HardwareProfile` containing accelerator type, memory, and recommended model.
- **`AcceleratorType`**: Enum with values `METAL`, `CUDA`, `ROCM`, `CPU`.
- **`get_default_local_model()`**: Returns the optimal model identifier string based on host hardware.

### Code Example
```python
from semantic_harness.core.hardware import HardwareDetector, AcceleratorType

profile = HardwareDetector.detect()
print(f"Accelerator: {profile.accelerator.value}")
print(f"Device Name: {profile.device_name}")
print(f"RAM/VRAM: {profile.available_memory_gb:.1f}GB available / {profile.total_memory_gb:.1f}GB total")
print(f"CPU Cores: {profile.cpu_cores}")
print(f"Recommended Model: {profile.recommended_model} ({profile.recommended_provider})")
```

---

## 2. `semantic_harness.core.agent` & `AgentConfig`

### Purpose
Implements the base agent class using the NOOA (NVIDIA Object-Oriented Agent) pattern. The Python class is the agent, methods are capabilities, docstrings are prompts, and type annotations serve as schemas.

### Key Classes
- **`Agent`**: Autonomous agent runtime orchestrating memory, tools, and the step loop.
- **`AgentConfig`**: Typed configuration. When `model` is omitted (`None`), it automatically activates hardware detection and uses the fastest local engine available.

### Code Example
```python
from semantic_harness import Agent, AgentConfig

class ResearchAgent(Agent):
    """You are a specialized financial analyst agent."""

    def calculate_margin(self, revenue: float, expenses: float) -> float:
        """Calculate the profit margin percentage."""
        if revenue <= 0:
            return 0.0
        return round(((revenue - expenses) / revenue) * 100.0, 2)

# Leaves model=None to auto-detect hardware and fastest local SLM
agent = ResearchAgent()
print(f"Active Model: {agent.config.model}")

result = agent.run("Calculate the margin for revenue 500000 and expenses 320000.")
print(result)
```

---

## 3. `semantic_harness.middleware` (`@step`)

### Purpose
A minimal-overhead decorator that transforms any standard function into a self-healing, schema-validated, procedurally cached cognitive step.

### Code Example
```python
from pydantic import BaseModel, Field
from semantic_harness import step

class ExtractedAddress(BaseModel):
    street: str
    city: str
    state: str
    zip_code: str

@step(output_schema=ExtractedAddress, procedural_cache=True)
def parse_address_text(raw_text: str) -> str:
    """Extract standard mailing address fields from raw text."""
    ...

# First run: LLM generates and validates the output
addr = parse_address_text("1600 Amphitheatre Pkwy, Mountain View, CA 94043")
print(addr)

# Second run with same input: Procedural cache hit (0 tokens, <1 microsecond)
cached_addr = parse_address_text("1600 Amphitheatre Pkwy, Mountain View, CA 94043")
```

---

## 4. `semantic_harness.core.tokenomics`

### Purpose
Provides real-time token tracking, exact dollar calculations across commercial and local models, amortization curve analysis ($r^*$), and adaptive model routing.

### Key Classes
- **`TokenomicsTracker`**: Tracks prompt, completion, cached, and retry tokens and calculates dollar costs.
- **`AmortizationEngine`**: Computes procedural compilation break-even points:
  $$r^* = \frac{C_{\text{compilation}}}{C_{\text{frontier}} - C_{\text{procedural}}}$$
- **`DynamicCostRouter`**: Dynamically routes requests between Procedural Cache, Local SLM, and Cloud Frontier models.

### Code Example
```python
from semantic_harness.core.tokenomics import (
    TokenomicsTracker,
    AmortizationEngine,
    DynamicCostRouter,
    ModelTier,
)

# 1. Track token usage and compute dollar costs
tracker = TokenomicsTracker()
tracker.record("turn-1", "gpt-4o", prompt_tokens=1500, completion_tokens=300)
print(f"Total Turn Cost: ${tracker.total_cost_usd:.5f}")

# 2. Compute break-even reuse count r*
# Compilation cost $0.05, Frontier turn $0.015, Procedural turn $0.00
break_even = AmortizationEngine.break_even_threshold(
    compilation_cost_usd=0.05,
    frontier_turn_cost_usd=0.015,
    procedural_turn_cost_usd=0.0,
)
print(f"Break-even threshold r*: {break_even:.1f} runs")

# 3. Dynamic Cost Routing
router = DynamicCostRouter(tracker=tracker)
tier, model = router.decide_tier(has_procedural_cache=False, current_retries=0)
print(f"Selected Tier: {tier.value}, Model: {model}")
```

---

## 5. `semantic_harness.memory.graph` & `visualization`

### Purpose
Maintains a relational knowledge graph of `(Subject, Predicate, Object)` triplets in an embedded SQLite database. Enables multi-hop BFS traversal for prompt grounding and generates high-contrast monochrome interactive visualizations.

### Key Classes
- **`GraphMemory`**: SQLite-backed relational knowledge graph.
- **`KnowledgeGraphVisualizer`**: Renders force-directed black & white interactive web visualizations with node inspection and TurboQuant 1-bit bitstream export.

### Code Example
```python
from semantic_harness import GraphMemory

kg = GraphMemory(db_path=":memory:")

# Add relational knowledge
kg.add_triplet("Python", "designed_by", "Guido van Rossum", confidence=1.0)
kg.add_triplet("Python", "supports", "Procedural Memory", confidence=0.95)
kg.add_triplet("Semantic Harness", "implemented_in", "Python", confidence=0.99)

# 2-hop BFS traversal to retrieve related context
subgraph_context = kg.render_subgraph_context(["Semantic Harness"], max_hops=2)
print("Retrieved Graph Context:")
print(subgraph_context)

# Render monochrome HTML visualization with TurboQuant vector bitstream
html = kg.render_interactive_html(title="Ecosystem Knowledge Graph")
with open("graph_report.html", "w") as f:
    f.write(html)
```

---

## 6. `semantic_harness.semantics.c2c` (Chaos-to-Clarity)

### Purpose
Deterministic validation of model output. Extracted payloads from markdown fences are verified against Pydantic schemas, producing surgical diagnostic diffs for single-turn self-correction.

### Key Classes & Functions
- **`C2CValidator`**: Validates raw strings against Pydantic models.
- **`extract_json()`**: Robust regex and fence extractor for JSON blocks within prose.

### Code Example
```python
from pydantic import BaseModel, Field
from semantic_harness.semantics.c2c import C2CValidator

class UserProfile(BaseModel):
    user_id: int
    email: str
    roles: list[str]

validator = C2CValidator()

# Simulate raw, noisy LLM response
raw_llm_text = """
Here is the user profile you requested:
```json
{
  "user_id": 42,
  "email": "developer@example.com",
  "roles": ["admin", "engineer"]
}
```
Hope this helps!
"""

result = validator.validate(raw_llm_text, schema=UserProfile)
if result.is_valid:
    print("Valid profile:", result.value)
else:
    print("Actionable retry prompt for model:")
    print(result.retry_prompt)
```

---

## 7. `semantic_harness.execution.repl` & `codeact`

### Purpose
Sandboxed in-process Python execution environment for CodeAct agents. Features variable state retention across turns and NOOA bounded previews for large collections and DataFrames.

### Key Classes
- **`PythonREPL`**: Sandboxed Python execution runtime.
- **`REPLResult`**: Output container with stdout, stderr, return value, and execution duration.

### Code Example
```python
from semantic_harness.execution.repl import PythonREPL

repl = PythonREPL()

# Step 1: Compute and store large data structures
repl.execute("large_matrix = [[i * j for j in range(100)] for i in range(100)]")
repl.execute("dataset_summary = {'rows': 10000, 'status': 'clean'}")

# Step 2: Get bounded previews for LLM prompt context (preserves context budget)
previews = repl.get_bounded_previews()
for var_name, preview in previews.items():
    print(f"{var_name}: {preview}")

# Step 3: Run subsequent analysis against existing variables in namespace
res = repl.execute("result = dataset_summary['rows'] * 2\nprint('Computed:', result)")
print("Stdout:", res.stdout)
```

---

## 8. `semantic_harness.memory.turbo_quant`

### Purpose
PolarQuant vector compression combining Fast Walsh-Hadamard Transforms (FWHT), randomized orthogonal rotations, and 1-bit/2-bit quantization with QJL dimension reduction.

### Key Classes
- **`PolarQuantizer`**: Compresses dense continuous vectors into quantized bitstreams.
- **`TurboQuantVectorIndex`**: Sub-millisecond approximate nearest neighbor index over quantized bit vectors.
- **`QuantizedVector`**: Container supporting `.to_binary_string()` and `.to_dict()` serialization.

### Code Example
```python
from semantic_harness.memory.turbo_quant import PolarQuantizer, SemanticFeatureEmbedder

# Embed text and quantize to 1-bit representation
embedder = SemanticFeatureEmbedder(dim=64)
quantizer = PolarQuantizer(dim=64)

vector = embedder.embed("high performance agent execution")
qvec = quantizer.quantize(vector)

print(f"Original Dimension: {qvec.dim} floats ({qvec.dim * 4} bytes)")
print(f"Compressed Size: {qvec.byte_size} bytes")
print(f"Compression Ratio: {qvec.compression_ratio:.1f}x")
print(f"Binary Bitstream: {qvec.to_binary_string()[:32]}...")
```

---

## 📚 Related Documentation
- **[Executive One-Pager](https://github.com/ravii-teja/semantic-harness/wiki)**: High-level overview and problem statement.
- **[Architecture Deep-Dive](https://github.com/ravii-teja/semantic-harness/wiki/Architecture)**: Full system topology and lifecycle flowcharts.