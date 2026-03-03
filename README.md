# LLM Structured Output Reliability Benchmark

A lightweight benchmark for evaluating structured JSON reliability across multiple LLM providers.

This project measures how reliably LLMs produce valid, stable structured output when given identical prompts across repeated runs.

------------------------------------------------------------------------

# Example Leaderboard Output

Example generated `summary.md`:

  ----------------------------------------------------------------------------
    Provider        \#      Avg    Schema Valid    JSON Valid          Latency
               Prompts    Score            Rate          Rate      Consistency
  ---------- --------- -------- --------------- ------------- ----------------
        mock         5     67.6            0.60          0.73             0.50

  ----------------------------------------------------------------------------

Skipped Providers:

-   gemini: Rate limited (429)
-   openai: Quota exceeded
-   anthropic: Missing API key
-   ollama: Endpoint not found

------------------------------------------------------------------------

# What This Benchmark Measures

Even when given identical prompts, LLMs frequently fail to produce
stable structured outputs.

Common failure modes include:

-   invalid JSON
-   markdown‑wrapped JSON
-   extra explanatory text
-   missing required fields
-   unstable outputs across repeated runs
-   inconsistent list values
-   latency spikes

This benchmark runs the **same prompt suite multiple times per
provider** and calculates interpretable reliability metrics.

------------------------------------------------------------------------

# Output Schema

Models must return **ONLY JSON** matching the schema:

{ "risk_level": "low \| medium \| high", "confidence": 0.0, "summary":
"string \<= 200 chars", "actions": \["string"\] }

Validation rules:

-   risk_level ∈ {low, medium, high}
-   confidence ∈ \[0,1\]
-   summary ≤ 200 characters
-   actions list length ∈ \[1..5\]

------------------------------------------------------------------------

# Metrics

The benchmark calculates several reliability metrics.

Core metrics:

-   JSON Valid Rate
-   Schema Valid Rate
-   Field Stability
-   Actions Overlap (Jaccard similarity)
-   Latency Consistency

Overall Reliability Score:

overall = 100 \* ( 0.25 \* schema_valid_rate + 0.20 \* json_valid_rate +
0.20 \* field_stability_avg + 0.15 \* actions_overlap_score + 0.20 \*
latency_consistency_score )

------------------------------------------------------------------------

# Quick Start

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/llm-structured-output-benchmark.git 
cd llm-structured-output-benchmark
```

Create environment:
```bash
python -m venv .venv source .venv/bin/activate pip install -r requirements.txt
```

Run the benchmark:
```bash
python benchmark.py suite --providers mock --runs 10 --out reports/suite.json
```

Generate leaderboard:
```bash
python benchmark.py report --in reports/suite.json --out
reports/summary.md
```

Run tests:
```bash
pytest
```
------------------------------------------------------------------------

# Repository Structure

benchmark.py CLI entrypoint schema.py Pydantic output schema extract.py
JSON extraction from noisy output metrics.py reliability metrics
report.py leaderboard generation

providers/ base.py mock.py openai.py anthropic.py gemini.py ollama.py

samples/ prompts.json

tests/ pytest unit tests

------------------------------------------------------------------------

# Fault‑Tolerant Provider Execution

LLM APIs are external systems and may fail due to:

-   missing API keys
-   rate limits
-   network errors
-   service outages
-   local inference servers not running

The benchmark is designed to remain **fault‑tolerant**:

-   Missing provider configuration → skipped
-   API runtime errors → provider marked failed
-   Remaining providers continue execution
-   All errors recorded in the final report

This mirrors production conditions for LLM infrastructure.

------------------------------------------------------------------------

# Roadmap

Planned improvements:

- Support additional LLM providers
- Expand the prompt benchmark suite
- Add visualization for benchmark results
- Integrate automated benchmark runs in CI

# Contributing

Contributions are welcome.  
Feel free to open issues or submit pull requests for new providers, benchmarks, or metrics.
