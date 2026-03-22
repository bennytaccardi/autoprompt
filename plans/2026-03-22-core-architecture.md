# Autoprompt — Core Architecture

**Date:** 2026-03-22
**Status:** Approved

---

## Overview

Iterative prompt optimization engine. Takes an initial prompt and a labeled dataset (CSV), then
iterates through epochs of: execute → judge → compute metric → re-engineer prompt, until a
stopping criterion is met. Returns the best prompt found.

---

## Project Structure

```
autoprompt/
├── autoprompt/
│   ├── __init__.py
│   ├── cli.py              # CLI entry point (autoprompt run ...)
│   ├── config.py           # YAML + .env config loading, typed dataclasses
│   ├── runner.py           # Core optimization loop
│   ├── dataset.py          # CSV loader → typed EvalRecord list
│   ├── executor.py         # Runs prompt against each dataset item (async, parallel)
│   ├── judge.py            # Evaluates (expected, actual) → pass/fail
│   ├── engineer.py         # Generates improved prompt from failed examples
│   ├── metrics.py          # Accuracy computation + stopping criteria
│   └── providers/
│       ├── __init__.py
│       ├── base.py         # Abstract LLMProvider + EmbeddingProvider
│       └── openai.py       # OpenAI implementation (chat + embeddings)
├── tests/
│   ├── test_dataset.py
│   ├── test_judge.py
│   ├── test_metrics.py
│   ├── test_executor.py
│   ├── test_engineer.py
│   └── test_runner.py
├── plans/
├── pyproject.toml
├── pyrightconfig.json
├── config.yaml             # Default config
└── .env.example
```

---

## Core Loop (`runner.py`)

```
initialize: load dataset, detect output_type, epoch=0, best_prompt=initial_prompt

loop:
  1. executor  → run prompt against all dataset items in parallel (async)
  2. judge     → evaluate each (expected_output, actual_output) → JudgeResult(passed, score)
  3. metrics   → compute accuracy = count(passed) / total
  4. stopping? → all_passed OR (no improvement > patience_delta for N=patience epochs) OR epoch >= max_epochs
  5. engineer  → build context from failed examples → call LLM → get new candidate prompt
  6. epoch += 1, prompt = new_candidate

output: best prompt (highest accuracy across all epochs)
```

---

## Data Model

```python
@dataclass
class EvalRecord:
    input: str
    expected_output: str

@dataclass
class EvalResult:
    record: EvalRecord
    actual_output: str

@dataclass
class JudgeResult:
    record: EvalRecord
    actual_output: str
    passed: bool
    score: float          # 1.0 or 0.0 for binary; cosine similarity for string

@dataclass
class EpochResult:
    epoch: int
    prompt: str
    accuracy: float
    judge_results: list[JudgeResult]
```

---

## Judge Strategy (Auto-detection)

Output type is detected at dataset load time by inspecting all `expected_output` values:

- **Binary / Categorical**: if the set of unique values is small (≤ 10 distinct values)
  - Strategy: normalized exact match (lowercase, strip whitespace)
  - Cost: zero (no API calls)

- **Free-form string**: otherwise
  - Strategy: cosine similarity between OpenAI embeddings (`text-embedding-3-small`)
  - `passed = similarity >= similarity_threshold` (default: 0.8)
  - Cost: one embedding call per (expected, actual) pair per epoch

The user can override detection via config: `judge.output_type: binary | similarity`.

---

## Prompt Engineer (`engineer.py`)

Receives:
- Current prompt
- List of failed `JudgeResult` (with input, expected, actual, score)
- Current epoch / accuracy

Constructs a meta-prompt asking the LLM to analyze failures and produce an improved prompt.
Returns the new prompt as a plain string.

---

## Configuration (`config.yaml`)

```yaml
models:
  executor: gpt-4o-mini     # runs the prompt against dataset items
  judge: gpt-4o             # reserved for future LLM-based judge extensions
  engineer: gpt-4o          # generates improved prompts
  embedding: text-embedding-3-small  # used for similarity scoring

dataset:
  path: data/dataset.csv
  input_column: input           # overridable
  expected_output_column: expected_output  # overridable

optimization:
  max_epochs: 20
  patience: 3                   # epochs without improvement before stopping
  patience_delta: 0.02          # minimum improvement to reset patience counter
  similarity_threshold: 0.8     # threshold for string similarity judge

output:
  prompt_file: results/optimized_prompt.txt

judge:
  output_type: auto             # auto | binary | similarity
```

---

## CLI

```bash
autoprompt run \
  --prompt "Classify the sentiment of the text" \
  --dataset data/sentiment.csv \
  --config config.yaml
```

Options:
- `--prompt TEXT` — initial prompt string (required)
- `--dataset PATH` — CSV dataset path (required)
- `--config PATH` — config file (optional, defaults to `config.yaml`)
- `--max-epochs N` — override max_epochs from config
- `--verbose` — show per-epoch details

---

## Provider Abstraction

```python
class LLMProvider(ABC):
    async def complete(self, system: str, user: str, model: str) -> str: ...

class EmbeddingProvider(ABC):
    async def embed(self, texts: list[str], model: str) -> list[list[float]]: ...
```

`OpenAIProvider` implements both. Future providers (Anthropic, Ollama) implement the same interface.

---

## Stopping Criteria (`metrics.py`)

```
all_passed:       accuracy == 1.0
patience_hit:     last N epochs all have improvement < patience_delta
max_epochs:       epoch >= max_epochs
```

The runner tracks `best_accuracy` and `no_improvement_count`. When `no_improvement_count >= patience`,
the loop stops and returns the prompt from the best epoch.

---

## Implementation Tasks

1. **Scaffolding** — `pyproject.toml`, `pyrightconfig.json`, `config.yaml`, `.env.example`, package skeleton
2. **Providers** — `base.py` abstract interfaces + `openai.py` implementation (chat + embeddings)
3. **Config** — typed config dataclasses, YAML loader, env var injection
4. **Dataset** — CSV loader, `EvalRecord`, output type auto-detection
5. **Executor** — async parallel execution of prompt against dataset items
6. **Judge** — binary (exact match) and similarity (embedding cosine) strategies
7. **Metrics** — accuracy + stopping criteria logic
8. **Engineer** — meta-prompt construction + LLM call to generate improved prompt
9. **Runner** — wires all components into the optimization loop
10. **CLI** — `click`-based CLI, `autoprompt run` command
11. **Tests** — unit tests for all modules (mocked LLM calls)
