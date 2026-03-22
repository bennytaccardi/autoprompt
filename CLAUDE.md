# autoprompt
 
Iterative prompt optimization engine. Enhances prompts via evaluations, LLM-as-a-judge, datasets,
and metrics — analogous to gradient-descent for neural networks, but for natural-language instructions.
 
**Core loop:**
1. Take a prompt as input
2. Iterate over a dataset, evaluating each item via an LLM-as-a-judge
3. Compute a metric over succeeded/missed items
4. Use a prompt-engineer LLM to generate a new prompt version
5. Repeat until: all items succeed, metric plateaus (patience factor), or max epochs reached
6. Output the final optimized prompt

---
 
## Stack
 
| Layer           | Choice                   |
|-----------------|--------------------------|
| Language        | Python 3.11+             |
| LLM client      | `openai` (primary)       |
| Config          | `load_dotenv` + YAML     |
| Testing         | `pytest` + `pytest-asyncio` |
| Packaging       | `poetry`                 |
| Agentic Library | `pydantic-ai`            |
| Model library   | `pydantic`               |
 
---

## Commands
 
```bash
poetry install              # install dependencies
poetry run pytest           # run test suite
poetry run ruff check .     # lint
poetry run ruff format .    # format
poetry run pyright          # type check
```
 
Always run `ruff check` and `pyright` before committing. Never commit with type errors or failing tests.
 
---

## Workflow — Plan Before You Build
 
**Never start implementing a non-trivial feature without a plan.**
 
### Step 1 — Gather requirements
- You MUST ask the user clarifying questions before writing any plan or code
- Do not assume intent — ask until the feature is fully understood
 
### Step 2 — Save a plan
- Save plans to: `plans/`
- Use descriptive kebab-case filenames with date prefix:
  - Format: `YYYY-MM-DD-<short-title>.md`
  - Examples: `2026-03-22-add-llm-judge.md`, `2026-03-22-refactor-metrics.md`
- Never use random or auto-generated names
- Despite the language that user uses, plans must be saved ALWAYS in english
 
### Step 3 — Break down into tasks
- Divide the plan into small, atomic tasks
- Ask the user: **"Do you want to proceed with parallel agents or one agent implementing tasks sequentially?"**
- Wait for the answer before starting any implementation
 
### Step 4 — Implement
- Always re-read the relevant plan before writing code
- Implement one task at a time, confirm with user before moving to the next
- Do not modify files unrelated to the current task

## Coding Standards
 
- Use `logging.getLogger(__name__)` — never `print()` for debug output
- Never hardcode model names in business logic — always read from config
- Never catch bare `Exception` in evaluators — let errors surface and fail loudly
- Never store raw API responses — only store parsed, typed results
- Never write a new loader for standard CSV/JSONL — use `loaders.py`
- Use absolute imports only — no relative `../../` imports
- All public functions and classes must have type annotations
- Use `pyright` in strict mode — no `Any` unless explicitly justified
 
---

## Testing Rules
 
- Every new feature MUST have a test suite; all tests must pass before the feature is considered done
- Test core logic and edge cases — skip trivial getters/setters
- Do not write repetitive or redundant tests
- Use `pytest-asyncio` for async code; never use `asyncio.run()` inside tests
- Mock external LLM calls in unit tests — never hit real APIs in CI
 
---