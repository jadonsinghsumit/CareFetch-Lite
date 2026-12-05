# CareFetch Lite: agent entry point

Read this before changing the repository. This guide applies throughout the repo.

## Read only what the task needs

1. Read [project brief](docs/project.md) for scope, research questions, ownership and acceptance gates.
2. Read [run guide and current status](docs/runbook.md) before running anything or claiming a feature exists.
3. For world integration, read [Step 2 handoff](docs/world.md); it defines the API and explicit implementation choices. For the agent, read [Step 3 handoff](docs/agent.md); for memory and the FSM, [Step 4 handoff](docs/belief.md); for the runner and gate, [Step 5 handoff](docs/integration.md).
4. For implementation, read [interfaces](docs/interfaces.md), then the relevant models in `carefetch/schemas/` and their tests.
5. Use the original PDFs in `scratch/` for detailed requirements when available. Their page references are in the brief. `scratch/` is ignored by Git; the brief preserves the working scope for other clones.

## Scope and working rules

- Implement the v4.0 Lite plan: Python grid world, A*, Gemini tool-calling agent, validator, B1/B2/B3 beliefs, FSM baseline, E1/E2 evaluation and demo/report. Do not add algorithms just because the course covers them. RL, regression, clustering, robotics simulation and vision pipelines are not required here.
- Steps 1-5 are implemented (baseline 2026-12-06). The suite has 249 passing tests. With a real LLM through the relay adapter, the Step 3 gate passed 3/3 and the Step 5 gate 5/5 (B3, noise on, 0 invalid commands reached the world). Live Gemini runs of both gates still need a key. Inspect the checkout before relying on that status. Do not invent agent, demo or experiment commands.
- Keep the shared contract frozen. Before a necessary contract change, explain its effect to the team, as required by `docs/interfaces.md`. Edit the Python models, regenerate JSON schemas, update interface docs and run tests. Never hand-edit generated `schemas/` files.
- Every action goes through schema validation and runtime preconditions before reaching the world. Schema validation alone is not the runtime validator. Keep hidden world object locations out of the agent and validator's knowledge.
- One tool call is one step, starting at 0; stop at `done` or 25 steps. The robot holds at most one object. Use only the six contracted tools.
- Keep the agent the same across E2 variants; change only belief behavior. Make world randomness repeatable for the same seed, configuration and action sequence. Do not claim a seed makes Gemini responses deterministic.
- Preserve existing user changes. Work on the requested step; do not introduce unrelated infrastructure, dependencies or scope cuts. The plan's fallback cuts need an explicit team decision.
- Do not commit API keys or put them in examples/logs. No key is needed for the current schema tests. Future model configuration must go through the planned adapter; the PDF's model ID and prices are unverified planning placeholders.
- Validate the relevant acceptance gate and report the actual command, environment and result. Distinguish implemented behavior from planned work. Report negative experimental findings honestly.
- Keep these guides and README progress accurate when implementation changes. Record unresolved choices as choices, not established requirements.

## Team coding rules

These apply to every change, whether a person or an AI tool writes it.

- Write code and comments in plain, simple English. Explain *why* in comments, not only *what*.
- Use meaningful names. No single-letter or cryptic names such as `x`, `y`, `i`, `o`, `obj`, `args`; write `column`, `row`, `object_name`, `tool_arguments`.
- Commit in small, understandable steps with short messages (one line, under about 60 characters).
- Commits carry the team member's own name only. No AI tool names, co-author lines or session links in commits or pull requests.
- Never commit secrets. The Gemini key lives only in a local `.env` file, which Git ignores.
- Verify before claiming: run the tests and the step's acceptance gate, and say exactly what was and was not checked.
- Keep the README progress table up to date as steps finish.

## Fast commands (from the repo root)

```bash
python -m pytest -q
python -m carefetch.world.sample
# Only after intentional Python schema changes:
python -m carefetch.schemas.export
python -m pytest -q
```

See [setup](docs/runbook.md) for Python 3.12+ environment creation. The world samples, the Step 3 gate (`python -m carefetch.agent.check_agent --model gemini`) the Step 5 gate (`python -m carefetch.runner.gate --model gemini`) and the live viewer (`python -m carefetch.runner.watch`) run; the Step 6 task set and Step 7 experiments do not exist yet.
