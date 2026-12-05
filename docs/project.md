# CareFetch Lite project brief

## Purpose and source documents

CareFetch Lite studies whether an uncertainty-aware memory helps a Gemini task agent fetch household items and recover when its information becomes wrong. It represents an apartment and robot as a small Python grid world. The household assistance motivation is context; the experiment measures decision-making under simulated uncertainty, not real-robot, physical or clinical performance.

Source documents supplied in `scratch/`:

| Source | Use |
|---|---|
| `CareFetch_Lite_Technical_Plan_v4.0.pdf` | Detailed Lite scope (pp. 1-4), steps and gates (pp. 5-6), algorithms (pp. 7-8), risks, cuts and deliverables (pp. 8-9) |
| `CareFetch_Lite_Project_Overview.pdf` | Initial overview, research questions, ownership and deliverables (2 pages) |
| `CareFetch_Lite_Team_Split.pdf` | Nine-step ownership, parallel work and handoffs (3 pages) |

The PDFs are local and Git-ignored, so these links may be absent in a fresh clone. This summary preserves their actionable requirements; it does not reproduce every page or diagram. Use v4.0 for detailed intended scope and `docs/interfaces.md` plus Python models for the existing contract. If those disagree, surface the difference before changing shared behavior. No course grading rubric was found in these three documents; do not invent one.

## Required scope

- Five-room, six-object apartment with doors; four-connected A* navigation using Manhattan distance.
- Noisy scans and probabilistic grasps, with seeded failure injection: `object_moved`, `door_blocked`, `failed_pick`, `false_observation`.
- Gemini ReAct/function-calling loop, model adapter, token/model usage logging, schema and precondition validator, retry with exponential backoff, 25-step and token caps.
- B1, B2 and B3 belief variants, plus a handwritten finite-state machine (FSM) baseline.
- Integration gate, 40-prompt task set, runner, measured pilot, E1/E2 experiments, CSV results, tables, charts and Wilson 95% intervals.
- Streamlit demo from a typed instruction, recorded backup, final report and slides. Spoken requests describe the motivation; a speech recognition subsystem is not a required Lite deliverable.

The Lite plan removes Gazebo, ROS 2, TurtleBot3, MoveIt 2, SLAM, AMCL, YOLO, Gemini Robotics ER 2, Nav2, D* Lite, RRT*, PDDL/Fast Downward, D1/D2 datasets, DistilBERT and RL/E7. It reduces 120 prompts to 40 and replaces heavier infrastructure with a repository, requirements and CSV/JSON logs. Do not add regression, clustering or other course algorithms without a documented project need. McNemar is optional; a flat control baseline is stretch work only after Step 7.

## Research questions and experiments

RQ1: Does B3 improve recovery and task success under four failure types versus B2 and B1? E2 is the headline experiment; recovery rate is the primary metric. Older v3.2 RQ numbering in the plan does not add extra Lite research questions.

RQ2: How does Gemini compare with an FSM on single-step, multi-step, ambiguous and infeasible instructions? Score task success, correct clarification and safe refusal in E1.

| Experiment | Design | Episode counts |
|---|---|---|
| Pilot | 10 episodes; measure tokens and elapsed seconds | 10 Gemini episodes |
| E1 | Gemini with B3 versus FSM; 40 prompts (10 per instruction type), 2 seeds, each controller | 80 per controller, 160 total; 80 Gemini episodes |
| E2 | 10 tasks × 4 failure types × 2 seeds × B1/B2/B3 | 240 Gemini episodes |

The plan's approximately 330 Gemini episodes = 80 E1 + 240 E2 + 10 pilot. It excludes the FSM runs and development/integration checks. Its approximately $22 and 3-hour estimates depend on unverified historical model/pricing assumptions; replace estimates with pilot measurements. Do not promise B3 will win: an honestly analyzed null or negative result is valid.

Keep E2's agent unchanged across variants so it tests belief behavior. Preserve task/seed/condition identifiers for comparison. Exact scoring definitions and runner/log formats still need to be settled in Step 6; the documents require one CSV row per episode and JSONL traces but do not provide a complete evaluation schema.

## Architecture and contract

```text
Instruction -> Gemini agent or FSM -> ToolCall -> validator -> grid world
                         ^                           |             |
                         +------- ToolResult <-------+-------------+
                                      |
                                 belief manager
                                      |
                              BeliefState -> agent
```

Rejected calls produce `ToolResult(status="rejected")` without executing in the world. Accepted calls return `success` or `failure`. The belief manager reads results. B1 exposes no stored belief entries; B2/B3 supply beliefs to the agent. Read `docs/interfaces.md` for exact arguments and preconditions.

| Tool | Role |
|---|---|
| `goto(room_name)` | Navigate to a room via A*; blocked paths can fail |
| `scan_room()` | Return noisy positive and negative observations |
| `pick(object_name)` | Pick an object in the current room; absence or grasp failure can fail |
| `place(object_name, place_name)` | Place in the current room or deliver to `human` in `human_room` |
| `ask_human(question)` | Obtain clarification |
| `done(success, summary)` | End the episode |

The runtime validator knows robot room and held object, not hidden true object locations. An absent object is a world failure, not a precondition rejection. Naming is lowercase snake-style identifiers under the schema's regex; names are globally unique across rooms/doors/objects, with `human` and `robot` reserved. One tool call consumes one step, starting at 0, with at most 25 calls per episode. Grid movement within `goto` is not an additional agent tool.

B1 stores no entries (already enforced by schema). B2 retains the last observed place at confidence 1 without doubting it. B3 uses Bayesian updates from hits/misses, exponential aging, contradiction thresholds, and action prediction followed by verification. Its entry includes believed place, confidence, last-seen step, source, validity, expected place and verification. The schema defines fields and invariants; it does not implement these update algorithms.

## Ownership, dependencies and completion gates

Current code status: Steps 1-5 are implemented (see [world](world.md), [agent](agent.md),
[belief](belief.md) and [integration](integration.md) evidence). Live Gemini runs of the
Step 3 and Step 5 gates are pending a key. Steps 6-9 have no implementation yet; the gates below remain their acceptance requirements.

| Step | Owner | Depends on | Done when (plan requirement) |
|---|---|---|---|
| 1. Scope/interfaces | Sumit Singh (Lead) | None | Repo, interface docs and shared tool/belief/world schemas allow parallel implementation |
| 2. Grid world | Sumit Chaurasia | 1 | Five rooms, six objects, A*, noise, failing pick and four seeded injectors; scripted episode without an LLM; unit tests pass |
| 3. Agent/validator | Lead | 1 | Adapter and validated tool loop with step/token caps; agent solves 3 instructions against a stub world |
| 4. Beliefs/FSM | Lead | 1 | Unit test per update rule; FSM solves single- and multi-step tasks |
| 5. Integrate | Lead | 2, 3, 4 | B3 succeeds on 5/5 sample tasks without injected failures; zero invalid commands reach the world |
| 6. Tasks/runner/pilot | Sumit Chaurasia | 5 | Forty prompts, episode CSV runner, 10-episode pilot with measured tokens/time |
| 7. Experiments | Sumit Chaurasia | 6 | E1/E2 results CSV and charts committed, statistics reported |
| 8. Demo | Amiya | 5 | Streamlit grid, robot, belief table, agent trace; one live typed task; backup video |
| 9. Report/slides | Amiya | 7, 8 | Methods, results, limitations and cuts explained; submitted |

Steps 2-4 can be built independently against the frozen schemas. Amiya can begin the demo with fake traces after Step 1 and switch to real logs after Step 5. Lead and Sumit provide method notes and results for Amiya's report assembly. Moving validator/adapter ownership to Sumit is a contingency for Lead workload, not the default assignment.

Final deliverables: repository with one command rerunning all experiments; E1/E2 CSV, tables and charts; demo and backup recording; report; slides. That experiment command does not exist yet.

## Choices the documents leave open

Resolve the relevant detail during its owning step and document it before it affects experiments. These are gaps in specification, not extra requirements:

- Step 2 choices are now implemented and documented in [world handoff](world.md): reset/execute API, start and navigation cells, injector timing, and held/delivered object handling. Configuration validation checks structural connectivity through doors regardless of their open state; it does not guarantee all current paths are open.
- Steps 3-4: current available Gemini model, numeric token cap, retry limits, belief priors, Bayes representation, decay/contradiction thresholds and scripted human-answer policy. The plan names `gemini-4-hydrogen` but explicitly says model IDs were not freshly verified. Do not hardcode that as a confirmed model.
- Step 5: no injected failures does not automatically mean noiseless scans or perfect grasps. Define the gate configuration explicitly.
- Step 6: success/recovery denominators, correct clarification/refusal rubric, failure exposure checks, exact seeds/tasks and full CSV/trace fields. Evaluate outcomes from world evidence rather than accepting `done.success` as proof of delivery.

The approved default remains the full plan. If the team decides time requires cuts, the PDF orders them: remove B1 from E2; reduce both experiments to one seed; use a terminal demo; reduce E1 to 20 prompts (5 per type). Do not apply these cuts silently.
