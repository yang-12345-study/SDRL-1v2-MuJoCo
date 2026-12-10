# LLM-assisted rule extraction: settings

Paper protocol and archived extraction settings for the three frozen SDRL-Rule selectors: Gym 3D, Gym Aero and MuJoCo 2D (planar D8). The frozen rules themselves are in
[`frozen_rules/`](frozen_rules/README.md).

| Item | Value |
|---|---|
| Model | `claude-opus-5-5` |
| Teacher | frozen SDRL-NN selector |
| Experts | frozen Pure RL and Residual RL |
| Labels | $P = 0$ (Pure RL), $R = 1$ (complete Residual RL) |

The historical prompts and run files call SDRL-NN "CPS-NN"; the two names refer to the same selector.

## Prompt

System message = task template + domain physics brief + feature instruction. `{teacher_dev}` is replaced
with the teacher's development success count. The user message is the task-state JSON (domain and
round, feature library, sample counts, teacher scores, incumbent, candidate history, failure and
critical-state feedback), followed by

```
YOUR FOCUS: {focus role}. Then call submit_candidates once with 1-3 candidates.
```

Focus roles: miss-distance arbitration; time / energy margins; physics plus teacher statistics;
counterexample repair. MuJoCo 2D replaces the first two with closest approach and handover timing.

| File in [`prompts/`](prompts/) | Content |
|---|---|
| `air_system_template.txt` | task template, Gym 3D and Aero |
| `car_system_template.txt` | task template, MuJoCo 2D |
| `3d_physics.txt`, `aero_physics.txt`, `car_physics.txt` | domain physics briefs |
| `air_feature_note.txt`, `car_feature_note.txt` | feature instructions |
| `car_field_notes.txt` | field descriptions for MuJoCo 2D |
| `3d_assembled_system.txt`, `aero_assembled_system.txt`, `v2d8_assembled_system.txt` | the assembled system messages as sent |
| `focus_roles.json` | the four focus roles per family (`air`, `car`) |
| `user_template.txt` | user-message template |

The airborne prompts state a goal radius of 300 m; the executed environment wrapper uses 20 m. The
original wording is kept unchanged in `prompts/`.

## Data, candidate budgets and selection

Under the paper protocol, each environment uses a separate confirmation set of **1,000 initial states**, sampled independently from the train-set distribution.

Under the paper protocol, checkpoints and candidate rules are selected using only the train set. The test set is reserved for final evaluation after models and rules are frozen.

The table below records the historical extraction runs (150 confirmation cases). It is not a record of a new 1,000-case run. See the [paper protocol and checkpoint record](../docs/release_alignment.md).

Development uses the train-set development support; source identifiers are retained in the archived records. The 50-case screen is a subset of the
development set; confirmation and diagnostic sets are separately seeded banks, reused across rounds.
Final test scenes are excluded until the rule is frozen.

| Item | Value |
|---|---|
| Initial teacher episodes | 512 |
| Archived trajectory state rows: 3D / Aero / MuJoCo 2D | 83,970 / 111,899 / 19,157 |
| Rounds / proposers per round | 4 / 4 |
| Candidates per proposer / per-round ceiling | 1–3 / 12 |
| Archived screen / development / confirmation cases | 50 / 150 / 150 |
| Shortlisted candidates per round | 3 |
| DAgger / diagnostic cases per full candidate | 64 / 150 |
| Replay failures / substitutions per failure | ≤ 15 / ≤ 8 |
| Tree splits / depth | ≤ 31 / ≤ 10 |
| Table rows / conditions / conditions per row | ≤ 24 / ≤ 60 / 1–4 |
| Expression characters / program assignments | ≤ 400 / 1–80 |
| Chat turns (nominal) / output token cap | 35 / 64,000 |

Tools available to the LLM: feature description, subset statistics, threshold scan, offline agreement,
formula / program definition, candidate submission. The LLM specifies structure, features and
thresholds; no separate tree fitter is used. Records are $(x_i, y_i, c_i)$ with
$c_i = \lvert p_i(1) - p_i(0)\rvert$. DAgger uses candidate rollouts with teacher labels. A critical state
is one where a single teacher-choice substitution rescues a teacher-success / rule-failure episode.

Screen rank: successes descending, then tag. Full rank: development successes descending, critical
agreement descending, recorded complexity ascending, then tag. With $S_d, S_c$ the development and
confirmation success counts, the first round's best candidate is confirmed and retained; afterwards the
incumbent $T$ is replaced by $T'$ if and only if

```math
S_d(T') > S_d(T) \quad\text{and}\quad S_d(T') + S_c(T') > S_d(T) + S_c(T).
```

The first inequality gates confirmation. Confirmation is adaptive selection, not the held-out test.

## Candidates and frozen rules

| Domain | Candidates per round | Total | Frozen tag | Splits / leaves / depth |
|---|---|---:|---|---|
| Gym 3D | 12 / 12 / 12 / 6 | 42 | `3d_r3_k0` | 4 / 5 / 4 |
| Gym Aero | 12 / 12 / 11 / 8 | 43 | `aero_r1_k1` | 7 / 8 / 5 |
| MuJoCo 2D | 12 / 12 / 12 / 12 | 48 | `v2d8_r0_k0` | 3 / 4 / 3 |

- Airborne input: 34 / 44 fields; decision period 0.25 s.
- MuJoCo 2D: the teacher sees 3 × 67 fields, the rule only the newest 67; decision period 2.5 s; episodes
  start with $P$, keep an initial dwell, and allow at most two switches.

## Where the records are

| Domain | Candidate history (all rounds) | Frozen run record | Extraction harness |
|---|---|---|---|
| Gym 3D | `frozen_rules/3d_candidate_history.json` | `gym_3d_aero/frozen/M5_claude/frozen.json` | `mujoco_v2d8/llm_lab5.py`, `mujoco_v2d8/llm_lab.py` |
| Gym Aero | `frozen_rules/aero_candidate_history.json` | `gym_3d_aero/frozen/M5_claude/frozen.json` | `mujoco_v2d8/llm_lab5.py`, `mujoco_v2d8/llm_lab.py` |
| MuJoCo 2D | `mujoco_v2d8/llm_runs/V2D8_claude/v2d8/state.json` | `mujoco_v2d8/llm_runs/V2D8_claude/frozen.json` | `mujoco_v2d8/run_v2d8.py` |

The MuJoCo 2D run additionally keeps every round's candidates, incumbents, job records, DAgger and
critical-state batches and the full proposer conversations under `mujoco_v2d8/llm_runs/V2D8_claude/`.
