# Ensemble

The ensemble asks one question: do several open models that solve a task together beat the best single model?
It uses Mixture-of-Agents (MoA, Wang et al. 2024) and Self-MoA (Li et al. 2025). Three proposer models each answer the task. Then one aggregator model reads the task and the three answers and writes the final answer.
The judge grades only the final answer.

This folder builds on `baseline/`.
The exams, the student prompt, the model calls, the judge and the scoring are the baseline ones, unchanged.
So every ensemble grade is comparable with the baseline leaderboard.

## Conditions

Both ensemble conditions make 4 calls per task: 3 proposals and 1 aggregation. So the comparison is compute-matched.
A failed aggregation is retried (see below), so a task can take up to 6 calls.

| Condition | Proposers | Proposer temperature | Aggregator | Calls per task |
|---|---|---|---|---|
| single | – | 0.2 | `glm5.3flash` (the baseline answer) | 1 |
| `self-moa` | `glm5.3flash` ×3 | 0.7 | `glm5.3flash` | 4 |
| `mixed-moa` | `glm5.3flash`, `qwen3.8`, `deepseek` | 0.7 | `glm5.3flash` | 4 |

- **single** is the reference. It needs no new calls: its answers and grades are in `data/baseline/`.
- **self-moa** tests whether the best model alone is enough (Self-MoA, Li et al. 2025). Its only diversity comes from sampling.
- **mixed-moa** tests whether different models help (ReConcile, Chen et al. 2024). These are the top 3 models of the baseline leaderboard.
- Both conditions sample the proposals at temperature 0.7, as Li et al. 2025 do for MoA and Self-MoA (Sec. 3.1, after Wang et al. 2024). So the conditions differ only in their proposer models.
- The aggregator uses 0.2, the baseline temperature. The paper is not consistent here: no value in Sec. 3.1, 0 in Sec. 3.2, 0.7 in Sec. 5.
- `qwen3.5` is never a member, because it is the judge.

`conditions.py` holds the conditions. `conditions.check()` stops a run that names an unknown model or the judge.

## Steps

| Step | Command | Output |
|---|---|---|
| 1. Render | `python3 -m baseline.exams` (once, shared with the baseline) | task pages, solution pages |
| 2. Student | `python3 -m ensemble.student --condition C --exam E --runs 3` | `data/ensemble/answers/<condition>/<exam>/task-NN_run-R.json` |
| 3. Judge | `python3 -m ensemble.judge --condition C --exam E` | `data/ensemble/grades/<exam>/<condition>_run-R.json` |
| 4. Score | `python3 -m baseline.score --all --grades data/ensemble/grades --out results/ensemble` | `results/ensemble/leaderboard.md` |

| File | Job |
|---|---|
| `conditions.py` | the proposers, the aggregator and the temperatures of each condition |
| `aggregate.txt` | the aggregator prompt. It names no model, so the aggregator cannot favour one. |
| `student.py` | step 2: the proposals run in parallel, then the aggregation |
| `judge.py` | step 3: `baseline.judge.grade_student` with the ensemble folders |
| `run_all.py` | steps 2–4 for all exams, conditions and runs in one process, with repair passes |

An answer file has the same fields as a baseline answer. The `response`, `error` and token fields come from the aggregator call.
The file also keeps `proposals` (every proposer's reply), `aggregate_prompt`, `aggregate_failed_attempts`, `calls` and `tokens_total`.

- **Failed proposal:** it is retried, up to 3 attempts in all. Earlier attempts stay in the proposal's `failed_attempts`. A proposal that fails all 3 attempts is dropped, and the aggregator works with the others.
- **Cut-off proposal:** a proposal that has text but stopped at the token cap gets `truncated: true`. The aggregator prompt labels it "cut off at the length limit; it may be incomplete".
- **Failed aggregation:** it is retried with the same proposals and the same prompt, up to 3 attempts in all. Earlier attempts stay in `aggregate_failed_attempts`.
- **Cut-off final answer:** `truncated: true` at the top level of the file.
- **Total failure:** if all proposals fail, or all 3 aggregation attempts fail, the file gets an `error`. The next run tries the task again.

## Run everything

```bash
source .venv/bin/activate
nohup python3 -m ensemble.run_all --runs 3 --workers 8 --judge-workers 3 > data/ensemble/run_all.log 2>&1 &
```

- One pool of workers answers the task runs of all exams and both conditions. All run-1 jobs go first, then run 2, then run 3, and within a run the longest tasks go first. The order does not change any answer.
- The judge grades a run of an exam and condition as soon as all answers of that run are written, in its own pool.
- After a pass, answers with an `error` and failed grades are redone in the next pass, after a 10-minute wait, up to `--passes` passes (default 3).
- You can stop and restart the command at any time, because it skips finished answers and grades.
- At the end it writes `results/ensemble/leaderboard.{md,csv}` and `results/ensemble/run_stats.json` (counts of calls, tokens, retries and cut-off answers; no answer text).

71 tasks × 3 runs × 4 calls × 2 conditions give at least 1704 student calls, plus retries, and 426 judge calls.
`glm5.3flash`, `deepseek` and the judge are `RCP-AIaaS` models. They share a limit of 15 requests per minute,
so the full run takes about one day. `ensemble.student` and `ensemble.judge` run one exam and condition at a time.

## Where files go

The rules of `baseline/README.md` apply. Answers and grades go to `data/ensemble/`. Only score tables and `run_stats.json` go to `results/ensemble/`.
