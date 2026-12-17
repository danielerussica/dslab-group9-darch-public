# Open models on ETH Structural Design exams

How far do today's open models get on real architecture exams, and how much does a well-built harness add?

This is the code of Group 9 (Department of Architecture, D-ARCH) of "The AI Scientist: ETH benchmark & harness for
frontier models", Data Science Lab 2026, ETH AI Center. The benchmark has 16 Structural Design exams (2010 to 2016)
with 71 tasks. An open judge model grades every answer from 0 to 10 against the official solution.

**The exams are not in this repository.** They belong to their authors at ETH Zurich. The repository has the code,
the page maps and the aggregate scores.

## Results

Score: percent of points, the mean over 16 exams and 3 runs. 60 % is a pass (grade 4) on our linear scale.

| Setup | Score | 95 % interval | ETH grade |
|---|---|---|---|
| Self-MoA (3 × GLM 5.3 Flash, then one aggregation) | 67.8 | [61.6, 73.9] | 4.4 |
| Mixed MoA (GLM 5.3 Flash, Qwen 3.8, DeepSeek V4.1 Flash) | 63.3 | [57.4, 69.2] | 4.2 |
| GLM 5.3 Flash, the best single model | 54.8 | [49.2, 60.4] | 3.7 |

![Scores of the ensembles and the best single model](results/ensemble/plots/ensemble.png)

- **Baseline:** no single model passes. All nine models are in
  [results/baseline/leaderboard.md](results/baseline/leaderboard.md), the intervals in
  [results/baseline/stats.md](results/baseline/stats.md).
- **Harness search:** a harness written by a coding agent for Qwen 3.6 raised its score on unseen exams from 26.0 %
  to 38.4 % (+12.4 points, 95 % interval [3.4, 20.9]). The gain did not carry over: no clear effect on DeepSeek and Qwen 3.8, and a loss on Gemma 4.
  See [the figure](results/metaharness/2026-11/transfer.png) and
  [the winning harness](results/metaharness/2026-11/qwen3.6/search/candidates/005/harness.py).
- **Drawing:** models that put a correct text answer on the exam page as a drawing lose 1.6 to 4 of 10 points.
  See [results/drawing-only/measure.md](results/drawing-only/measure.md).

### The drawing agent at work

The agent solves a task by drawing on the page, one tool call at a time. In both videos a blank grid replaces the
exam page. The previews are sped up; click one for the full video.

**One rollout in our viewer** (GLM 5.3 Flash): the sheet on the left, the thoughts and tool calls on the right.

[![One rollout in the viewer](results/drawing-only/rollout-viewer.gif)](results/drawing-only/rollout-viewer.mp4)

**46 rollouts at once** (GLM 5.3 Flash, one per drawing task). The scores of this run are not in the tables above.

[![A wall of 46 drawing rollouts](results/drawing-only/drawing-wall.gif)](results/drawing-only/drawing-wall.mp4)

**Limits.** The judge is a model and makes mistakes: it gave full marks to some answers that only copy the task or
refuse it. The exams are public, so they can be in the training data of any model. The benchmark covers structural
design only, not architecture as a whole.

## Layout

| Folder | Content |
|---|---|
| [baseline/](baseline/README.md) | renders the exams, calls the models, judges, scores, plots |
| [ensemble/](ensemble/README.md) | Mixture-of-Agents and Self-MoA on the same exams |
| `metaharness/` | the harness search, the held-out test and the transfer test |
| `drawing/` | models that draw on the exam page, a drawing agent, and a geometry judge in code |
| `results/` | aggregate scores, plots, and the harness code that the search wrote |
| `tests/` | unit tests; they need no network and no exam data |

[MODELS.md](MODELS.md) lists the model endpoints and what each model can read.

## Setup

Python 3.10 or newer. Run every command from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
cp .env.example .env      # then fill in the key and the base URL
```

The models run on the Swiss AI serving platform at CSCS, which needs an API key. `baseline/models.py` holds the model
names. Any OpenAI-compatible endpoint that serves them works.

## Exam data

The exams, solutions, model answers and judge reasons are not included. The code expects the exam files in `data/`.
[baseline/README.md](baseline/README.md#step-1-render-an-exam) describes the format, so you can use it with your own exams.

`data/` and `items/` are git-ignored. Do not commit exam material to them.

## Run the experiments

**Baseline**, for one model and one exam ([all steps](baseline/README.md)):

```bash
python3 -m baseline.student --model gemma4 --exam 2010_spring --runs 3
python3 -m baseline.judge --model gemma4 --exam 2010_spring
python3 -m baseline.score --exam 2010_spring
```

**Ensembles** ([details](ensemble/README.md)):

```bash
python3 -m ensemble.run_all --runs 3
```

**Harness search**, a small version of [Meta-Harness](https://arxiv.org/abs/2603.28052). A harness is one Python file
with `answer(ctx) -> str`. In each iteration a Claude Code agent reads the earlier candidates, their traces and
scores, and writes a new one. The loop scores it on the search exams.

```bash
python3 -m metaharness.search --run 2026-11 --model qwen3.6 --iterations 20 --patience 5 --proposer-model opus
python3 -m metaharness.report select --run 2026-11 --model qwen3.6 --top 4 --runs 3
python3 -m metaharness.report test --run 2026-11 --model qwen3.6 --runs 3
python3 -m metaharness.report transfer --run 2026-11 --model qwen3.6 --solver gemma4 --runs 3
```

| Set | Exams | Used for |
|---|---|---|
| search | 2016 summer, 2016 winter, 2014 summer | the score the agent improves |
| validation | 2012 winter, 2011 summer, 2010 summer | picks the winner among the top candidates |
| test | 2013 summer, 2011 winter, 2012 summer, 2013 winter, 2014 winter | one final number |

The agent has file tools only. It cannot read `data/`, so it never sees the validation and test exams, the solutions
or the judge's reasons.

**Drawing.** The docstrings of `drawing/run.py` (drawing a given answer) and `drawing/agent_run.py` (the agent that
draws to solve) list the steps. Both need finished baseline answers and grades.

## Authors

Daniele Russica and Nico Jungck, ETH Zurich.

## Licence

The code is under the [MIT licence](LICENSE). The licence does not cover the exams.
