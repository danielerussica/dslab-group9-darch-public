# Baseline

The baseline answers one question: how well does each open model do on each exam with no harness?
Each model answers each task in one call, and a judge grades each answer against the official solution.

Everything the baseline needs is in this folder. `metaharness/` builds on it.

| Step | Command | Input | Output |
|---|---|---|---|
| 1. Render | `python3 -m baseline.exams [exam ...]` | exam PDFs, `exams.json` | task pages in `items/<exam>/` or `data/items/<exam>/`, solution pages in `data/solutions/<exam>/` |
| 2. Student | `python3 -m baseline.student --model M --exam E` | task pages | `data/baseline/answers/<model>/<exam>/task-NN_run-R.json` |
| 3. Judge | `python3 -m baseline.judge --model M --exam E` | answers, solution pages | `data/baseline/grades/<exam>/<model>_run-R.json` |
| 4. Score | `python3 -m baseline.score --exam E` | grade files | a table, and `data/baseline/grades/<exam>/summary.json` |
| 5. Plots | `python3 -m baseline.plots` | grade files, `task_categories.json` | PNG files in `results/baseline/plots/`, PDF files in `docs/report/figures/` |
| 6. Statistics | `python3 -m baseline.stats [--seed S] [--boot B]` | grade files of the baseline and the ensembles | `results/baseline/stats.{json,md}`, table rows in `docs/report/tables/` |

| File | Job |
|---|---|
| `exams.json` | the exam list: page maps, minutes and the held-out flag of every exam |
| `exams.py` | the path rules, and the renderer for step 1 |
| `models.py` | the model names and the call to the Swiss AI endpoint |
| `prompt.txt`, `prompt_sd34.txt` | the student prompts of the two courses |
| `task_categories.json` | the kind of each sub-question (drawing, calculation, conceptual) and the weights per task |
| `stats.py` | step 6: mean with its 95 % Student t interval over the 16 exam means (the overall plot uses it too), variance decomposition (descriptive), cluster bootstrap over exams (sensitivity check) |

## Where files go

Two rules decide where a file goes:

1. The Meta-Harness proposer may read the task pages of the search exams, and nothing in `data/`. So the task pages of public exams go to `items/`.
2. Held-out exams must not be in `items/` or `results/` (contamination). So their task pages go to `data/items/`.

`exams.py` applies these rules from the `heldout` flag in `exams.json`. No command takes a path flag.
Answers and grades of every exam go to `data/baseline/`. Only score tables go to `results/baseline/`.

## Run the whole baseline

```bash
python3 -m baseline.exams
# model:cap, the token caps of the current results
for spec in gemma4:16000 qwen3.8:16000 qwen3.5:16000 qwen3.6:16000 deepseek:4000 mistral:4000 \
            glm5.3flash:24000 apertus70b:16000 apertus8b:16000; do
  model=${spec%%:*}; cap=${spec#*:}
  for exam in $(python3 -c "import json; print(' '.join(json.load(open('baseline/exams.json'))['exams']))"); do
    python3 -m baseline.student --model $model --exam $exam --runs 3 --max-tokens $cap
    python3 -m baseline.judge --model $model --exam $exam
  done
done
```

The caps in the loop are the caps of the current results. For `qwen3.8` and `glm5.3flash`, `OPTIONS` in
`models.py` sets the same cap, so their `--max-tokens` has no effect (see Step 2).

There are 16 exams with 71 tasks: 12 exams of Tragwerksentwurf I + II and 4 exams of Tragwerksentwurf III + IV.
71 tasks × 9 models × 3 runs give 1917 student calls and 1917 judge calls. The `RCP-AIaaS` models, which include
the judge, are limited to 15 requests per minute, so the judge alone takes at least 128 minutes.

Kimi (`kimi` in `models.py`) is not in the loop. It thinks before every answer, no setting stops that, and on exam
tasks the thinking uses the whole token budget, so the answer is empty. See `MODELS.md`.
Activate `.venv` first: the code needs Python 3.10 or later.
You can stop and restart the loop at any time, because both steps skip finished work.

## Step 1: render an exam

The exam PDFs are not in this repository.
The exam folder in `data/` holds:

- `*_task.pdf`: the task pages, in the order the students got them.
- `*_solution.pdf`: the official solution. Only the judge sees it.
- `*_formulae.pdf`: the formula sheet. Every page of it is sent with every task. We have none for Tragwerksentwurf III + IV.
- `*_worksheet.pdf` (optional): the sheets with figures that the students draw on.

`exams.json` has one entry per exam:

```json
"2010_spring": {"folder": "exams_tragwerksentwurf-I-II_2010-2016/01_2010_spring", "heldout": false, "context_pages": [], "tasks": [
  {"n": 1, "title": "Bögen / Arches", "minutes": 30, "pages": [2], "solution_pages": [1, 2, 3], "worksheet_pages": [1]}
]}
```

- `folder` is relative to `data/`.
- `pages`, `solution_pages` and `worksheet_pages` list every page of the task, in order. Two tasks never share a page.
- `minutes` is the task weight. For an exam that gives %, use the % of a 180-minute exam (40 % → 72).
- `context_pages` is the introduction page of the exam, from the task PDF. Add `context_pdf` if it is in another PDF.
- `heldout: true` renders the task pages to `data/items/`. Set it for every exam that the Meta-Harness uses for val or test.
- `course` is a key of `courses` in `exams.json`: `sd12` (Tragwerksentwurf I + II) or `sd34` (III + IV). It picks the
  student prompt (`prompt.txt` or `prompt_sd34.txt`) and the course name in the judge prompt.
- `formulae: false` says that the exam folder has no formula sheet. The renderer fails if the flag and the folder disagree.

Exam names are unique across courses. The III + IV exams have the prefix `sd34_`. The III + IV folder `03_2015_winter` is not in `exams.json`, because it has a solution but no task. The 2016 exam colloquium of Tragwerksentwurf I is not in it either, because it reuses tasks of `2014_summer` and `2016_winter`.

To add an exam, write its entry and run `python3 -m baseline.exams <exam>`. A new render replaces the old one completely.

## Step 2: run the student

```bash
python3 -m baseline.student --model gemma4 --exam 2010_spring --runs 3
```

Options: `--temperature` (default 0.2), `--max-tokens` (default 4000). Short model names are in `models.py`.
Only vision models make sense here, see `MODELS.md`.

`OPTIONS` in `models.py` can set the cap of a model, and then `--max-tokens` has no effect. Each answer file
records the cap that it used. The baseline answers used 16000 tokens, except `glm5.3flash` (24000, set in
`OPTIONS`) and `deepseek` and `mistral` (4000).

Each task gets one call. The call sends `prompt.txt` and these images, in this order: the introduction page, the task pages, the
worksheet pages of the task, and the formula sheet. Files with a null `error` are skipped on rerun.
Error files and unreadable files are done again.

## Step 3: run the judge

```bash
python3 -m baseline.judge --model gemma4 --exam 2010_spring
```

The judge is the open model `qwen3.5`. Its prompt remains the same throughout all experiments. For each answer it gets the task text, the official solution pages as images plus their text, and the student's answer. It replies with an integer from 0 to 10, a garbage flag and one sentence of reason. It prints scores only, because reasons quote the solution.

```json
{
  "model": "gemma4", "run": 1, "judge": "qwen3.5", "prompt_sha": "1a2b3c4d", "date": "2026-11-04",
  "tasks": {"1": {"score": 6, "garbage": false, "reason": "..."}},
  "failed": {"2": "RuntimeError: the student call failed: HTTP 500"}
}
```

- `prompt_sha` identifies the judge prompt. When you change the rules in `judge.py`, the value changes.
- Grades already in a file are kept, so a stopped judge continues where it stopped. A file graded by another judge is never extended: the judge stops with an error. Re-grade into a new folder with `python3 -m metaharness.rejudge`.
- `failed` lists tasks with no grade. Run the student and the judge again to fill them. Until then they count as 0.
- The judge does not notice a new answer. If you redo an answer, delete that model's grade file for that run.

## Step 4: read the scores

```bash
python3 -m baseline.score --exam 2010_spring
```

It prints one row per model and run: percent, ETH grade, garbage count and the score of each task. It also writes
`summary.json` next to the grade files. Exam percent is the minute-weighted share of points. The ETH grade is linear,
`1 + 5 × percent / 100`, so 60 % is a 4. This is our own convention, not the chair's.

`python3 -m baseline.score --all` writes the leaderboard to `results/baseline/leaderboard.csv` and `leaderboard.md`.
A model's score is the mean over its exams, so every exam counts the same. The leaderboard, `plots.py` and the
report all use this score.

## Kinds of task

`task_categories.json` is a classification of every sub-question into one of three kinds, by what it mostly asks for:

- `drawing`: a shape or a diagram. Examples: the form of an arch or a cable, a qualitative force flow, a force diagram or Cremona plan, a sketch of a bracing.
- `calculation`: a number. Examples: a load, a reaction, a force where the method is free, a size, a check.
- `conceptual`: text or a choice. Examples: an explanation, multiple choice, true or false, "is it statically determinate?".

The judge grades whole tasks, not sub-questions. So the sub-questions of a task have equal weight, except in two
tasks whose sheets give their own shares (2011_summer task 3 and 2013_summer task 3). For each task, `weights`
gives the share of each kind, and the shares sum to 1. The `rules` field in the file lists how we decided the
borderline cases. The most important rule: a task that asks for a graphic method counts as a drawing, even if
forces follow from it, because the judge looks for the diagram.

A "pure" task has one weight of 0.8 or more. 42 of the 71 tasks are pure: 22 drawing, 10 calculation, 10 conceptual.

## Step 5: plots

```bash
python3 -m baseline.plots          # add --show to open the plots in a window
```

It prints the numbers and writes three bar plots, each as PNG to `results/baseline/plots/` and as PDF to
`docs/report/figures/`. The best models are sorted by performance from left to right.

- `overall`: the score per model. The whiskers show the 95 % Student t interval over the 16 exam means. They come
  from `stats.analyse`, so they give the same numbers as the report tables.
- `categories`: the score per model and kind of task, on all tasks. Each task counts with its weights. No whiskers.
- `pure_categories`: the same, on the pure tasks only. Each pure task counts fully for its kind. No whiskers.

The overall score is the leaderboard score of Step 4, with each task the mean of its three runs. In the category
plots, the weight of a task is minutes / exam minutes, times its weight for the kind of task. The printed table
gives their intervals: ± 1.96 analytic standard errors, with the tasks taken as independent.

Known limits of the kinds of task:

- 15 of the 22 pure drawing tasks come from Tragwerksentwurf III + IV. All 10 pure calculation tasks come from I + II.
  So the kind of task and the course are mixed up.
- Some conceptual tasks are true or false. A guess is right half the time.
- Each kind has only 10 to 22 pure tasks, so the scores per kind are uncertain.
