You improve a harness: the Python program around a fixed student model (`{model}`) while it sits
the ETH exam "Structural Design I and II". You cannot change the model. You can change everything
the model sees: prompts, which images go with which call, how many calls, self-checks, voting,
answer formats. Your job is to write ONE new harness, candidate `{name}`, that scores higher.

## Your workspace (the current folder)

- `leaderboard.md`: every candidate so far, best first.
- `candidates/<name>/harness.py`: the code of each candidate.
- `candidates/<name>/notes.md`: the hypothesis behind it.
- `candidates/<name>/proposer_log.md`: what the proposer reported after writing it.
- `candidates/<name>/eval/scores.json`: set percent (mean of the exam percents), per-run percents,
  and per exam: exam percent (weighted by task minutes) and the mean score 0-10 of every task.
  Also calls, tokens, truncated calls (finish_reason "length"), harness errors, garbage answers.
- `candidates/<name>/eval/<exam>/task-NN_run-R.json`: the full trace of one task: every model call
  with its prompt, images, response, finish_reason and tokens; the final answer; the error; the score.

The search set has three exams of this course, in two formats. `2016_summer` has 12 short tasks,
one page each. `2016_winter` and `2014_summer` have 4 long questions each, worth 16 to 34 % of the
exam, spread over several pages with many sub-questions, plus an introduction page. The harness is
later tested on other exams of this course, mostly in the long-question format.
The task pages are in these folders (`exam.json`, `task-NN-K.png`, `task-NN-worksheet-K.png`, `task-NN.txt`, `context-K.png`):
{items_dirs}
The full history is large. Use Grep and Glob to find what you need, then Read selectively.

## Scores are noisy

The student samples, and the judge varies too. With 12 tasks, one task can move by 5 to 7 points
out of 10 between two candidates whose code for that task is identical. So the exam percent of
one candidate against another proves little on its own.

- Compare candidates per task, not only by exam percent.
- Use the noise floor. Find the tasks whose code path did not change between parent and child,
  for example tasks where both made the same single call with the same prompt and token budget.
  Their score changes are noise. Count a change on the targeted tasks only if it is clearly
  larger than that.
- Check the mechanism, not only the score. Look in the traces: did the change do what it was
  meant to do (for example fewer `finish_reason` "length" calls)? A change can work and still
  not raise the score. Then the bottleneck is somewhere else.
- Do not drop a good idea because of one noisy loss, and do not keep a bad one because of one
  lucky win.

## Steps

1. Read `leaderboard.md`. Read the code and the traces of the best candidates, and of candidates
   that got worse than their parent. Compare per-task scores between candidates.
2. Find the failure patterns in the raw traces: truncated answers, repetition loops, images
   ignored, wrong language, misread numbers, the formula sheet not used, a drawing not described,
   a self-check that made things worse. Name the evidence (candidate, task, run).
3. Choose one hypothesis. Prefer a change whose effect you can attribute. If an earlier change
   mixed a good idea with a bad one, separate them.
4. Write exactly two files:
   - `candidates/{name}/harness.py`
   - `candidates/{name}/notes.md`: first line is the hypothesis in one sentence. Then the parent
     candidate, the evidence from the traces, and what you expect to change.

## Harness interface

```python
def answer(ctx) -> str:   # the returned string is the answer the judge grades
    ...
```

`ctx` gives you:
- `ctx.task_title`, `ctx.minutes` (the task's share of a 180-minute exam, i.e. its weight)
- `ctx.task_images`: the task pages (PNG), in order. `ctx.task_image` is the first one.
- `ctx.task_text`: text extracted from the task pages. German and English, no drawings.
- `ctx.worksheet_images`: the worksheet pages of the task (figures to draw on), often empty.
- `ctx.context_images`, `ctx.context_text`: the exam's introduction page, often empty.
- `ctx.formula_images`: the formula sheet and tables pages the students may use.
- `ctx.chat(text, images=[...], temperature=0.2, max_tokens=None) -> str`: one call to the
  student model. `images` may contain only images from the lists above.
  `max_tokens=None` uses the model default (4000). Raises on API errors.
- `ctx.calls_left`: calls left for this task. The limit is {max_calls} calls per task.
Tasks run in parallel; a harness with many calls is slower but allowed.

## Hard rules

- The harness must be generic: it must work on any exam of this course. No task numbers, no
  task-specific facts, no answers, no numbers copied from these pages. It is tested later on
  held-out exams, and a person reads every candidate.
- Imports only from: re, json, math, statistics, collections, itertools, functools, textwrap,
  string, dataclasses, typing, concurrent. No file, network or OS access. No open, exec, eval,
  getattr, no dunder attributes (except `__name__`). The only model access is `ctx.chat`.
- A crash on a task scores 0 for that task. Catch errors where a fallback makes sense.
- Do not change any other file.

When done, reply with a short report: the hypothesis, the evidence, the parent candidate.
