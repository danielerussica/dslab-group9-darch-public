# Leaderboard (search set; set % = mean of the exam %)

| candidate | set % | per run | per exam | calls | tokens out | truncated | errors | hypothesis |
|---|---|---|---|---|---|---|---|---|
| 000 | 31.9 | [43.1, 34.1, 18.4] | 2016_summer 16.5, 2016_winter 52.0, 2014_summer 27.1 | 60 | 68740 | 5 | 0 | Baseline: one call with all task pages plus the formula sheet, as harness/student.py. |
| 001 | 25.8 | [32.2, 21.3, 23.9] | 2016_summer 22.8, 2016_winter 21.8, 2014_summer 32.8 | 76 | 136644 | 14 | 0 | The model does not see the questions: putting the extracted task text (and introduction text) in the prompt, task pages first, and retrying degenerate outputs with fewer images will turn essays, refusals and garbage loops into answers to the actual sub-questions. |
| 002 | 19.0 | [19.1, 16.0, 21.9] | 2016_summer 28.8, 2016_winter 16.1, 2014_summer 12.1 | 192 | 345742 | 67 | 0 | Hypothesis: answering long questions one small group of numbered sub-questions per call (with retries per part, earlier clean answers passed along) stops a single degenerate sample from zeroing a whole 16-34 % question and gives every sub-question an answer. |
