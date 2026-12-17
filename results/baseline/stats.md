# Score statistics: 16 exams, 3 runs each

Scores in percentage points (pp). Mean: equal-weight mean of the exam means. t interval: 95 %, df = 15, over the exam means. Bootstrap: 95 % percentile, 10000 replicates resampling exams, seed 20261129.

| Model | Mean (pp) | SD of exam means (pp) | 95 % t interval | 95 % bootstrap interval |
|---|---|---|---|---|
| glm5.3flash | 54.8 | 10.5 | [49.2, 60.4] | [50.0, 60.0] |
| qwen3.8 | 36.0 | 10.6 | [30.3, 41.7] | [31.2, 41.3] |
| deepseek | 33.7 | 7.6 | [29.7, 37.8] | [30.0, 37.2] |
| qwen3.6 | 25.5 | 12.3 | [19.0, 32.0] | [19.8, 31.4] |
| qwen3.5 | 23.7 | 19.0 | [13.6, 33.8] | [15.0, 32.9] |
| gemma4 | 19.3 | 9.6 | [14.1, 24.4] | [14.7, 23.8] |
| mistral | 13.0 | 6.2 | [9.7, 16.3] | [10.1, 16.2] |
| apertus8b | 12.4 | 23.7 | [-0.3, 25.0] | [2.2, 24.6] |
| apertus70b | 2.9 | 7.7 | [-1.2, 7.0] | [0.5, 7.0] |
| self-moa | 67.8 | 11.6 | [61.6, 73.9] | [62.2, 73.2] |
| mixed-moa | 63.3 | 11.1 | [57.4, 69.2] | [58.1, 68.6] |

## Variance decomposition (descriptive, no intervals)

One-way random-effects ANOVA of the run scores, exam as the group, method of moments. Between-exam variance: raw estimate (MS_B - MS_W) / R, negative values kept. SD n/a where the raw estimate is negative.

| Model | Mean (pp) | Between-exam var., raw (pp²) | Between-exam SD (pp) | Within-exam (run) var. (pp²) | Within-exam (run) SD (pp) | SS_B | MS_B | SS_W | MS_W |
|---|---|---|---|---|---|---|---|---|---|
| glm5.3flash | 54.8 | 75.4 | 8.7 | 102.8 | 10.1 | 4936.1 | 329.1 | 3288.8 | 102.8 |
| qwen3.8 | 36.0 | 97.6 | 9.9 | 46.9 | 6.9 | 5096.3 | 339.8 | 1501.6 | 46.9 |
| deepseek | 33.7 | 45.4 | 6.7 | 37.3 | 6.1 | 2604.5 | 173.6 | 1194.4 | 37.3 |
| qwen3.6 | 25.5 | 134.9 | 11.6 | 46.3 | 6.8 | 6766.3 | 451.1 | 1483.1 | 46.3 |
| qwen3.5 | 23.7 | 340.3 | 18.4 | 58.3 | 7.6 | 16189.4 | 1079.3 | 1864.4 | 58.3 |
| gemma4 | 19.3 | 63.2 | 7.9 | 89.6 | 9.5 | 4185.3 | 279.0 | 2866.3 | 89.6 |
| mistral | 13.0 | 35.1 | 5.9 | 11.4 | 3.4 | 1750.9 | 116.7 | 363.2 | 11.4 |
| apertus8b | 12.4 | 541.4 | 23.3 | 67.2 | 8.2 | 25372.6 | 1691.5 | 2149.6 | 67.2 |
| apertus70b | 2.9 | 49.1 | 7.0 | 28.8 | 5.4 | 2640.1 | 176.0 | 923.1 | 28.8 |
| self-moa | 67.8 | 117.1 | 10.8 | 51.2 | 7.2 | 6039.7 | 402.6 | 1639.1 | 51.2 |
| mixed-moa | 63.3 | 93.2 | 9.7 | 90.2 | 9.5 | 5548.5 | 369.9 | 2886.7 | 90.2 |
