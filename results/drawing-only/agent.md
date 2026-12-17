# Draw-to-solve agent

| Drawer | Rollouts | Geometry (0-10) | 95 % interval | Answer (0-10) | 95 % interval |
|---|---|---|---|---|---|
| claude-sonnet | 6 | 5.72 | [3.38, 8.12] | 7.00 | [5.00, 8.83] |
| glm5.3flash | 6 | 5.30 | [4.63, 5.87] | 5.67 | [2.67, 8.67] |

Geometry: the geometry judge on the final drawing (tasks without a comparable solution layout left out). Answer: baseline/judge.py on the written answer; a failed grade or a missing answer counts 0.
