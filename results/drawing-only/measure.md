# Drawing-only test: points lost by answering on the page

| Drawer | Version | Tasks | Drawings | Mean loss | 95 % interval | Faithful | Failed grades | Failures |
|---|---|---|---|---|---|---|---|---|
| claude-opus | v3 | 13 | 39 | 1.59 | [0.51, 2.74] | 13% | 0 | missing_element 20, nothing_drawn 1, other 3, wrong_direction 17, wrong_position 22, wrong_scale 10 |
| claude-sonnet | v3 | 13 | 39 | 1.95 | [1.21, 2.69] | 23% | 0 | missing_element 24, other 3, wrong_direction 17, wrong_position 19, wrong_scale 8 |
| deepseek | v3 | 13 | 39 | 3.95 | [2.18, 5.85] | 10% | 0 | missing_element 29, nothing_drawn 2, other 7, wrong_direction 20, wrong_position 25, wrong_scale 6 |
| glm5.3flash | v3 | 13 | 39 | 2.1 | [0.79, 3.54] | 26% | 0 | missing_element 18, nothing_drawn 1, other 4, wrong_direction 16, wrong_position 16, wrong_scale 6 |
| qwen3.8fp8 | v3 | 13 | 39 | 2.92 | [1.49, 4.46] | 31% | 0 | missing_element 20, nothing_drawn 4, other 2, wrong_direction 15, wrong_position 15, wrong_scale 5 |

Left out: the text answer scores below 8 on the drawing parts, so the premise (a correct text answer) does not hold:
- 2010_spring task 1: text grade 0.0
- 2010_spring task 3: text grade 0.0
- 2010_summer task 3: text grade 0.0
