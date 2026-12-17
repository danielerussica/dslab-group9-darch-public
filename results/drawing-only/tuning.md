# Drawing-only test: points lost by answering on the page

| Drawer | Version | Tasks | Drawings | Mean loss | 95 % interval | Faithful | Failed grades | Failures |
|---|---|---|---|---|---|---|---|---|
| claude-sonnet | v0 | 5 | 10 | 1.8 | [0.8, 2.8] | 30% | 0 | missing_element 3, other 2, wrong_direction 5, wrong_position 4, wrong_scale 4 |
| claude-sonnet | v1 | 5 | 10 | 2.5 | [0.9, 4.8] | 20% | 0 | missing_element 5, other 1, wrong_direction 5, wrong_position 4, wrong_scale 6 |
| claude-sonnet | v2 | 5 | 10 | 2.2 | [1.3, 3.6] | 50% | 0 | missing_element 3, other 2, wrong_direction 5, wrong_position 3, wrong_scale 3 |
| claude-sonnet | v3 | 5 | 10 | 1.5 | [0.6, 2.6] | 50% | 0 | missing_element 3, other 1, wrong_direction 5, wrong_position 1, wrong_scale 2 |
| glm5.3flash | v0 | 5 | 10 | 2.6 | [1.2, 4] | 50% | 0 | missing_element 4, wrong_direction 4, wrong_position 3, wrong_scale 1 |
| glm5.3flash | v1 | 5 | 10 | 2.0 | [1.2, 2.6] | 50% | 0 | missing_element 2, other 1, wrong_direction 3, wrong_position 3, wrong_scale 2 |
| glm5.3flash | v2 | 5 | 10 | 2.4 | [1.3, 3.6] | 30% | 0 | missing_element 5, other 2, wrong_direction 3, wrong_position 4, wrong_scale 3 |
| glm5.3flash | v3 | 5 | 10 | 1.8 | [1.2, 2.4] | 20% | 0 | missing_element 4, other 2, wrong_direction 1, wrong_position 5, wrong_scale 6 |
| qwen3.8fp8 | v0 | 5 | 10 | 5.2 | [2.4, 8] | 20% | 0 | missing_element 6, nothing_drawn 1, other 1, wrong_direction 3, wrong_position 6, wrong_scale 2 |
| qwen3.8fp8 | v1 | 5 | 10 | 4.8 | [2.4, 7.6] | 30% | 0 | missing_element 7, wrong_direction 2, wrong_position 7, wrong_scale 1 |
| qwen3.8fp8 | v2 | 5 | 10 | 7.6 | [5, 9.8] | 0% | 0 | missing_element 7, nothing_drawn 4, other 1, wrong_direction 6, wrong_position 5, wrong_scale 1 |
| qwen3.8fp8 | v3 | 5 | 10 | 5.1 | [2.4, 7.8] | 10% | 0 | missing_element 8, other 1, wrong_direction 6, wrong_position 3, wrong_scale 2 |

Left out: the text answer scores below 8 on the drawing parts, so the premise (a correct text answer) does not hold:
- 2016_summer task 10: text grade 0.0
