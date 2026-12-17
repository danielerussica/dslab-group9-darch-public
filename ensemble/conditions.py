"""The ensemble conditions: which models propose, which model aggregates, at what temperature.

Every condition makes the same number of calls per task (3 proposals + 1 aggregation), so the
comparison between them is compute-matched. The single-model reference is the baseline answer of
the aggregator model (data/baseline/), which needs no new calls.
"""
from baseline import judge, models

# Proposals sample at 0.7 in both conditions, as in Li et al. 2025 (Sec. 3.1: "Each model is sampled
# with a temperature of 0.7, following the default in (Wang et al., 2024a)"). So the two conditions
# differ only in their proposer models. The paper is not consistent for the aggregator (unstated in
# Sec. 3.1, 0 in Sec. 3.2, 0.7 in Sec. 5); it keeps the baseline temperature 0.2 here.
CONDITIONS = {
    # Self-MoA (Li et al. 2025): the best model three times. Diversity comes only from sampling.
    "self-moa": {
        "proposers": ["glm5.3flash", "glm5.3flash", "glm5.3flash"],
        "proposer_temperature": 0.7,
        "aggregator": "glm5.3flash",
        "aggregator_temperature": 0.2,
    },
    # Mixture-of-Agents (Wang et al. 2024): the top three baseline models, one proposal each.
    "mixed-moa": {
        "proposers": ["glm5.3flash", "qwen3.8", "deepseek"],
        "proposer_temperature": 0.7,
        "aggregator": "glm5.3flash",
        "aggregator_temperature": 0.2,
    },
}


def check() -> None:
    """Fail if a condition names an unknown model or uses the judge model."""
    for name, c in CONDITIONS.items():
        for m in [*c["proposers"], c["aggregator"]]:
            if m not in models.MODELS:
                raise ValueError(f"{name}: unknown model {m}")
            if m == judge.JUDGE_MODEL:
                raise ValueError(f"{name}: {m} is the judge and cannot be a member")
