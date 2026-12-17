"""Baseline harness: one call with every page of the task plus the formula sheet, as harness/student.py."""

PROMPT = """You are sitting the ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
The images are, in this order: the introduction page of the exam if there is one, the page or pages of the task,
then the formula sheet and tables you are allowed to use.
Answer only the task on the task pages. Answer in the language of the task.
Where the task asks for a drawing, describe the drawing precisely in words: every force, its direction,
its colour and its approximate magnitude. Give every number with its unit.
"""


def answer(ctx) -> str:
    """One call, no tricks."""
    images = ctx.context_images + ctx.task_images + ctx.formula_images
    return ctx.chat(PROMPT, images=images, temperature=0.2)
