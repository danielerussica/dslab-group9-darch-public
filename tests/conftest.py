import pytest

from baseline import models


@pytest.fixture(autouse=True)
def no_cooldown_between_tests(monkeypatch):
    """models.chat shares one cool-down deadline across threads; a test must not inherit another's,
    and a server-error retry must not sleep for real."""
    monkeypatch.setattr(models, "SERVER_ERROR_WAIT_S", 0)
    monkeypatch.setattr(models, "JITTER_S", 0)
    models.start_cooldown(0)
    yield
    models.start_cooldown(0)
