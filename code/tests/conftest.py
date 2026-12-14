import pytest

from schedpred import synth


@pytest.fixture(scope="session")
def synthetic():
    """A small synthetic dataset, generated once per test session (in memory only)."""
    return synth.generate(synth.SynthParams(n_population=4_000, n_sample=800, n_min_group=20))
