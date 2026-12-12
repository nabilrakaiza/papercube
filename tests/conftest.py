import pytest

from papercube.bfs import build_distance_table


@pytest.fixture(scope="session")
def table():
    """The full BFS distance table, built once per test session (slow)."""
    return build_distance_table()
