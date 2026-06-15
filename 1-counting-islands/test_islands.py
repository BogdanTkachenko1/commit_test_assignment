import pytest
from pathlib import Path

from islands import Grid, count_islands, read_grid

DATA = Path(__file__).parent / "data"


def load(name: str) -> Grid:
    return read_grid((DATA / name).read_text())


@pytest.mark.parametrize("name, expected", [
    ("case1.txt", 2),
    ("case2.txt", 3),
    ("case3.txt", 2),
])
def test_cases(name: str, expected: int) -> None:
    assert count_islands(load(name)) == expected


def test_empty() -> None:
    assert count_islands([]) == 0
    assert count_islands(read_grid("0 0")) == 0


def test_all_water() -> None:
    assert count_islands([[0, 0], [0, 0]]) == 0


def test_all_land() -> None:
    assert count_islands([[1, 1], [1, 1]]) == 1


def test_diagonal_cells_are_separate() -> None:
    grid: Grid = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert count_islands(grid) == 3
