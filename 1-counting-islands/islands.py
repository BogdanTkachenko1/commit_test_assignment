import sys
from collections import deque

Grid = list[list[int]]


def count_islands(grid: Grid) -> int:
    if not grid or not grid[0]:
        return 0

    rows, cols = len(grid), len(grid[0])
    seen = [[False] * cols for _ in range(rows)]
    count = 0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1 and not seen[r][c]:
                count += 1
                flood(grid, seen, r, c)

    return count


def flood(grid: Grid, seen: list[list[bool]], row: int, col: int) -> None:
    """Walk out from (row, col) and mark the whole island as seen (BFS)."""
    rows, cols = len(grid), len(grid[0])
    queue: deque[tuple[int, int]] = deque([(row, col)])
    seen[row][col] = True

    while queue:
        r, c = queue.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1 and not seen[nr][nc]:
                seen[nr][nc] = True
                queue.append((nr, nc))


def read_grid(text: str) -> Grid:
    """Read the 'M N' header and the M*N values after it into a grid."""
    numbers = text.split()
    rows, cols = int(numbers[0]), int(numbers[1])
    values = [int(x) for x in numbers[2:]]
    if len(values) != rows * cols:
        raise ValueError(f"expected {rows * cols} values, got {len(values)}")
    return [values[i * cols:(i + 1) * cols] for i in range(rows)]


def main() -> None:
    if len(sys.argv) > 1:
        text = open(sys.argv[1]).read()
    else:
        text = sys.stdin.read()
    print(count_islands(read_grid(text)))


if __name__ == "__main__":
    main()
