# Counting Islands

Count the islands on an M x N map where 1 is land and 0 is water. Cells are part
of the same island when they connect up, down, left or right.

## The connectivity rule

I worked out the rule from the test cases rather than assuming it. Take the
second one:

    0 0 0 1
    0 0 1 0
    0 1 0 0

The three land cells are on a diagonal and the expected answer is 3, so each is
its own island. If diagonals counted they'd be one island. So diagonals don't
count - it's 4-directional connectivity.

## How I solved it

One pass over the grid. When I hit a land cell I haven't seen yet, that's a new
island: I bump the counter and flood-fill out from it to mark the whole island
as seen. I wrote the flood fill with an explicit queue (BFS). It's O(M*N), which is as good as it gets here since you have to look at every
cell at least once.

## Running it

Only the standard library is needed. Activate the shared environment (see the
top-level README) or use any Python 3:

    python islands.py data/case1.txt        # 2
    python islands.py data/case2.txt        # 3
    python islands.py data/case3.txt        # 2

It also reads from stdin:

    python islands.py < data/case1.txt

The input is the `M N` header and then the matrix:

    3 3
    0 1 0
    0 0 0
    0 1 1

## Tests
    conda activate commit-assignments
    pytest

I test the three given cases plus some edge cases: empty grid, all water, all
land, a diagonal that has to stay separate.
