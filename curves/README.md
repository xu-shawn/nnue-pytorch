# Joint target curves

Tables for `--joint-curve`: the first line holds the |score| band edges, then one row of weights per piece count
(0 to 32) with one column per band. The loader then accepts positions so that they follow the table instead of the
piece-count spline; search-tree samples are not affected.

`q25.txt` and `q50.txt` start from the distribution of the game positions that the nettest recipe (main `2c101a3`)
accepts and move it a quarter and half of the way (cell-wise geometric mean, renormalised) toward the distribution of
positions from fishtest LTC games under the same filters. Scores are the BT4 labels in both.

Share of positions by |score| band, in %:

| | <20 | 20-60 | 60-150 | 150-300 | 300-600 | 600-1200 | 1200+ |
|---|---|---|---|---|---|---|---|
| recipe | 21.7 | 13.4 | 15.1 | 13.0 | 17.8 | 9.4 | 9.6 |
| `q25.txt` | 15.5 | 9.9 | 14.7 | 18.6 | 24.0 | 8.9 | 8.4 |
| `q50.txt` | 10.5 | 7.0 | 13.2 | 24.4 | 29.5 | 8.0 | 7.4 |
| LTC games | 4.3 | 3.3 | 9.3 | 34.8 | 36.4 | 6.0 | 5.9 |

`q50.txt` needs `--joint-curve-max-skip=0.99`. Accepted game positions per position read, relative to the recipe:
1.04 (`q25.txt`) and 0.49 (`q50.txt`), so `--tree-sample-accept` 0.125 and 0.059 keep the recipe's share of
search-tree samples.

## Uniform score distribution

`uniform.txt` and `uniform_per_piece_count.txt` use ten |score| bands of equal width in the label's expected score
(edges 82, 162, 240, 318, 397, 481, 577, 696, 878 for `--out-offset 366 --out-scaling 228`), and keep the share of each
piece count that the recipe (main `9720c33`) delivers.

- `uniform.txt`: the ten bands are equally likely overall; the association between piece count and score is the one in
  the data (the unfiltered stream fitted to both margins).
- `uniform_per_piece_count.txt`: the ten bands are equally likely inside every piece count from 7 up. With 3 to 6
  pieces the labels are tablebase results (balanced or decided only), so those rows are the ones of `uniform.txt`.

Both are meant for `--joint-curve-max-skip=0.99 --decided-score=0` (the table sets the share of decided positions).
Share of positions by band, in %, and accepted game positions per position read relative to the recipe:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | accepted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 40.3 | 11.7 | 7.2 | 5.6 | 5.3 | 5.4 | 4.9 | 4.0 | 3.8 | 12.0 | 1.00 |
| `uniform.txt` | 10.2 | 10.1 | 10.1 | 10.0 | 9.9 | 10.0 | 10.0 | 9.8 | 9.8 | 10.1 | 0.69 |
| `uniform_per_piece_count.txt` | 11.4 | 9.9 | 9.9 | 9.8 | 9.8 | 9.7 | 9.6 | 9.3 | 9.2 | 11.3 | 0.84 |

So `--tree-sample-accept` 0.083 and 0.101 keep the recipe's share of search-tree samples. The delivered distribution
does not depend on `--random-fen-skipping` (under 1% total variation between 3, 1 and 0); with `uniform.txt` and
`--random-fen-skipping=1` the accepted share is 1.44 of the recipe's and the matching `--tree-sample-accept` is 0.173.
