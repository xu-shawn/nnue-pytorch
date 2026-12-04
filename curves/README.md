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
