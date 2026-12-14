# Score maps

`--score-map <file>` sends the scores of selected data files through a curve as they are read, before
any skipping, so that data labelled by another teacher comes on the scale the rest of the data has.

A line of the file is

    <file pattern> <piece count> <score>:<mapped score> <score>:<mapped score> ...

The pattern must occur in the data file's path (`*` stands for any text); the first line whose pattern
fits a file decides which lines apply to it. Between two knots the curve is linear, outside them it is
flat. A piece count without a line takes the nearest one. Skip marks (32002) are left alone.

## bt6_to_bt4.txt

Maps the scores of the BT6-1024x24x32h-swa-7000000 relabels onto the distribution of the BT4-tf13tune
scores of the same entries: for each piece count, a score goes to the BT4 score of the same rank. Game
files and search-tree files have their own curves. It was built from the first 5 MB of eight test80
months (May to December 2023, 13.2M entries) and of seven search-tree files (1.1M entries). On other
files (January and February 2024, tree files 012 and 016) the samples the loader accepts from the BT6
files read through the map have the score distribution of the BT4 files:

| share of accepted samples by score band | <20 | 20-60 | 60-150 | 150-300 | 300-600 | 600-1000 | 1000+ |
|---|---|---|---|---|---|---|---|
| game, BT4 labels | 22.9 | 16.7 | 18.2 | 13.4 | 15.7 | 6.9 | 6.2 |
| game, BT6 labels | 42.3 | 14.1 | 10.6 | 7.9 | 10.6 | 5.5 | 9.0 |
| game, BT6 through the map | 22.6 | 16.6 | 18.4 | 13.4 | 15.9 | 6.9 | 6.2 |
| search tree, BT4 labels | 10.7 | 5.1 | 7.3 | 8.9 | 12.4 | 5.5 | 50.1 |
| search tree, BT6 labels | 15.1 | 4.7 | 5.3 | 5.7 | 8.5 | 4.1 | 56.6 |
| search tree, BT6 through the map | 11.0 | 4.9 | 7.2 | 9.0 | 12.3 | 5.5 | 50.1 |
