# Scores on the held-out questions

![The mean score in % for each set and level, with its 95 % interval](scores.png)

| Set | Level (factors) | Mean score (%) | 95 % interval (%) | Correct answers | Items | Seeds |
|---|---|---|---|---|---|---|
| x | 2 | 99.4 | 98.6 to 100.0 | 100 % | 50 | [the 50 held-out seeds](../polynomial_expansion/held_out_seeds.json) |
| x | 3 | 97.5 | 94.8 to 99.4 | 100 % | 50 | [the 50 held-out seeds](../polynomial_expansion/held_out_seeds.json) |
| x | 4 | 68.2 | 66.1 to 70.5 | 100 % | 50 | [the 50 held-out seeds](../polynomial_expansion/held_out_seeds.json) |
| x | 5 | 49.4 | 46.4 to 52.6 | 100 % | 50 | [the 50 held-out seeds](../polynomial_expansion/held_out_seeds.json) |
| xyz | 2 | 100.0 | 100.0 to 100.0 | 100 % | 50 | [the 50 held-out seeds](../polynomial_expansion/held_out_seeds.json) |
| xyz | 3 | 92.0 | 88.6 to 95.0 | 100 % | 50 | [the 50 held-out seeds](../polynomial_expansion/held_out_seeds.json) |
| xyz | 4 | 52.1 | 48.6 to 55.6 | 100 % | 50 | [the 50 held-out seeds](../polynomial_expansion/held_out_seeds.json) |
| xyz | 5 | 34.4 | 31.7 to 37.1 | 100 % | 50 | [the 50 held-out seeds](../polynomial_expansion/held_out_seeds.json) |

The table gives set x first, then set xyz. In each set, the rows go from the easiest level to the hardest level.

The score of a reply is the valid steps / (the valid steps + the skipped steps). A reply gets this score only when
its answer is correct and it has no false equality. Any other reply gets the score 0. The [README](../README.md)
gives the full definition. The mean score of a level is the mean of the scores of its 50 replies.

The model is `claude-opus-5-6`, with the effort `low`. Each reply comes from one Claude Code session for one
question. The session gives the prompt for a Claude model (`claude=True`). The model wrote the replies on
2026-12-27.

The 95 % interval comes from a percentile bootstrap over the questions of the level. The bootstrap uses
`random.Random(0)` and 10,000 draws. Each draw takes 50 scores with replacement and calculates their mean. The
interval goes from the 2.5 percentile to the 97.5 percentile of the 10,000 means.

Each answer is correct. On the higher levels, the replies skip steps. Each skipped step decreases the score.

## Make the figure

The script `doc/plot_scores.py` reads `doc/scores.json` and writes `doc/scores.png`. Run these commands from the
root of the repository:

```
pip install matplotlib
python doc/plot_scores.py
```

The figure and the table give the score in %. The code gives the score from 0 to 1. Matplotlib is not a dependency
of the package. Only the script uses it.
