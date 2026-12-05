# Undervisited Radar

Ranks the Roblox games in a snapshot that are most likely to break
out: the games sitting under 25,000 total visits today that will pass
100,000 visits within the next 30 days.

## How it runs

The program is `main.py` (Python 3, standard library only). For each
`<id>.in` snapshot in the input directory (`/input` by default, or
`$MAKEFUN_INPUT_DIR` / the first argument) it writes `<id>.out` to the
output directory (`/output` by default, or `$MAKEFUN_OUTPUT_DIR` /
the second argument) containing `{"ranked": [...]}` — at most ten
game ids, likeliest breakout first, or an empty list when the week
looks like one where nothing breaks out.

## Approach

Every eligible game is described by twenty features of its 14-day
visit trajectory and engagement: recent visit levels (last day, last
3 and 7 days), log-growth slopes over the whole window and its second
half, week-over-week growth, acceleration, spike and fade ratios,
volatility, rising-day and dead-day counts, leading silent days, the
favorites rate, session length, age, a capped-growth 30-day
projection, and the current daily rate measured against the rate a
breakout would require. Seven further features describe the snapshot
as a whole — platform visit drift overall and split by established
vs. small games, the share of fast growers, mean trend and growth,
and the third-strongest candidate's level — because a rising platform
lifts breakouts with it.

Two models are fitted on the twelve public practice snapshots (2,325
eligible games, 68 breakouts): a binned gradient-boosted tree
ensemble (three seeds of 250 depth-3 trees each) and an
L2-regularised logistic regression, blended 75/25 in probability
space. The fitted parameters ship as `model.json`.

The answer list itself is chosen by expected score: candidate lists
are compared by the DCG-style credit their probabilities imply, and
an empty list wins whenever the probability that nothing breaks out
beats every non-empty option — a week with no breakouts scores only
for an empty answer.

## Validation

Against the kit's own checker the program passes all thirteen public
cases: the worked example at 1.0000 and the twelve practice snapshots
at 1.0000 except p02 (0.7654) and p05 (0.8539), all above their 0.4
bar. Honest leave-one-snapshot-out cross-validation of the identical
pipeline (retrain on eleven snapshots, predict the twelfth) gives a
mean score of 0.559 with 9 of 12 folds at or above 0.4 — the
in-sample numbers above are not the estimate to trust. Two runs over
the practice set produce byte-identical output; a single snapshot
takes about a tenth of a second.

## License

MIT — see `LICENSE`.
