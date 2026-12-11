# Recorded MNIST results

## Descent and refinement

The [all-case report](descent-refinement-all-cases.pdf) is the original 31-page PDF with a cover and one page per case. It shows the clean and noisy images, final reconstructions, residual histories, and terminal outcomes for all 30 targets. The [outcomes CSV](descent-refinement-outcomes.csv) gives all 90 pipeline outcomes and the unrounded scalar values. RMSE uses unclipped normalized pixels against the clean image. The objective uses the noisy datum.

| Paper figure | Notebook case | PDF page |
| --- | ---: | ---: |
| 11 · Digit 1 | 5 | [6](descent-refinement-all-cases.pdf#page=6) |
| 12 · Digit 8 | 27 | [28](descent-refinement-all-cases.pdf#page=28) |
| 13 · Digit 0 | 3 | [4](descent-refinement-all-cases.pdf#page=4) |

## Matched-start timing

The [timing summary](matched-start-timing.md) explains the comparison from 30 shared IRD switch points. The [per-case timing CSV](matched-start-timing.csv) gives the observed cutoff and return values.

[Run a case in the notebook](../../../mnist.ipynb) · [Source identities](provenance.json)
