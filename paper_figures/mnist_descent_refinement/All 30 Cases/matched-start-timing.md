# MNIST matched-start timing

Both methods start from the same 30 saved IRD switch points and use the stationarity tolerance $\rho \leq 0.002$.

| Method | Returned within 1,200 s at tolerance |
| --- | ---: |
| Continued Armijo IRD | 0/30 |
| Archived full-step Iso-Exp IRN | 22/30 (73.3%) |

All 30 November continued-IRD runs reached the wall timer before the remaining descent-step cap. The October Iso-Exp IRN runs used the original 20-update limit and recorded the time to return. They have no per-update timestamps. Eight archived IRN runs returned after the cutoff, so their residuals at 1,200 seconds are blank in the CSV. Across those original IRN runs, 23 reached tolerance and seven capped. One of the 23 successful runs returned after 1,200 seconds.

Both clocks start after the shared descent phase. The continued-IRD clock includes trial steps and checks and excludes setup, warm-up, and saving. The archived IRN time includes Newton solves and retries. The original measurements used an Apple M5 CPU with 16 GiB of memory and one Torch intra-operation and one inter-operation thread.

[Download the 30-case timing CSV](matched-start-timing.csv) · [Source identities](provenance.json)
