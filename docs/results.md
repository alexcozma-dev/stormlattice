# Results: the birth model on the test days

**At 30-60 min on 31 held-out test days, the 1% of blocks the birth model ranks highest held 16.7% (95% 14.0-19.7) of new storms; climatology's top 1% held 3.1%.** ROC AUC: model 0.881, climatology 0.622. Brier skill vs climatology: 0.002 (0.002-0.003) (small by nature for events this rare: about 4 in 10,000 rows).

Written by `scripts/evaluate.py` on 2026-12-01T06:40:22Z (commit `ced1d37ad7f3b82a37dbb0983061f078bdf503c3-dirty`). 31 test days, held out: nothing was fitted or tuned on them.

Ranking. Every number in this table: 31 test days, held out.

| Leads | Rows | Births | ROC AUC, model | ROC AUC, climatology | Births in the model's top 1% of rows (lift) | in climatology's top 1% (lift) | in the model's top 5% (lift) | in climatology's top 5% (lift) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| core: leads 30-60 min | 113296320 | 41856 | 0.881 | 0.622 | 16.7% (16.7x) | 3.1% (3.1x) | 42.3% (8.5x) | 12.2% (2.4x) |
| +10 min | 28324080 | 2869 | 0.952 | 0.630 | 54.4% (54.4x) | 3.3% (3.3x) | 77.4% (15.5x) | 13.7% (2.7x) |
| +20 min | 28324080 | 5122 | 0.910 | 0.623 | 21.2% (21.2x) | 3.4% (3.4x) | 51.7% (10.3x) | 13.5% (2.7x) |
| +30 min | 28324080 | 7081 | 0.897 | 0.618 | 19.2% (19.2x) | 3.3% (3.3x) | 47.2% (9.4x) | 12.9% (2.6x) |
| +40 min | 28324080 | 9289 | 0.884 | 0.619 | 18.1% (18.1x) | 2.8% (2.8x) | 43.9% (8.8x) | 11.9% (2.4x) |
| +50 min | 28324080 | 11680 | 0.874 | 0.623 | 16.2% (16.2x) | 2.9% (2.9x) | 41.1% (8.2x) | 12.1% (2.4x) |
| +60 min | 28324080 | 13806 | 0.863 | 0.626 | 14.1% (14.1x) | 3.2% (3.2x) | 37.5% (7.5x) | 12.2% (2.4x) |
| all leads | 169944480 | 49847 | 0.900 | 0.623 | 20.1% (20.1x) | 3.1% (3.1x) | 47.9% (9.6x) | 12.5% (2.5x) |

Brier scores. Every number in this table: 31 test days, held out.

| Leads | Rows | Base rate | Brier, zero | Brier, climatology | Brier, raw model | Brier, calibrated model | BSS, calibrated vs climatology | its 95% bootstrap interval | Calibrated beats climatology on | BSS, calibrated vs zero | BSS, raw vs climatology |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| core: leads 30-60 min | 113296320 | 0.0369% | 3.694e-04 | 3.694e-04 | 3.686e-04 | 3.686e-04 | 0.002 | 0.002 to 0.003 | 30 of 31 days | 0.002 | 0.002 |
| +10 min | 28324080 | 0.0101% | 1.013e-04 | 1.015e-04 | 1.007e-04 | 1.007e-04 | 0.008 | 0.008 to 0.009 | 31 of 31 days | 0.006 | 0.009 |
| +20 min | 28324080 | 0.0181% | 1.808e-04 | 1.810e-04 | 1.805e-04 | 1.805e-04 | 0.003 | 0.002 to 0.003 | 31 of 31 days | 0.002 | 0.003 |
| +30 min | 28324080 | 0.0250% | 2.500e-04 | 2.501e-04 | 2.495e-04 | 2.495e-04 | 0.002 | 0.002 to 0.003 | 30 of 31 days | 0.002 | 0.002 |
| +40 min | 28324080 | 0.0328% | 3.280e-04 | 3.280e-04 | 3.272e-04 | 3.272e-04 | 0.002 | 0.002 to 0.003 | 30 of 31 days | 0.002 | 0.002 |
| +50 min | 28324080 | 0.0412% | 4.124e-04 | 4.123e-04 | 4.113e-04 | 4.113e-04 | 0.002 | 0.002 to 0.003 | 30 of 31 days | 0.002 | 0.002 |
| +60 min | 28324080 | 0.0487% | 4.874e-04 | 4.873e-04 | 4.863e-04 | 4.863e-04 | 0.002 | 0.002 to 0.002 | 30 of 31 days | 0.002 | 0.002 |
| all leads | 169944480 | 0.0293% | 2.933e-04 | 2.934e-04 | 2.926e-04 | 2.926e-04 | 0.003 | 0.002 to 0.003 | 30 of 31 days | 0.002 | 0.003 |

- One row is one 0.08 deg block (about 8 km) at one issue time and one lead. Base rate: the share of rows with a birth. "model" is the calibrated birth model.
- Births in the top 1%: of all births in that group of rows, the share that fell in the 1% of its rows with the highest forecast. Lift is that share divided by 1% (or 5%): 1.0x is a forecast with no skill. Rows that share a probability at the boundary count in proportion.
- ROC AUC: the chance that a row with a birth has a higher forecast than a row without; 0.5 is no skill. Counted from 20000 bins of forecast probability, not from a full sort.
- Brier: the mean of (probability - outcome)^2 over the rows; lower is better. BSS (Brier skill score) = 1 - Brier / Brier of the reference; above 0 beats the reference.
- zero: no births, which is what advection alone forecasts; its Brier score equals the base rate. climatology: the birth rate of the block and UTC hour on the train days. raw: the model's own probability. calibrated: after the calibrator fitted on the validation days.
- Intervals: 1000 resamples of whole days (seed 0); each resample is scored as one data set (ratio of sums, not the mean of the days' scores). For the top 1%, the boundary probability stays the one of all rows.

Replay days (20260806, 20260725, 20260604) are test days. They were chosen before scoring, by the rule written above `replay:` in `config/days.yaml`.
