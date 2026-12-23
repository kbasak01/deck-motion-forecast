| regime | limits | cells with onsets | base rate | best interval rule | false alarms/min (interval) | best point rule | false alarms/min (point) | always_quiescent | rate_matched |
|---|---|---|---|---|---|---|---|---|---|
| id | permissive | 39 / 48 | 0.5655 | dlinear_gaussian 0.4405 ± 0.0012 | 3.7 | lstm_quantile 0.2724 ± 0.0230 | 18.1 | 0.0406 | 0.0463 |
| id | strict | 47 / 48 | 0.3494 | lstm_gaussian 0.4211 ± 0.0061 | 2.1 | lstm_quantile 0.1939 ± 0.0255 | 9.1 | 0.0143 | 0.0144 |
| unseen_seastate | permissive | 12 / 12 | 0.2068 | tcn_gaussian 0.3749 ± 0.0106 | 5.6 | lstm_gaussian 0.1666 ± 0.0037 | 21.5 | 0.0352 | 0.0419 |
| unseen_seastate | strict | 12 / 12 | 0.0245 | lstm_gaussian 0.3863 ± 0.0107 | 0.3 | lstm_gaussian 0.1443 ± 0.0040 | 2.6 | 0.0042 | 0.0054 |
| unseen_heading | permissive | 9 / 12 | 0.5227 | dlinear_gaussian 0.4292 ± 0.0010 | 4.3 | damped_persistence 0.1998 | 41.7 | 0.0382 | 0.0455 |
| unseen_heading | strict | 11 / 12 | 0.3511 | tcn_gaussian 0.2031 ± 0.0238 | 3.3 | dlinear_ols 0.0798 | 24.4 | 0.0132 | 0.0136 |
| unseen_vessel | permissive | 30 / 48 | 0.6686 | dlinear_gaussian 0.4149 ± 0.0038 | 4.5 | damped_persistence 0.2119 | 28.3 | 0.0404 | 0.0478 |
| unseen_vessel | strict | 39 / 48 | 0.4296 | tcn_gaussian 0.2748 ± 0.0027 | 3.6 | tcn_quantile 0.0980 ± 0.0008 | 14.5 | 0.0167 | 0.0224 |
