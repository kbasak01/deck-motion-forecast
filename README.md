# Deck motion forecast

This repository forecasts ship deck motion (roll, pitch, heave and their rates) 1 to 15 s ahead, with prediction
intervals, for timing a rotorcraft touchdown. The deck motion comes from a linear seakeeping model driven by JONSWAP
seas, for a frigate and for the S-175 container ship. Persistence, autoregressive (AR) and DLinear models are compared
with a temporal convolutional network (TCN), an LSTM and a transformer. The intervals are calibrated with split
conformal prediction. The forecasts are also scored on quiescent windows, the periods in which the deck stays inside
landing limits. All results are from simulation. No real deck data is used. The sibling project
[rl-land-on-moving-deck](https://github.com/kbasak01/rl-land-on-moving-deck) uses this package for its deck motion.

![Roll forecast at 3 s lead with 90% intervals](results/figures/forecast_intervals.png)

*Roll at 3 s lead in sea state 5, beam seas, 12 kn, in distribution. Both 90% bands are uncalibrated and too wide: over
the whole in-distribution test split at this lead they cover 0.961 (`dlinear_quantile`) and 0.984 (`tcn_quantile`).*

## Results

Models are trained on the frigate and tested in four regimes, with a separate model per regime. Splits are by
simulation seed:

- `id`: unseen seeds of the training conditions.
- `unseen_seastate`: sea state 6, with training on sea states 3 to 5.
- `unseen_heading`: beam seas (90 deg), with training on the other headings.
- `unseen_vessel`: the S-175 hull.

### Accuracy

Pitch at 10 s lead. Skill is 1 minus the ratio of the mean squared error to that of persistence. NRMSE is the root mean
squared error divided by the standard deviation of the signal. `dlinear` is trained by stochastic gradient descent
(SGD), and `dlinear_ols` is the same model solved by least squares. ± is the standard deviation over three training
seeds; rows without it are deterministic.

| Model | Parameters | `id` | `unseen_seastate` | `unseen_heading` | `unseen_vessel` | NRMSE (`id`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `persistence` | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.256 |
| `window_mean` | 0 | 0.3656 | 0.3082 | 0.2246 | 0.1724 | 1.001 |
| `ar20` | 108900 | 0.5446 | 0.1584 | -49.4292 | 0.4786 | 0.848 |
| `ar40` | 216900 | 0.5765 | 0.0856 | -44.9373 | 0.5263 | 0.817 |
| `dlinear` | 60300 | 0.5147 ± 0.0001 | 0.4775 ± 0.0003 | 0.5191 ± 0.0013 | 0.5019 ± 0.0009 | 0.875 |
| `dlinear_ols` | 60300 | 0.5683 | 0.4499 | 0.5775 | 0.5344 | 0.825 |
| `transformer` | 2712708 | 0.8080 ± 0.0032 | 0.1953 ± 0.0270 | -79.2240 ± 25.1721 | 0.7250 ± 0.0141 | 0.550 |
| `tcn` | 196804 | 0.8346 ± 0.0006 | 0.2772 ± 0.0322 | -81.0948 ± 6.6497 | 0.8298 ± 0.0034 | 0.511 |
| `lstm` | 317828 | 0.8680 ± 0.0016 | 0.3437 ± 0.0241 | -279.4373 ± 59.9770 | 0.8007 ± 0.0044 | 0.456 |

At this lead, the deep models have the highest skill in distribution and on the unseen hull, and DLinear has it under
the unseen sea state and heading. Persistence is a weak reference: in 111 of the 144 cells (regime, channel, lead) its
own NRMSE is above 1, and the window mean beats it in 107.

The order changes at short leads. At heave, 3 s, `tcn` and `lstm` reach 0.9987 in distribution, and `ar40` has the
highest skill under every shift, 0.9962 to 0.9988 (`results/tables/accuracy_heave_3s.md`). Counting cells in which a
paired 95% bootstrap interval excludes zero for all three seeds, the deep models beat / lose to `dlinear_ols` in 34 /
34 (`tcn`), 19 / 47 (`transformer`) and 23 / 42 (`lstm`) of 72 cells at 1-5 s, and in 26 / 8, 25 / 8 and 26 / 7 of 36
cells at 10-15 s (`results/tables/deep_vs_linear.md`, not corrected for multiple comparisons). These counts leave out
`unseen_heading`, where no deep model beats `dlinear_ols` in any of the 36 cells.

### Transfer to another simulator

The `unseen_vessel` models are also scored on S-175 motion computed from the strip-theory response functions of the
Marine Systems Simulator (MSS). The comparison covers sea state 5, two headings (180 and 135 deg) and three speeds.
Skill at pitch, 10 s, is averaged over these six cells. The pooled column forms one skill from the errors of all cells.

| Model | Own simulator | MSS | Change | MSS, pooled | NRMSE on MSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dlinear` | 0.4144 ± 0.0015 | 0.3935 ± 0.0017 | -0.021 | 0.5153 ± 0.0005 | 0.858 |
| `dlinear_ols` | 0.4904 | 0.3835 | -0.107 | 0.5065 | 0.880 |
| `ar20` | 0.5258 | 0.1560 | -0.370 | 0.3186 | 1.019 |
| `window_mean` | 0.0733 | -0.0586 | -0.132 | 0.3326 | 1.026 |
| `transformer` | 0.7654 ± 0.0323 | -0.1773 ± 0.0295 | -0.943 | 0.2198 ± 0.0047 | 1.108 |
| `ar40` | 0.5412 | -0.7243 | -1.266 | -1.0092 | 1.584 |
| `tcn` | 0.8604 ± 0.0040 | -0.9033 ± 0.1384 | -1.764 | -0.3000 ± 0.0451 | 1.458 |
| `lstm` | 0.8032 ± 0.0169 | -1.5564 ± 0.5995 | -2.360 | -0.9082 ± 0.3806 | 1.748 |

Only DLinear keeps most of its skill. `tcn`, `lstm` and `ar40` fall below persistence with either average, and
`transformer` does so in the cell average only. At heave, 5 s, DLinear keeps 0.933 (`dlinear`) and 0.923
(`dlinear_ols`). The deep models drop to 0.011 (`tcn`), -0.228 (`lstm`) and -0.486 (`transformer`), but their pooled
skill stays positive (0.514, 0.361 and 0.307). The AR models drop to -1.960 (`ar10`), -2.354 (`ar20`) and -4.275
(`ar40`).

### Prediction intervals

Six heads, quantile and Gaussian on DLinear, TCN and LSTM, are compared with `residual_interval`, which is
`dlinear_ols` plus the quantiles of its validation residuals. The table `results/tables/intervals.md` counts the cells
(channel, lead) in which the nominal 90% interval covers 0.85 to 0.95 of the test targets. In distribution, the
baseline does so in 36 of 36 cells and the heads in 13 to 21. On sea state 6, the baseline does so in none and the
heads in 0 to 3. On `unseen_heading`, the best head (`dlinear_quantile`, 19 cells) is ahead of the baseline (12).

The Winkler score is the interval width plus a penalty for targets outside it; lower is better. In distribution, its
median over the cells is 0.17 to 0.29 for the TCN and LSTM heads and 1.59 for the baseline. On `unseen_heading` this
reverses: 3.9 to 9.8 for the TCN and LSTM heads and 1.34 for the baseline.

Split conformal calibration of the six heads, fitted on in-distribution validation data:

| Regime | Cells in band | Median coverage | Cells further from 0.90 | Mean width | Median Winkler |
| --- | ---: | ---: | ---: | ---: | ---: |
| `id` | 102 -> 216 of 216 | 0.9451 -> 0.9001 | 1.9% | -17.5% | -3.5% |
| `unseen_seastate` | 5 -> 0 of 216 | 0.6099 -> 0.5118 | 87.0% | -18.5% | +11.1% |
| `unseen_heading` | 37 -> 27 of 216 | 0.4940 -> 0.4613 | 77.8% | -17.6% | +5.2% |
| `unseen_vessel` | 41 -> 59 of 216 | 0.6910 -> 0.6308 | 78.2% | -16.9% | +4.1% |

Calibration works in distribution and lowers the median coverage under every shift. The gain in cells on
`unseen_vessel` comes from the two DLinear heads, which were too wide there (median coverage 0.963 -> 0.941 and 0.943
-> 0.939, cells in band 11 -> 25 and 19 -> 24). The TCN and LSTM heads there already covered too little and become
narrower.

### Quiescent windows

A window is quiescent if roll, pitch and heave rate stay inside 3.0 deg, 2.0 deg and 0.8 m/s for 2 s (permissive), or
1.5 deg, 1.0 deg and 0.4 m/s for 3 s (strict). The point rule needs the point forecast inside the limits, and the
interval rule needs the whole uncalibrated 90% interval inside. F1 counts window onsets matched within 0.5 s.

Over the four regimes and both limits, the best F1 is 0.20 to 0.44 for the interval rule, with 0.3 to 5.6 false alarms
per minute, and 0.08 to 0.27 for the point rule, with 2.6 to 41.7. Detectors that ignore the forecast score at most
0.048. The deck is quiescent for a share of 0.02 to 0.67 of the time in the scored cells. F1 is averaged over the (sea
state, heading, speed) cells that have onsets: 9 to 12 of 12 cells on the unseen sea state and heading, and 30 to 47 of
48 in the other two regimes. Cells without onsets cannot be scored.

The best model per row of `results/tables/quiescence.md` is picked on the test split, and it differs between rows. The
Gaussian DLinear head is the best one with permissive limits in three regimes, but both DLinear heads score 0 with
strict limits in every regime except `unseen_seastate`. `residual_interval` was not scored here.

### Latency

Four models were exported to ONNX and timed at batch 1 on a workstation (RTX A4000, i9-10980XE). On one CPU thread,
ONNX Runtime has a median latency of 0.69 ms (`tcn`), 0.90 ms (`tcn_quantile`), 1.63 ms (`lstm`) and 2.01 ms
(`lstm_quantile`). TensorRT on the GPU takes 0.44 ms for `tcn` and 4.29 ms for `lstm`. PyTorch on the CPU takes 2.2 to
4.0 ms. The other runtimes and the 99th percentiles are in `results/tables/latency_batch1.md`.

A runtime is timed only if its largest error against PyTorch on the CPU is below 1e-4 x max(1, largest output).
`lstm_quantile` on PyTorch CUDA fails this and was not timed. Four other LSTM rows pass it with an error above 1e-4
(`results/latency/parity.csv`). Between two sweeps, the 99th percentile moved by more than 10% in 9 of 52
configurations.

## Method

- **Simulation.** Waves are sums of 299 components with random phases and jittered frequencies. Second-order transfer
  functions per degree of freedom, with a wavelength-to-ship-length roll-off, give the motion at the encounter
  frequency. The corpus has 4 sea states, 4 headings and 3 speeds, and 2304 records of 600 s at 10 Hz.
- **Task.** The input is 20 s of the six channels, with the window mean removed. The output is the full trajectory up
  to 15 s, in one pass.
- **Models.** Persistence, window mean, damped persistence, AR(10, 20, 40), DLinear (SGD and closed form), TCN, LSTM
  and a patch transformer. The quantile heads have nine levels, and the Gaussian heads a mean and a variance.
- **Calibration.** One scale per lead and channel, from the width-normalised conformity scores of up to 25,000
  validation windows.
- **Statistics.** Confidence intervals resample whole records (1000 bootstrap draws).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/dmf/sim/`, `src/dmf/data/` | Waves, vessel response, IMU model, corpus; splits by seed, windowing, dataset |
| `src/dmf/models/`, `src/dmf/train/` | Forecasters, output heads, closed-form and SGD fitting |
| `src/dmf/eval/` | Accuracy, intervals, conformal calibration, quiescent windows |
| `src/dmf/mss/`, `mss/`, `src/dmf/deploy/` | S-175 motion from MSS, with an Octave check; ONNX export and latency |
| `configs/`, `scripts/`, `results/` | Configs, command-line scripts, metrics, tables and figures |

## Installation

Python 3.12 on Linux, `make`, and the GitHub CLI (`gh`) to download the weights. The latency benchmark needs an NVIDIA
GPU.

```bash
git clone https://github.com/kbasak01/deck-motion-forecast.git && cd deck-motion-forecast
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e .
```

## Usage

```bash
make tables        # tables and figures from the CSVs in results/; works right after installation
make corpus        # simulate the corpus into artifacts/corpus (1.1 GB)
make checkpoints   # download the trained weights into artifacts/checkpoints
make evaluate      # accuracy, intervals and quiescent windows from the checkpoints
make conformal     # split conformal calibration
make transfer      # clone MSS, generate its S-175 records, score the models on them
make latency       # ONNX export, parity, latency
make train         # optional: refit all models instead of `make checkpoints`
```

`scripts/train.py --help` lists the options of a single run (config, regimes, seeds, output directories).
`scripts/mss_octave_check.py` compares the MSS port with the original code in GNU Octave. The fit times in
`results/*/training.csv` add up to 31 h for `deep.yaml` and 61 h for `probabilistic.yaml` on one RTX A4000.

## Data and weights

The corpus is generated from `configs/sim/corpus.yaml` with fixed seeds, so there is nothing to download. The [v1.0
release](https://github.com/kbasak01/deck-motion-forecast/releases/tag/v1.0) holds the weights of the SGD models for
all regimes and three seeds: `checkpoints-deep.tar.gz` and `checkpoints-probabilistic.tar.gz`, under the same MIT
license as the code. Without the `gh` tool, download both by hand and extract them into `artifacts/checkpoints/`.

## Limitations

- The simulator is linear and has no process noise, so the motion follows an exact linear recursion. Absolute skill is
  optimistic, and the ranking of the models may not hold on real motion. Seas come from one direction.
- Pitch in beam seas is an artificial residual: its heading factor is floored at 0.05 instead of 0. This is part of the
  reason for the large negative pitch skill on `unseen_heading`. The deep models also trail `dlinear_ols` there on roll
  and heave at 3 s, where no floor applies: heave 0.6760 (`lstm`), 0.9252 (`tcn`) and 0.9571 (`transformer`) against
  0.9895.
- Roll and pitch are simulated in phase with heave; strip theory puts them in quadrature. The heave and pitch
  amplitudes from MSS are 0.43 to 0.78 of the simulator's.
- The results use clean motion channels. With a simulated inertial measurement unit (IMU), tested for persistence and
  linear models (`results/imu/`), `dlinear_ols` at pitch, 10 s drops from 0.5683 to 0.4762 in distribution and from
  0.5775 to -2.3991 on the unseen heading.
- All models share one training budget. `tcn` had its best validation loss in the last 3 of 60 epochs in every run
  (`results/accuracy/training.csv`). For `transformer` and `lstm` (`id`, seed 0), the validation loss is 3.2% and 7.4%
  higher than in an 18-epoch run with otherwise the same settings.

## References

- Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023 (DLinear).
- Bai, Kolter and Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks", 2018 (TCN).
- Romano, Patterson and Candès, "Conformalized Quantile Regression", NeurIPS 2019.
- Fossen, *Handbook of Marine Craft Hydrodynamics and Motion Control*, 2nd ed., 2021 (MSS); DNV-RP-C205 (JONSWAP).

## License

[MIT](LICENSE). `mss/waveMotionRAO_seeded.m` is adapted from MSS, also MIT ([notices](THIRD_PARTY_NOTICES.md)).

## Author

Kumardip Basak
