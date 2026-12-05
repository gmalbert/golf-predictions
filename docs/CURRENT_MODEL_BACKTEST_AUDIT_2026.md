# Current-model backtest audit (2026)

## Verdict

The time split is train 2018-22, validation 2023-24, and test 2025+ (5,572 player-tournament rows, 51 winners). The full XGBoost records test AUC 0.7803, log loss 0.1426, and average precision 0.0520; the reduced feature model has higher AUC/AP (0.7967/0.0585) but slightly worse log loss (0.1462). With a 0.85% winner base rate, AP is more informative than raw accuracy. There is clear ranking signal, but no saved test Brier/calibration plot, contemporaneous odds ledger, CLV, or settled ROI. Six tournaments also have duplicate winner labels that require dead-heat handling.

## Changes justified by the result

1. Prefer the reduced model for ranking experiments; use the full model only if calibration testing confirms its log-loss advantage out of sample.
2. Calibrate within tournaments and normalize field probabilities to one. Evaluate tournament-level log loss, Brier, top-5/10 capture, and calibration by odds band.
3. Use rolling year/tournament validation and purge player-tournament duplicates. Encode ties/dead heats consistently.
4. Add course-fit interactions, field strength, withdrawals, weather-wave uncertainty, and current form only with forecast-time cutoffs.

## Betting strategy decision

- **Outright winner:** promising ranking, unproven value; compare field-normalized probabilities to de-vigged books/exchanges.
- **Top-5/10/20 and make-cut:** train/calibrate separate or coherent finish distributions.
- **Matchups:** likely the cleanest first market; evaluate opponent-relative probabilities and price shopping.
- **First-round leader/round props:** require round-level data and wave weather.
- **Each-way/parlays:** model dead-heat/place terms and correlation.
- **Staking:** small flat paper stakes; race/tournament exposure caps before fractional Kelly.

## Release gate

Two forward seasons, tournament-clustered intervals, positive CLV and net ROI across 500+ priced selections, stable calibration, and explicit withdrawal/dead-heat settlement.
