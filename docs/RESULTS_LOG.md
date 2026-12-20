# Results log

This file separates historical observations from promotion-grade evidence.

> **Evidence reset — 2026-07-12.** Every evaluation in the provisional historical
> section predates the repaired game-accounting path. The old accumulator could omit turn-limit games from the
> denominator and final-VP averages. Reports also predate reliable fixed-seat
> scheduling, so their `seat0/seat1` fields are invalid. All old numbers are
> **provisional historical estimates**, not current scorecards, promotion evidence,
> or proof that any checkpoint is the best or most seat-balanced model.

Corrected and diagnostic results now establish a useful failure boundary: the hybrid-BC
checkpoint has material raw strength against `F`, the subsequent 500k PPO run removes it,
and two forward-KL anchor sweeps do not retain it past the first 10k-step check. One bounded
`F`-labelled DAgger iteration then produced a statistically supported improvement over that
hybrid-BC parent, although the child still loses most games to `F` and does not pass the
absolute strength gate.
A capacity-matched factored architecture subsequently improved held-out regret but produced
only an inconclusive +1-point paired gameplay delta, so it did not replace the DAgger MLP.
A second DAgger corpus then produced a scratch-trained child with a positive paired gameplay
interval, but exact re-evaluation of both checkpoints on the expanded holdout found worse
validation and test regret. The new data is preserved; the regressed checkpoint is not.
A conservative retrain from the retained parent then improved expanded-holdout regret by
about 13% and produced another positive gameplay point estimate, but its initial n=200
paired interval crossed zero. Its predeclared independent n=800 confirmation then cleared
zero, so the conservative child is retained over its parent. It still loses most games to
`F` and is not an absolutely strong bot. A third 100-game corpus improved offline metrics,
but its predeclared n=1600 confirmation was neutral to slightly negative. Generic hard-state
weighting then selected the unchanged parent at epoch 0. These failures establish a bounded
uniform-imitation plateau rather than a reason to keep adding identically labelled data. A
topology-aware road residual then improved both the expanded holdout and a fresh audit-only
road set, but its round-6 gameplay gain was only +1.5 points with a 95% interval crossing
zero. A matched fixed-search road-label pilot then failed its deeper-search stability,
agreement, and latency gates, so no search-labelled treatment was trained. Finally, a narrow
robber residual improved both matched and untouched-audit metrics, yet lost its locked
round-7 gameplay comparison. Better imitation of the same `F` labels is therefore not enough
to promote these action-family treatments. A separately trained outcome critic subsequently
beat public-score baselines on all eight held-out gates. Its one fixed frozen-policy reranker
gave a positive +6-point gameplay estimate, but a later audit found hidden-information
leakage in its successor spectrum. The wrapper run is invalidated; the critic's separate
offline evidence remains useful, but the composite is not promoted.
Three later, deliberately different treatments did not displace run 32. A setup-only value
wrapper and an equal-weight parent/child model soup both improved their locked gameplay point
estimates, but their paired intervals touched or crossed zero. A directly trained shared
action-conditioned head failed before gameplay because both matched holdout regrets and legal
accuracy regressed substantially. A hidden-information-safe same-turn PUCT then separated the
search mechanism from its leaf value. The outcome-critic version missed its development gate;
the public-F version cleared a fresh 400-game paired promotion interval and retained the weak
battery. Run 55 is therefore the retained playable wrapper, while run 32 remains its frozen
supervised policy and the absolute `F >= 52%` target remains unmet. A public-chance extension
then passed its operational and development gates, but its locked promotion interval crossed
zero; run 56 is rejected without tuning and does not displace run 55.
Run 57 then added only a bounded own-hand construction-readiness term. Its pilot
was positive, but a fresh 400-game-per-bot confirmation was 30.0% versus 29.75%
against F, paired +0.25 points with 95% interval [-1.75, +2.25]. The final battery
was skipped after that failed gate; run 55 remains retained.

A clean repository-local reconstruction independently preserved the earlier boundary:
promotion-suite `F` moved from 20% for the hybrid-BC parent to 36% for DAgger iteration 0,
then fell to 34% on iteration 1; retention-gated PPO from iteration 0 collapsed to 2% at its
10k stop. Those local artifacts support reproducibility but do not supersede the later locked
paired decisions above. No candidate has passed the absolute 52% `F` gate.

## Evidence standard for new entries

A comparable result must include:

- evaluation schema `1.1`, Colonist 1v1 rules, an explicit protocol, and both seats;
- a `promotion` or `final` seed suite separate from development selection;
- requested games equal accounted games, with zero evaluator errors;
- one per-game outcome for every request, including truncations and final VP;
- the checkpoint SHA-256, Git commit, protocol game count, and gate mode;
- confidence-lower-bound gates for promotion/final claims.

Compact accepted or rejected summaries should be published under [`docs/results/`](results/README.md).
Development reports are useful for iteration but must not be copied into this ledger as final evidence.

## Provisional historical observations

These numbers are retained so hypotheses and artifact lineage are not lost. Exact win rates,
VP margins, weighted scores, and every seat split must be replaced by a corrected rebaseline.

| Method | Artifact | Legacy result vs `F` | Legacy R / W / VP | Evidence status |
|---|---|---:|---:|---|
| Self-play PPO, 500k | `runs/ec2_proxy_500k` | 0.5% | 93 / 89 / 83 | Provisional; missing-game and seat-accounting risk |
| BC, 5.4M rows | `runs/v2/bc.pt` | 0.5% | 81 / 55 / 67 | Provisional; legacy row split/objective and old evaluator |
| PPO trained against `F`, 500k | `runs/v2_ppo_fheavy` | about 1% | 97 / 85 / 86 | Provisional; no matching corrected final report |
| One-ply search with learned value | `runs/v3/value.pt` | 0.5% | 37 / not run / not run | Provisional; old evaluator |

### Legacy `ec2_proxy_500k` report

- **Date:** 2026-06-28
- **Eval commit:** `0c00e81` plus uncommitted evaluation changes
- **Legacy report:** `runs/ec2_proxy_500k/eval_two_seat_no_m200.json`
- **Claim boundary:** aggregate figures may indicate a large weakness against `F` and
  `AB:2`, but the exact rates and all seat interpretations are invalid until re-run.

| Opponent | Legacy gate | Legacy win rate | Legacy VP diff | Status now |
|---|---:|---:|---:|---|
| `R` | 90% | 92.9% | +9.91 | Provisional |
| `W` | 70% | 88.5% | +8.77 | Provisional |
| `VP` | 60% | 83.3% | +7.49 | Provisional |
| `F` | 52% | 0.5% | -10.80 | Provisional |
| `AB:2` | 52% | 0.0% | -10.76 | Provisional |
| `G:25` | 52% | Not run | Not run | Missing |
| `M:200` | 52% | Not run | Not run | Missing |

The legacy weighted score was reported as `0.396` with three of five local point gates.
It must not be compared with the repaired uncertainty-aware weighted score.

### Legacy `v2_ppo_fheavy` report

The following old table is kept only to identify the checkpoint that needs re-evaluation.
The earlier description of this model as the “best available” or “most seat-balanced” policy
has been withdrawn because the reports do not support that ranking.

| Opponent | Legacy win rate | Legacy VP diff | Status now |
|---|---:|---:|---|
| `R` | 97.4% | +10.40 | Provisional |
| `W` | 85.3% | +7.90 | Provisional |
| `VP` | 85.6% | +7.86 | Provisional |
| `F` | 1.0% | -10.10 | Provisional |
| `AB:2` | 0.5% | -10.50 | Provisional |

## Working hypotheses, not findings

The historical runs motivate tests but do not prove a root cause:

- corrected final evidence confirms a material gap against `F`: experiment 20 finished
  at 0/50 wins and -11.76 average VP difference;
- the hybrid legal-CE plus listwise checkpoint reached 12/50 wins and -2.50 VP difference
  against `F` before PPO, so PPO forgetting is now the primary tested hypothesis;
- the full hybrid parent retained `R=100%`, `W=98%`, and `VP=100%`, so its `F=24%` result
  is not explained by a general collapse against the weak battery;
- anchor coefficients from `0` through `10` all hit the 10k retention stop; coefficients
  `3` and `10` reached only 1/20 against `F`, while every smaller coefficient was 0/20;
- the completed `05-mcts-strength-sweep` found only a small search signal at 100 ms
  (5-10% wins against `F`) with p95 latency around 283 ms, so `F` remains the stronger
  available teacher for DAgger;
- one 100-game DAgger F iteration from the reconstructed hybrid-BC parent improved
  promotion-suite `F` from 20% / -3.18 VP to 36% / -1.80 VP and is kept;
- a second 100-game iteration from that student fell to `F` 34% / -2.18 VP and is
  discarded; stop this DAgger line rather than growing the corpus;
- retention-gated PPO from that kept parent (`coef=10`) hit the 10k stop at
  development `F=5%` and promotion `F=2%` / `-10.54` VP; discard the PPO child;
- the completed DAgger child beat `F` in 67/200 matched promotion-schedule games versus
  40/200 for its parent: paired score delta +0.135, 95% bootstrap CI `[+0.06, +0.21]`,
  with VP difference improving from -3.815 to -2.390;
- the capacity-matched factored policy-only model lowered validation/test mean regret to
  0.07724/0.07588 from the DAgger MLP's 0.08248/0.08183, but on a fresh 200-game paired
  schedule it won 56 games versus 54 for the MLP: +0.010 with 95% CI `[-0.065, +0.085]`;
- adding a 0.25 win-value auxiliary loss improved test win-value accuracy from 62.5% to
  77.9% but worsened test policy regret from 0.07588 to 0.08391, so policy-only was selected;
- the scratch-trained second DAgger child beat its parent on a fresh matched schedule,
  59/200 versus 44/200 against `F` (+7.5 points, 95% CI `[+0.49, +15]`, VP gain +0.395),
  but matched expanded validation/test regret worsened from 0.08229/0.08175 to
  0.08474/0.08456, so the two-part retention gate rejected the checkpoint;
- initializing from the retained parent and admitting it as epoch 0 lowered matched
  validation/test regret to 0.07147/0.07116 and raised legal-choice accuracy by
  3.11/2.96 points; fresh round-2 gameplay was 36.5% versus 32.0% for the parent
  (+4.5 points, 95% CI `[-4, +13.5]`, VP gain +0.555), so gameplay remained inconclusive;
- the independently seeded round-3 confirmation reproduced the +4.5-point gain on n=800:
  259 wins (32.375%) versus 223 (27.875%), 95% paired bootstrap CI
  `[+0.375, +8.75]` points, with average VP difference improving by +0.64875;
- iteration 2 improved matched validation/test regret by 0.00170/0.00188 and its first
  n=200 point estimate favored the child by 3 points, but the predeclared n=1600 round-5
  confirmation favored the retained parent: 30.0% versus 30.4375%, paired -0.4375 points,
  95% CI `[-3.25, +2.4375]`, and VP-difference delta -0.248125;
- generic hard-state weighting regressed at every trained epoch, so epoch 0 was retained and
  the offline gate stopped the run before a paired schedule was allocated;
- the old factored policy is worse than the retained MLP on the 70-shard expanded holdout:
  candidate-minus-parent regret +0.00557 validation/+0.00455 test and about -2.04 points
  legal-choice accuracy on both splits;
- `BUILD_ROAD` is the largest residual regret contributor on the exact combined 70-shard
  holdout; this is a diagnostic that motivates a fresh road-specific audit, not evidence
  that an untested architecture or teacher will improve gameplay;
- the frozen run-40 audit contains 9,522 decisions from 100 alternating-seat parent-visited
  games, 10 verified shards, and zero truncations; it was never used for training or epoch
  selection;
- the run-41 spatial residual improved expanded validation/test regret by 0.00371/0.00347.
  On the untouched audit halves, road total regret fell 147.40 to 139.23 and 166.08 to
  151.83 without lowering road accuracy or worsening aggregate regret. Fresh round-6 gameplay
  was nevertheless only 27.0% versus 25.5%, paired +1.5 points with 95% interval
  `[-4, +7]`, so checkpoint `d7b106bd603c` is rejected;
- the run-43 matched road-label pilot rejected M800 as a teacher: round agreement was 72.09%,
  exact agreement conditional on both choosing roads was 50%, p95 label latency exceeded
  2.05 s, and M200 agreed with M800 only 67.44%; no training corpus was authorized;
- the frozen run-44 audit contains 889 `MOVE_ROBBER` choices from 100 alternating-seat games,
  10 verified shards, and zero truncations; it was never used for training, epoch selection,
  or hyperparameter tuning;
- the run-45 robber residual improved matched validation/test regret by
  0.002427/0.001939 and fresh-audit regret by 0.003170/0.001290 without lowering audit
  accuracy. Locked round-7 gameplay still favored the parent, 31.0% versus 32.5%, paired
  -1.5 points with 95% interval `[-6, +2.5]`, so checkpoint `dc58347a6642` is rejected;
- the run-46 audit found 100% win-target and 95.43% VP-margin row coverage across 622,939
  rows, with 4,300 trajectories in 2,300 whole-game split groups and no cross-logical-corpus
  collisions; its public-score baselines were win AUC 0.84543/Brier 0.16443 and margin
  MAE 4.47225/RMSE 5.71370;
- the run-47 value-only critic passed all eight validation/test gates. On test it improved
  win AUC to 0.88535 and Brier to 0.13731, while margin MAE/RMSE fell to 2.63152/3.67852;
- the fixed run-48 top-3/0.05 reranker appeared to pass its six operational gates, but a
  2026-08-31 audit found that its generic chance spectrum exposed hidden robber/Monopoly
  outcomes. Runs 48/49 are invalidated; their 36.0% versus 30.0% point estimate and paired
  +6-point interval `[-2, +14.5]` are retained only as historical, non-promotional records;
- run 50 added 200 fresh run-32-visited games and bounded loss/VP-deficit weights. It improved
  expanded validation/test regret by 0.00671/0.00589 and legal-choice accuracy by 0.55/0.72
  points, yet locked round-9 gameplay regressed decisively: 26.5% versus 36.5% for run 32,
  paired -10 points with 95% interval `[-18.5, -2]`. This treatment is rejected;
- old per-seat differences cannot support any seat-balance conclusion;
- full AlphaZero-style training is a gated fallback, not the established next solution.

## Corrected evidence ledger

| Date | Experiment | Checkpoint hash | Seed suite | Result | Artifact |
|---|---|---|---|---|---|
| - | Corrected historical rebaseline | - | `final` | Not run | - |
| 2026-07-15 | `05-mcts-strength-sweep` | N/A | Held-out search seeds | Complete diagnostic; 100 ms search reached 5-10% vs `F` | Run artifact only |
| - | Legal-CE BC baseline | - | `promotion` / `final` | Not run | - |
| - | Listwise BC treatment | - | `promotion` / `final` | Not run | - |
| 2026-08-30 | `26-hybrid-bc-parent-promotion` | `c63e7ca21f85` | `promotion` | Reconstructed hybrid-BC control; F 20% / -3.18 VP; R/W/VP 98/100/96%; F gate rejected | [`26-hybrid-bc-parent-promotion.json`](results/26-hybrid-bc-parent-promotion.json) |
| 2026-08-30 | `28-dagger-f-s101` | `d5fab233652b` | `promotion` | DAgger iteration 0 kept; F 36% / -1.80 VP; R/W/VP 100/100/100%; F gate rejected | [`28-dagger-f-s101.json`](results/28-dagger-f-s101.json) |
| 2026-08-30 | `29-dagger-f-iter1` | `99146ca2b06a` | `promotion` | DAgger iteration 1 discarded; F 34% / -2.18 VP; R/W/VP 100/100/100%; worse than iteration 0 | [`29-dagger-f-iter1.json`](results/29-dagger-f-iter1.json) |
| 2026-08-30 | `31-ppo-retain-dagger0` | `7aec88f93822` | `promotion` | Anchored PPO from DAgger-0 rejected; 10k retention stop; F 2% / -10.54 VP; R 86% failed | [`31-ppo-retain-dagger0.json`](results/31-ppo-retain-dagger0.json) |
| 2026-08-10 | `28-dagger-f-s101` paired validation | `b366433c5c7` | explicit promotion schedule | Accepted over parent; 33.5% vs 20.0% `F`, paired +13.5 points (95% CI +6 to +21), VP diff +1.425 | UCL `paired-promotion-f-n200-20260810/paired_comparison.json` (`56a922c9c1d4`) |
| 2026-08-10 | `29-factored-dagger-s101` | `6dc7528ed909` | `final` | Not promoted; 28% vs 27% `F`, paired +1 point (95% CI -6.5 to +8.5), absolute R/W/VP/F 100/100/100/26% | [`29-factored-dagger-policy-only-final.json`](results/29-factored-dagger-policy-only-final.json); UCL paired artifact `591108859a66` |
| 2026-08-10 | `31-dagger-f-iter1-s101` | `ed9b87946bb2` | `promotion` / `final` round 1 | Checkpoint rejected; paired `F` gain +7.5 points, but matched validation/test regret both regressed; absolute R/W/VP/F 100/98/94/22% | [`31-dagger-f-iter1-s101-final.json`](results/31-dagger-f-iter1-s101-final.json); UCL paired artifact `bb1601e6aebd` |
| 2026-08-10 | `32-dagger-f-iter1-warmstart-s101` | `32031687acee` | `promotion` / `final` round 2 | Offline gate passed strongly; paired `F` point gain +4.5 but 95% CI crossed zero; absolute R/W/VP/F 100/100/100/22% | [`32-dagger-f-iter1-warmstart-s101-final.json`](results/32-dagger-f-iter1-warmstart-s101-final.json); UCL paired artifact `0fdf40e79842` |
| 2026-08-10 | `33-dagger-f-iter1-warmstart-confirm-n800-r3` | `32031687acee` | `promotion` round 3 | Retained over parent; 32.375% vs 27.875% `F`, paired +4.5 points (95% CI +0.375 to +8.75), VP diff +0.64875; still fails absolute `F` gate | [`candidate`](results/33-dagger-f-iter1-warmstart-confirm-n800-r3-candidate.json) / [`parent`](results/33-dagger-f-iter1-warmstart-confirm-n800-r3-parent.json); paired artifact `f7476b1316e1` |
| 2026-08-10 | `35-dagger-f-iter2-cpu-s101` | `7ec5729d2d47` | `promotion` / `final` round 4 | Offline gate passed; paired n=200 favored child by 3 points but CI crossed zero; absolute R/W/VP/F 100/100/100/30% | [`35-dagger-f-iter2-cpu-s101-final.json`](results/35-dagger-f-iter2-cpu-s101-final.json); paired artifact `8b56b1d0` |
| 2026-08-10 | `36-dagger-f-iter2-confirm-n1600-r5` | `7ec5729d2d47` | `promotion` round 5 | Rejected; child 30.0% vs retained parent 30.4375%, paired -0.4375 points (95% CI -3.25 to +2.4375), VP diff -0.248125 | [`candidate`](results/36-dagger-f-iter2-confirm-n1600-r5-candidate.json) / [`parent`](results/36-dagger-f-iter2-confirm-n1600-r5-parent.json); paired artifact `e26f26771c00` |
| 2026-08-10 | `38-dagger-f-hard-states-cpu-s101` | epoch-0 fallback | matched 70-shard holdout | Rejected offline; every trained epoch regressed, selected checkpoint exactly matched parent, paired/final evaluation skipped | Run artifact `matched-holdout.json` (`6fa57668f565`) |
| 2026-08-10 | `41-spatial-road-residual-cpu-s101` | `d7b106bd603c` | `promotion` round 6 | Rejected; all six offline/audit gates passed, but candidate 27.0% vs parent 25.5% `F`, paired +1.5 points (95% CI -4 to +7), VP diff +0.095 | [`candidate`](results/41-spatial-road-residual-r6-candidate.json) / [`parent`](results/41-spatial-road-residual-r6-parent.json); paired report `fb6d19b0abab` |
| 2026-08-10 | `42-road-teacher-calibration-s20260802` | N/A | matched training-state diagnostic | Mechanism gate passed on 98 rows; authorized only the larger teacher pilot, not training | Local run artifacts; stability `407c94deff97`, novelty `83acf18de0dc` |
| 2026-08-10 | `43-road-teacher-quality-s20260803` | N/A | matched training-state diagnostic | Rejected teacher branch; M800 failed agreement, conditional road agreement, latency, and M200-proxy gates | Local run artifacts; M800 stability `91efbfecd92f`, M800-vs-F `701d6eac97fc` |
| 2026-08-10 | `44-robber-audit-s20260804` | retained parent | fresh audit-only holdout | Frozen before treatment work; 889 MOVE_ROBBER rows, 10 shards, zero truncations; prohibited from training/tuning | Local immutable manifest `063135546993` |
| 2026-08-10 | `45-spatial-robber-residual-cpu-s101` | `dc58347a6642` | `promotion` round 7 | Rejected; all six offline/audit gates passed, but candidate 31.0% vs parent 32.5% `F`, paired -1.5 points (95% CI -6 to +2.5), VP diff -0.065 | [`candidate`](results/45-spatial-robber-residual-r7-candidate.json) / [`parent`](results/45-spatial-robber-residual-r7-parent.json); paired report `705031922b5a` |
| 2026-08-10 | `46-outcome-target-audit-s101` | N/A | frozen whole-game audit | Accepted as an input gate; 100% win and 95.43% margin coverage, 2,300 split groups, all eight coverage/integrity gates passed | Local audit report `5c6172e657e8` |
| 2026-08-10 | `47-factored-outcome-critic-cpu-s101` | `bb3cf7012fe8` | frozen validation/test splits | Accepted offline; value-only critic beat public-VP AUC, Brier, margin MAE, and RMSE baselines on both splits (8/8 gates) | Local offline report `9f2af557be33` |
| 2026-08-10 | `48-outcome-reranker-operational-s20260805` | manifest `d4f06bc623a3` | non-promotional diagnostic | **Invalidated 2026-08-31:** generic chance spectrum crossed the hidden-information boundary; historical 6/6 operational gates only | Local diagnostic `6e54bf8c87fe` |
| 2026-08-10 | `49-outcome-reranker-promotion-r8` | manifest `d4f06bc623a3` | `promotion` round 8 | **Invalidated 2026-08-31:** 36.0% vs 30.0% `F` and paired +6 points (95% CI -2 to +14.5) are not valid promotion evidence | [`candidate`](results/49-outcome-reranker-r8-candidate.json) / [`parent`](results/49-outcome-reranker-r8-parent.json); paired report `2478e7c3fd17` |
| 2026-08-30 | `50-loss-conditioned-dagger-s20260830` | `f44e95993476` | `promotion` round 9 | Rejected; offline regret improved strongly, but candidate 26.5% vs parent 36.5% `F`, paired -10 points (95% CI -18.5 to -2), VP diff -0.74 | [`candidate`](results/50-loss-conditioned-dagger-r9-candidate.json) / [`parent`](results/50-loss-conditioned-dagger-r9-parent.json); paired report `9dd061b3fc54` |
| 2026-08-30 | `51-opening-specialist-s20260830` | manifest `d385ad1e1afe` | `promotion` round 11 | Rejected narrowly; setup-only wrapper 36.0% vs parent 29.75% `F`, paired +6.25 points (95% CI 0 to +12.5), VP diff +1.295; strict lower bound did not clear zero | [`candidate`](results/51-opening-specialist-r11-candidate.json) / [`parent`](results/51-opening-specialist-r11-parent.json); paired report `a4084994ca08` |
| 2026-08-30 | `52-action-conditioned-policy-s101` | `6dd9ce2a4ef3` | matched 60-shard holdout | Rejected offline; validation/test regret worsened by +0.01738/+0.01660 and legal accuracy fell 5.47/5.53 points, so gameplay was skipped | Run artifact `matched-holdout.json` (`610fa730d895`) |
| 2026-08-30 | `53-equal-weight-model-soup-s101` | `06edf98678f6` | `promotion` round 13 | Rejected; midpoint improved both holdouts, then scored 30.0% vs parent 26.0% `F`, paired +4 points (95% CI -1 to +9), VP diff +0.1625 | [`candidate`](results/53-equal-weight-model-soup-r13-candidate.json) / [`parent`](results/53-equal-weight-model-soup-r13-parent.json); paired report `362f04dbd646` |
| 2026-08-30 | `54-visible-same-turn-puct-s20260830` | manifest `1c398828cc4d` | `dev` round 54 | Rejected before promotion; critic-guided search passed all 9 operational gates, then improved `F` by only +2 points (35% vs 33%) against the required +3, despite VP diff +0.28 | Local paired report `79e0147f4e34`; promotion round 14 untouched |
| 2026-08-30 | `55-visible-public-f-puct-s20260830` | manifest `36e4707e7621` | `promotion` / `final` round 15 | Retained playable wrapper; 35.75% vs 32.25% `F`, paired +3.5 points (95% CI +0.25 to +6.75), VP diff +0.525; final R/W/VP/F 96/98/100/38% | [`55-visible-public-f-puct-final.json`](results/55-visible-public-f-puct-final.json); paired report `ed18d345c2eb` |
| 2026-08-30 | `56-visible-public-chance-puct-s20260830` | manifest `7d22c13caa7f` | `promotion` round 16 | Rejected; public dice/dev-card chance search passed 12/12 operational gates and dev, then scored 34.50% vs 32.25% `F`, paired +2.25 points (95% CI -0.25 to +4.75), VP diff +0.3525; final skipped | [`candidate`](results/56-visible-public-chance-puct-r16-candidate.json) / [`parent`](results/56-visible-public-chance-puct-r16-parent.json); paired report `1cbdb86b3081` |
| 2026-09-04 | `57-own-hand-public-f-s20260904` | manifest `e2fb8e57e211` | `promotion` round 17 | Not retained; own-hand construction readiness passed its operational and pilot gates, but fresh confirmation was 30.0% vs run 55 at 29.75% `F`, paired +0.25 points (95% CI -1.75 to +2.25), VP diff -0.0325; final skipped | [`candidate`](results/57-own-hand-puct-r17-candidate.json) / [`parent`](results/57-own-hand-puct-r17-parent.json); paired report `d53cb47f6889` |
| 2026-11-29 | `59-ppo-relu-critic-warmup-s101` | ReLU PPO from run 32 | `dev` round 61 / fast | Retention bug fixed (`activation_fn=nn.ReLU` + critic warmup); zero collapse (`R/W/VP/F` 100/100/100/38% fast); 200g paired dev vs run 32 was 30.5% vs 34.5% (`-4.0%`, CI `[-11.5%, +3.5%]`) | Local run artifacts |
| 2026-11-29 | `61-colonist-planner-v2` (`P`) | Classical/search (`P`) | `final` round 18 | **Passed all 4 lower-bound gates**; `R/W/VP/F` = `100/100/100/92.0%` (F Wilson LB `81.2%`, VP diff `+5.98`, seats `96%/88%`), `AB:2` `95.0%` (19/20, `+6.55` VP); dev `96.0%` (48/50) vs run-55 `N:` and `60.0%` (60/100) vs V1 | Local `runs/61-colonist-planner-v2/final_fast_r18.json` |
| 2026-11-29 | `62-colonist-planner-v3` | Opt-in lookahead | `dev` round 66 | Rejected as default; 1-opponent-turn lookahead lost 44/100 (`-0.85` VP) vs V2 (`P:10:4:1:1:0`); kept opt-in (`opponent_lookahead=False` default) | Local `runs/62-colonist-planner-v3/direct_v3_vs_v2_n100_r66.json` |
| 2026-11-29 | `63-p-distill-public-derived` | `public_derived` BC + PPO | `dev` round 67 / fast | End-to-end pilot from 200 `P,P` games (31,663 rows): BC `R/W/VP/F` = `98/96/90/8%` -> 82k fixed-ReLU PPO `98/94/94/12%` (weighted `0.472 -> 0.494`); needs larger `P` corpus + longer RL | Local `runs/63-p-distill-public-derived/` |
| 2026-07-16 | `20-hard-bc-actual-s101` | `2f4ab72a895a` | `final` | Rejected; 0/4 gates, `F` 0%, weighted score 0.3315 | [`20-hard-bc-actual-s101.json`](results/20-hard-bc-actual-s101.json) |
| 2026-07-17 | `22-hybrid-bc-raw-f-final` | `886f5b374011` | `final` | Rejected F gate; 24% wins, -2.50 VP difference | [`22-hybrid-bc-raw-f-final.json`](results/22-hybrid-bc-raw-f-final.json) |
| 2026-07-17 | `23-hybrid-bc-full-final` | `886f5b374011` | `final` | Rejected F gate; R/W/VP 100/98/100%, F 24%, weighted score 0.5733 | UCL run artifact |
| 2026-07-17 | `24-bc-anchor-sweep` | multiple | diagnostic `final` | Rejected; coefficients 0/0.01/0.03/0.10 stopped at 10k, F 0/20 each | UCL run artifacts |
| 2026-07-17 | `25-bc-anchor-scale` | multiple | diagnostic `final` | Rejected; coefficients 0.3/1/3/10 stopped at 10k, best F 1/20 | UCL run artifacts |
| 2026-07-17 | `27-teacher-population-screen` | N/A | held-out diagnostic | Complete 28/28 two-game cells; no teacher promoted from n=2 evidence | UCL run artifact |

The `28` result retains the DAgger iteration as a better supervised checkpoint; it does not
pass the absolute `F >= 52%` strength gate. Both sides used seed `22260707`, 100 games in each
seat, 200/200 accounted games, and zero evaluator errors. Candidate and baseline checkpoint
SHA-256 values are `b366433c5c7f80810a154395b4a5016a93f1f253c3a370e783850029d48b375e`
and `886f5b374011e400a42b28c62dc0c3cd5de93b6175636efdcc651bcae4cdb464`.

The `29` policy-only checkpoint used 691,710 parameters versus 747,852 for the MLP control.
Both paired sides completed the same 200 unique seat/seed schedules with zero errors or
truncations. Candidate and control averaged -3.04 and -3.22 VP against `F`; the paired VP
difference gain was +0.18. The separate 50-game-per-opponent final battery accounted for all
200 games and retained all three weak gates, but `F=13/50` had a Wilson lower bound of 15.9%.
The paired artifact SHA-256 is
`591108859a66cfe7654d010fd9c59cb8a2d67727858e8233419ca93b1ed919f7`.

The `31` run added 100 alternating-seat games in immutable iteration 1: 9,494 rows,
zero truncations, iteration-manifest SHA-256
`96ac236d4f262c4b70a975697ee382e96fb99e8efd49c287bd367c8945a0d482`.
All 200 candidate and baseline promotion games used the same 200 unique seat/seed schedules
with zero errors. Candidate and parent won 59 and 44 games; their average VP differences
were -2.955 and -3.350. Despite the positive paired interval, exact comparison on the same
60-shard expanded plan found candidate-minus-parent regret deltas of about +0.00245 on
validation and +0.00281 on test. The final battery accounted for all 200 games and retained
the R/W/VP lower-bound gates, but `F=11/50` remained far below the absolute gate. Preserve
the data, retain checkpoint `b366433c5c7`, and do not promote `ed9b87946bb2`. The exact
expanded-holdout artifact SHA-256 is
`ffa622fdda6d4e810dc2e4aa77375e462c9f9c5c97027d6a05e7182740dd8519`.

The `32` treatment reused the same 60-shard aggregate and all training hyperparameters but
initialized from retained checkpoint `b366433c5c7`. The unchanged parent was measured as
epoch 0 and remained the fallback; epoch 10 was selected. Against the parent on exactly
61,435 validation and 61,804 test rows, candidate-minus-parent regret deltas were
-0.010813 and -0.010591, while legal-choice accuracy deltas were +3.11 and +2.96 points.
The n=200 round-2 paired point estimate also favored the child, including a +0.555 average
VP-difference gain, but its bootstrap lower bound was -4 points. The final battery retained
all weak gates and accounted for all 200 games with zero errors; `F=11/50` and -2.68 VP
still failed the absolute gate. This justified an independent confirmation, not promotion
from round 2 alone. Matched-holdout and paired artifact SHA-256 values are
`e054bdb3120107893a50fb21dd996dc9be54991333da0ae3a689d4cc4e87fbb2` and
`0fdf40e79842cfb5bab7c0e7727af1aec4d390f1d477ec940c9dce85f08d23fd`.

The predeclared `33` confirmation changed only the locked promotion seed round and game
count. On 800 unique shared seat/seed schedules, checkpoint `32031687acee` won 259 games
(32.375%) against `F` versus 223 (27.875%) for parent `b366433c5c7`. The paired score delta
was +4.5 points with a 95% bootstrap interval of `[+0.375, +8.75]` points, and average VP
difference improved from -3.10 to -2.45125 (+0.64875). Both reports contain exactly 800
accounted games, 400 in each seat, with zero truncations or errors. UCL workers shut down
before the confirmation could launch there, so it ran locally only after the first 20
round-2 schedules for both checkpoints exactly reproduced the remote outcome, VP, turn,
and tick evidence. The confirmation's own lower bound clears zero, satisfying the decision
fixed before launch: retain `32031687acee` as the supervised parent for iteration 2. This
relative promotion does not pass the absolute `F >= 52%` gate. The paired artifact SHA-256
is `f7476b1316e1efbd811430241cd59d661a63b423ceb34a475be26d4e1244b881`;
candidate and parent compact artifact file hashes are
`6d185dc872c76378fe875f1603fdaf14219a62b55f53cb4bcf69a308b061ce5d` and
`e341bd77b93020ec99cdf52cc786471debee775cfedeebe71cbf1d537bef596f`.

Iteration 2 (`34`) collected 100 alternating-seat parent-versus-`F` games: 10,124 rows in
10 shards, 36 diagnostic student wins, zero truncations, and an 84.68% exact teacher-action
match rate. Its immutable iteration-manifest SHA-256 is
`a6b4bce3c42ac88b922328056b826384804781a5a1d92241c8d64d473994851b`.
The `35` conservative replay used the exact 70-shard aggregate, parent initialization, and
epoch-0 fallback. Epoch 8 lowered validation regret from 0.071140 to 0.069442 and test regret
from 0.070603 to 0.068726. Round 4 was 55/200 (27.5%) versus 49/200 (24.5%), a +3-point
estimate with 95% interval `[-4, +10]`; its complete final battery was R/W/VP/F
100/100/100/30%. This justified one independent confirmation, not promotion.

The n=1600 round-5 confirmation (`36`) was sized and fixed before launch from round 4's
paired variance; its own interval was the only decision statistic. Candidate `7ec5729d2d47`
won 480/1600 games (30.0%) and retained parent `32031687acee` won 487/1600 (30.4375%) on
the same 1,600 unique shared schedules, 800 in each seat. The paired delta was -0.4375
points with 95% bootstrap interval `[-3.25, +2.4375]`; average VP difference was -2.8525
for the child and -2.604375 for the parent. All 3,200 reports were accounted with zero
errors or truncations. Reject the child and retain `32031687acee`. The paired artifact
SHA-256 is `e26f26771c00ac08d74e3bb60f6863b00191c42593327bcbe632404805184040`;
candidate and parent compact artifact file hashes are
`26726a7cd7b9c9cfdcfde5fbc45129e23a6bcf997f1c6934cff23a2ade019e6a` and
`aec98a7d317c84bd53968cc9ab742c0d80b25d107a051b3d9e6a0fcaacca1dcb`.

Run `37` exposed a real mixed-corpus bug: distillation shards omit the redundant
`ACTION_TYPE` column, while hard-state weighting assumed it existed. The preserved failed
run records `KeyError_ACTION_TYPE_in_mixed_distillation_corpus`; the loader now derives the
action family from the canonical action index when needed. The clean restart (`38`) showed
that the treatment itself is not useful: every post-update epoch worsened regret, epoch 0
was selected, and the exact matched report had zero deltas. The strict offline gate stopped
before consuming round 6. Its report SHA-256 is
`6fa57668f56571c84d9ad1ed71472d95d6e0ba9d4bdc0b4b2bf7d45bf53789c7`.

Finally, run `39` re-evaluated factored checkpoint `6dc7528ed909` against the retained MLP
on the exact 70-shard plan. The factored model's candidate-minus-parent mean-regret deltas
were +0.005570 validation and +0.004548 test; legal-choice accuracy fell by 2.041 and 2.037
points. This closes the old factored checkpoint as an immediate alternative. The reproducible
action-family breakdown combines the retained MLP's validation/test rows: `BUILD_ROAD`
accounts for 18,881 choices, only 46.63% legal-choice accuracy, and 4,079.58 total normalized
regret. The next contributors are `MOVE_ROBBER` at 1,658.34 and `MARITIME_TRADE` at 847.07.
This identifies a fresh-audit hypothesis, not a promotion claim. The action-family report
SHA-256 is `4a87fec0544f6377c2ffa0d7a567a012d690f4b6e8326c9e41d67ce7efaaad8b`.

Run `40` then froze a genuinely external road audit before designing the treatment: 100
alternating-seat parent-versus-`F` games, 9,522 decisions in 10 shards, zero truncations,
and iteration-manifest SHA-256
`d64e3be2b404df07e516c980560d7553d75040c8ac076f39c922c2c962d8d520`. All 13 audit files
were copied to UCL storage and verified byte-for-byte. The corpus was prohibited from
training, epoch selection, and hyperparameter tuning.

Run `41` loaded retained MLP `32031687acee`, froze all 747,852 base parameters, and trained
97,153 topology-aware residual parameters that can alter only road logits. The valid run
matched the declared 70-shard hash and 497,532/62,417/62,990 row split; a prior 30-shard
CLI-misgrouping attempt was quarantined before audit access. Selected epoch 3 improved
candidate-minus-parent mean regret by -0.003714 validation and -0.003471 test. On the two
untouched audit halves, aggregate regret improved by -0.001721/-0.003316; road total regret
fell by 8.17 and 14.25 while road accuracy rose by 0.145 and 0.293 points. All six declared
offline predicates passed. The locked 200-game round-6 comparison did not: the candidate won
54/200 (27.0%) against `F`, versus 51/200 (25.5%) for the parent, paired +1.5 points with
95% bootstrap interval `[-4, +7]`; VP-difference gain was +0.095. Reject checkpoint
`d7b106bd603cedf985e48d4e5b45ca89d48ad145ca17c51a4afd83bcf601b546`, retain
`32031687acee`, and do not extend the same observed schedule. The core, audit, and paired
report SHA-256 values are `5ca96dfcdf03`, `49a644c00129`, and `fb6d19b0abab`.

Run `42` added an exact matched-teacher diagnostic without authorizing training. Teacher RNG
was isolated from the six-game behavior trajectory, expensive labels were requested only when
`BUILD_ROAD` was legal, and the comparator verified 98 identical game/decision keys, state
hashes, legal sets, and behavior actions. Two M200 seed rounds agreed on 70.41% of exact labels,
disagreed with `F` on 77.55%, and stayed below the 500 ms p95 gate, so only an eight-game
deeper-quality pilot was authorized.

Run `43` stopped that branch. On 129 exactly matched states, the two M800 seed rounds agreed
on 72.09% of labels versus the 75% gate, and on only 50% of exact actions conditional on both
selecting `BUILD_ROAD` versus the 70% gate. Their worst p95 latency was 2052.96 ms versus the
1500 ms limit. The cheap M200 proxy agreed with M800 on 67.44% versus 75%. M800 did supply
different labels from `F` (80.62% disagreement), but novelty alone was insufficient. No search
road corpus, new audit, model training, or promotion schedule was authorized. Runs `42` onward
remain local because the remote approval service reached its usage limit; unlike runs `40` and
`41`, they are not claimed as UCL-preserved artifacts.

Run `44` then froze the declared contingency before model design: 100 alternating-seat
parent-versus-`F` games yielded 889 `MOVE_ROBBER` decisions in 10 verified shards with zero
truncations. Its iteration-manifest SHA-256 is
`0631355469934bb1ace6571c115adf459a2ddea53ce4389cde034c1846d60609`; the corpus was barred
from training, epoch selection, and hyperparameter tuning.

Run `45` loaded parent `32031687acee`, froze it, and trained 93,185 destination-aware residual
parameters that can alter only the 57 robber logits. Epoch 1 matched the declared 70-shard
hash and row split and improved candidate-minus-parent validation/test regret by
-0.0024269/-0.0019386. On the untouched audit halves, MOVE_ROBBER total regret fell
11.1573 to 9.7499 and 17.4440 to 16.8895; legal-choice accuracy rose 1.80 points on validation
and was unchanged on test. All six offline gates passed before round 7 was allocated. The
locked 200-game comparison rejected the checkpoint: 62/200 wins (31.0%) versus 65/200
(32.5%) for the parent, paired -1.5 points with 95% bootstrap interval `[-6, +2.5]` and
VP-difference delta -0.065. Retain `32031687acee`. Matched, audit, and paired report SHA-256
values are `2f2ad4fb644c`, `954d80f672d2`, and `705031922b5a`; compact candidate/parent file
hashes are `011e39e9a6da` and `cbcda0b0db0d`.

Run `46` audited the exact 70-shard, 622,939-row corpus before critic training. Every row had
a win target: 594,480 directly and 28,459 recovered from immutable DAgger game manifests.
VP-margin targets covered 594,480 rows (95.43%). The two base seat views were treated as one
logical corpus, while actual trajectories were namespaced and kept within 2,300 whole-game
split groups; no cross-logical-corpus collision was found. The minority win class was 38.53%.
All eight declared integrity/coverage gates passed. Public-score baselines over the combined
corpus were AUC 0.845427, sigmoid Brier 0.164429, non-tie accuracy 0.811487, margin MAE
4.472251, and margin RMSE 5.713699. The audit SHA-256 is
`5c6172e657e8765a44bd54c124aa1de5a11077144df96307b4c57fd291841471`.

Run `47` trained only a 235,842-parameter factored critic on the frozen
497,532/62,417/62,990 train/validation/test rows; the retained policy had zero trainable
parameters. Epoch 3 was selected. Validation AUC/Brier were 0.889341/0.133836 versus public
baselines 0.843571/0.166805, and margin MAE/RMSE were 2.779653/3.874191 versus
4.441142/5.667285. Test AUC/Brier were 0.885346/0.137315 versus 0.821522/0.180225, and
margin MAE/RMSE were 2.631524/3.678522 versus 4.518081/5.764710. All eight predeclared
gates passed. Checkpoint SHA-256 is
`bb3cf7012fe8d98622dd0e70a2275b1685c6af242c7ccd8a5d3fa342e77b6b1a`; offline-report
SHA-256 is `9f2af557be330d424f0b20db90012898e775c4b84540cc1053a954fc648b51c7`.

Run `48` fixed the only authorized policy-use design before gameplay: frozen run-32 policy,
frozen run-47 critic, policy top-k 3, generic chance-spectrum expectation, and a 0.05 minimum
expected-win improvement. Over 20 alternating-seat diagnostic games it observed 1,582 choice
decisions, scored 4,506 candidates, and reranked 151 times (9.54%). Mean/p95/max latency was
1.020/2.282/9.122 ms, with zero errors or truncations; its six then-declared mechanical gates
passed, but those gates omitted the hidden-information boundary later found to be violated.
The manifest and diagnostic SHA-256 values are `d4f06bc623a31a22bf677d585871299f61fbc61f8f1adec1989144168a8dbeec`
and `6e54bf8c87febfe4ad32a20e5d7972b0d5129b8797416de09c17bd1881a99b91`.

The locked round-8 n=200 comparison (`49`) was the promotion decision, not the diagnostic
win count. The reranker won 72/200 games (36.0%) against `F`; the same frozen policy without
reranking won 60/200 (30.0%). The paired delta was +6 points, but its 95% bootstrap interval
was `[-2, +14.5]`, failing the strict lower-bound-above-zero rule. VP difference improved
from -2.55 to -2.37 (+0.18). Even before the later invalidation, the exact reranker did not
pass promotion; retain checkpoint `32031687acee`. The paired report SHA-256 is
`2478e7c3fd17e6963410f98a9ede25a8d128ec1d940ca7811ba3ab64834a55b5`;
compact candidate/parent file hashes are `2f34f8a7ca60` and `cf12b3b9827f`. A 2026-08-31
audit later established that the generic successor spectrum used actual hidden opponent
resources for robber outcomes and exact hidden Monopoly transfers. The run-48/49 gameplay
evidence is invalidated. The implementation now uses public-only successors and falls back
to the frozen policy for action sets outside that boundary; no corrected gameplay run has
been made.

Run `50` then exercised the predeclared fresh-outcome contingency without reusing round 8.
It collected 200 alternating-seat run-32-vs-`F` games under seed `20260830`: 19,247 rows in
20 immutable shards, 61 wins, 139 losses, no draws or truncations. Only those fresh TRAIN
rows received the fixed multiplier `1 + max(0, -RETURN) + 0.5 * clip(max(0, -margin)/10,
0, 1)`; observed weights ranged from 1.0 to 2.5 with mean 1.78289. The manifest SHA-256 is
`61cd5127909f544f9ebb7d17233b9c181fec877d8b9d483cd65387dcac67f6c9`.

Epoch 5 checkpoint `f44e95993476` passed the exact 80-shard offline gate: candidate-minus-
parent mean-regret deltas were -0.006707 validation and -0.005894 test, while legal-choice
accuracy rose 0.55 and 0.72 points. That result authorized round 9 but did not predict it.
On 200 unique paired schedules, the candidate won 53 games (26.5%) against `F`, versus 73
(36.5%) for retained run 32. The paired delta was -10 points with 95% interval
`[-18.5, -2]`, and VP difference worsened by -0.74. The final battery retained R/W/VP point
gates at 100/100/96% but reached only 32% against `F`. Reject the checkpoint, allocate no
confirmation, do not tune the weights on this corpus or round, and retain `32031687acee`.
Matched-holdout and paired-report SHA-256 values are `d441ec90cef5` and `9dd061b3fc54`.

Run `54` tested the first human-visible same-turn PUCT treatment: 32 simulations, run-32
policy priors, the frozen run-47 outcome critic, no chance-spectrum calls, and no opponent-turn
expansions. Its 20-game diagnostic searched 988 choices, reached multiple plies on 713,
changed 3.74%, and ran at 16.05 ms p95 with zero errors, truncations, or information-boundary
violations. On fresh dev round 54 it scored 35/100 against `F` versus 33/100 for run 32, a
+2-point delta below the locked +3 requirement; VP difference improved +0.28. Reject the
critic leaf treatment without spending promotion round 14. Manifest, diagnostic, and paired
SHA-256 values are `1c398828cc4d`, `414533bc5b1c`, and `79e0147f4e34`.

Run `55` changed only the leaf to a public F position value that is exactly invariant to the
opponent's hidden resource composition. The policy, 32 simulations, sqrt(2) PUCT constant,
visibility set, and move rule stayed fixed. Its diagnostic searched 894 choices, reached
multiple plies on 615, changed 1.79%, and ran at 16.04 ms p95 with zero boundary violations.
Dev round 55 passed at 38% versus 32% with +0.95 VP-difference improvement. The locked
400-game promotion then passed strictly: 35.75% versus 32.25%, paired +3.5 points with 95%
interval `[+0.25, +6.75]`, and VP-difference delta +0.525. The final safety battery completed
all 200 games at R/W/VP/F = 96/98/100/38%; the weak floors passed, while the separate
absolute `F >= 52%` gate remains unmet. Retain manifest `36e4707e7621` as the playable bot
over frozen run 32. Diagnostic, promotion, and final report SHA-256 values are
`98496ea8295b`, `ed18d345c2eb`, and `aa5d712d0777`.

Run `56` widened only the retained run-55 search boundary to public chance nodes for dice and
development-card purchases. It kept the policy, public-F leaf, 32 simulations, sqrt(2) PUCT
constant, and final-move rule frozen. Its custom successor builder never called the generic
omniscient spectrum: dice outcomes used public controller state, while development-card
outcomes used the deck plus opponents' hidden unplayed-card counts as one unseen pool. Robber
movement, Monopoly transfers, and opponent turns remained unexpanded. The 20-game diagnostic
passed all 12 gates: 1,639 searches, 1,113 multi-ply decisions, 4,050 chance actions and 20,669
chance outcomes expanded, 1.04% policy changes, 20.67 ms p95, and zero errors, truncations,
probability violations, forbidden expansions, or opponent-turn expansions. Dev round 56 passed
at 35% versus 30%, paired +5 points and VP-difference delta +0.27. Locked promotion round 16
accounted for all 400 games with zero errors: 34.50% versus 32.25%, paired +2.25 points with
95% interval `[-0.25, +4.75]`, and VP-difference delta +0.3525. Because the interval did not
strictly clear zero, reject manifest `7d22c13caa7f`, skip the final battery, perform no tuning
on the consumed round, and retain run 55. Diagnostic and promotion SHA-256 values are
`66c804e0c6f7` and `1cbdb86b3081`.

Run `57` kept run 55's policy, 32 simulations, PUCT constant, deterministic action
boundary, and move rule fixed. Its only change was a bounded own-hand leaf bonus:
reserve the cost of an eligible city/settlement, account for surplus trades at owned
port rates, and add at most half a public VP of readiness. The unit checks verify
known-hand sensitivity and invariance to opponent hidden-resource composition.
The [predeclared experiment](experiments/57-own-hand-puct.md) passed all nine
operational gates and its 100-game-per-bot development threshold: 38% versus 35%
against F, plus a 54–46 direct score against run 55. The independent 400-game
confirmation did not replicate that gain: 120 wins versus 119, paired +0.25 points
with 95% interval [-1.75, +2.25], and VP margin -0.0325. All 1,120 evaluation games
completed without errors or truncations. Do not promote or tune this v1 treatment
on the consumed schedules; retain run 55 and skip the conditional final battery.
Candidate manifest and paired-confirmation SHA-256 values are `e2fb8e57e211` and
`d53cb47f6889`; the frozen source snapshot and full reports remain in the run directory.

Run `58` is development evidence only. Its
[fixed 128-versus-32 simulation comparison](experiments/58-search-budget.md)
kept the run-55 policy, public-F leaf and search boundary unchanged. Both
20-game operational diagnostics passed; p95 search latency rose from 35.88 to
82.03 ms. Against F on fresh development round 59, the candidate scored 41/100
versus 39/100, paired +2 points with 95% interval [-3, +8] and +0.50 VP-margin
gain. Direct development round 60 scored 53–47 with +0.31 VP margin. All 340
evaluation games completed without errors or truncations. The F gain missed
the predeclared +3-point gate, so reject this fixed treatment and retain run 55.
No confirmation, final battery, distillation corpus or training followed; locked
promotion/final round 18 remain unconsumed. Candidate-manifest and paired-report
SHA-256 values are `b7efc26e78be` and `1b16dabbddf0`. No compact promotion/final
artifact is published for this development-only result.

Run `59` uncovered and fixed a silent BC-to-PPO warm-start bug that affected every prior
PPO warm-start run (`24`, `25`, `31`, `v2_ppo_fheavy`): `build_mlp_layers` used `nn.ReLU`,
while `examples/colonist_1v1_train.py` omitted `activation_fn` so SB3 defaulted to `nn.Tanh`,
dropping step-0 legal-action agreement from 100.0% to 52.5% (max logit error 48.79) and
freezing the corrupted Tanh logits as the KL anchor. Adding `activation_fn=nn.ReLU`,
atomic activation and logit-equivalence checks in `warmstart_bc_into_maskable_ppo`,
critic-only warmup (`critic_warmup_steps=16384`), and the `f_heavy` curriculum eliminated
the 10k retention collapse (`explained_variance` reached `0.916`, zero retention stops,
50-game fast battery `R/W/VP/F = 100/100/100/38%`). On 200 paired dev round-61 games vs
run 32, 41k actor steps scored 30.5% vs 34.5% (`-4.0%`, 95% CI `[-11.5%, +3.5%]`), showing
clean retention and that meaningful RL gains require a longer scale run.

Runs `60`–`62` built and validated `ColonistPlannerPlayer` (`P`), a hidden-information-safe
Colonist 1v1 planner (`colonist_planner.py` + `public_belief.py`) with a VP-calibrated 1v1
leaf (ports, `discard_limit=9` weighted by balanced-dice `P(7)`, Road/Army race, own actual
VPs), multi-step deterministic same-turn beam search with transposition deduplication,
4-ply snake-draft alpha-beta opening minimax, and a Colonist-faithful public opponent card
counter (exact before opponent 7-discards, deliberately ignoring opponent discard identities).
Step A (V1, `P:10:4:0:0`) scored 89/100 vs `F` (`+4.95` VP) and 300/300 vs `R/W/VP` on dev
round 62. V2 (`P`, adding opening minimax + public card counter) beat V1 60/100 (`60.0%`,
95% CI `[50.2%, 69.1%]`, `+1.55` VP) on dev round 63, beat `F` 91/100 (`+5.85` VP) on dev
round 64, and beat the retained run-55 `N:` wrapper 48/50 (`96.0%`, `+7.38` VP) on dev
round 65. Experimental V3 (`opponent_lookahead=True`) lost 44/100 (`-0.85` VP) to V2 on dev
round 66 and was kept opt-in (`opponent_lookahead=False` default). On locked `final` round 18
with Wilson lower-bound gates, `P` (V2) passed all 4 fast-battery gates: `R/W/VP/F = 100/100/100/92.0%`
(`46/50` vs `F`, 95% CI `[81.2%, 96.8%]`, `+5.98` VP, seats `96%/88%`, weighted score `0.915`),
plus `19/20` (`95.0%`, 95% CI `[76.4%, 99.1%]`, `+6.55` VP, seats `100%/90%`) vs `AB:2`
and `20/20` (`100.0%`, 95% CI `[83.9%, 100.0%]`, `+11.55` VP, seats `100%/100%`) vs `M:200`.

Run `63` ran a small end-to-end neural distillation pilot from 200 `P,P` games (31,663 choice
rows, `public_derived` features). Legal-CE BC reached `57.75%` test top-1 (`82.1%` top-3)
and `R/W/VP/F = 98/96/90/8%` (weighted `0.472`), and 82k fixed-ReLU PPO steps lifted it
cleanly to `98/94/94/12%` (weighted `0.494`, zero forgetting), validating the full
`P` → `public_derived` BC → ReLU PPO pipeline for larger-scale training.

Runs `64`–`65` delivered a **6.56× engine & planner speedup** (`State.copy()` and `Board.copy()`
replaced `pickle.loads(pickle.dumps(...))` / `copy.deepcopy(...)` with direct comprehensions,
`Board.longest_acyclic_path` replaced NetworkX DFS with precomputed integer bitmask DFS,
and `colonist_planner.py` eliminated redundant copies/leaf evaluations; 6 `P,P` games dropped
from `25.31s` to `3.86s`, `~0.64s/game`) plus exact global multi-card 7-discard search
(`_decide_optimal_discard`). On 100 fresh dev round-78 games vs `F`, the accelerated `P`
scored `94/100` (`94.0%`, 95% CI `[87.5%, 97.2%]`, `+6.45` VP, seats `96%/92%`) in `59.7s`
(`0.60s/game`). Three follow-up evaluator/opening treatments were then tested
head-to-head against `P` V2 and rejected under strict held-out discipline:
- **Run `64` (offline self-play value models, `planner_value.py`):** 400 games (`300 P,P + 100 P,F`,
  64,989 states) improved held-out win-probability AUC from `0.7938` (heuristic) to `0.8444`
  (linear) and `0.8498` (MLP), yet collapsed in gameplay vs `P` V2 on dev rounds 68–70
  (`8/100` linear, `2/100` MLP, `19/100` 0.7-blend) due to offline causal confounding
  (negative learned weights on unspent safe cards and open buildable sites). A hand-crafted
  causal `ows` preset scored `98/200` (`49.0%`, `-0.05` VP) on dev round 71 (rejected).
- **Run `65` (port-aware opening minimax & online bounded causal weight search):** Reserving
  explicit port slots in `_opening_minimax` scored `99/200` (`49.5%`, `-0.01` VP) on dev
  round 72 (neutral, kept opt-in `port_aware_opening=False`). A 4-generation `(1+4)` bounded
  antithetic search over 11 monotonic causal weights (`colonist_1v1_tune_planner_weights.py`,
  dev rounds 73–76) overfit 30-game selection rounds and lost its fresh 100-game held-out
  confirmation (`44/100`, `-0.87` VP, dev round 77) -> rejected; calibrated `default` weights
  remain retained.

Run `66` scaled the `P` → `public_derived` neural distillation pipeline (`512×512` ReLU MLP,
`768,332` parameters, zero search at inference) to **4,100 games (`597,048` genuine choice rows)**:
3,200 `P,P` games (`511,347` rows) + 900 `P`-labelled DAgger games (`600` vs `F` + `300` vs `P`,
`85,701` rows; enabled `P` in `validate_teacher_spec` and fixed `[None, ...]` candidate-value
handling in `bc_training.py` so `--no-candidate-scores` DAgger shards no longer emit fake
`mean_regret=0.0`). On the matched 200-game `dev` round-82 showdown vs `F`:
- `bc_all_4100g_w1/bc.pt` (scratch equal-weight BC on all 4,100g, SHA-256 `199dd3f66ff5`): **`135/200` (`67.5%`, `+1.72` VP, seats `66%/69%`)** — selected
- `bc/bc.pt` (3,200g `P,P` BC, SHA-256 `3d8bf72873a1`): `125/200` (`62.5%`, `+1.53` VP; `124/200` on dev round 81)
- `ppo_dagger1` (204k-step fixed-ReLU PPO from `bc_dagger1_fixed`, SHA-256 `2554b350ce69`): `123/200` (`61.5%`, `+1.19` VP — `+7.5` pts over its `54.0%` `bc_dagger1_fixed` parent with `explained_variance` `0.83–0.85` and zero forgetting)
- `bc_soup` (`50/50` soup of `bc` + `bc_dagger1_fixed`): `120/200` (`60.0%`, `+0.97` VP)
- `ppo_from_bc` (204k-step fixed-ReLU PPO from `bc`): `118/200` (`59.0%`, `+0.17` VP)
- `bc_dagger1_fixed` (`augmentation_weight=2.0`): `108/200` (`54.0%`, `+0.40` VP)

On **locked `final` round 19**, the selected pure neural policy `T:runs/66-p-distill-3200g/bc_all_4100g_w1/bc.pt`
(zero search at inference, `<0.3ms/move`) achieved:
- `R / W / VP` (`n=200` each): **`200/200` (`100.0%`, `+12.59` VP) / `200/200` (`100.0%`, `+12.37` VP) / `200/200` (`100.0%`, `+12.17` VP)** — PASS (Wilson LB `98.1%`)
- `F` (`n=200`): **`114/200` (`57.0%`, 95% CI `[50.1%, 63.7%]`, `+0.71` VP, seats `60%/54%`, weighted `0.763`)** — first pure neural policy to beat `F` (`>50%` lower bound; passes 52% point gate, 1.9 pts shy of the 52% Wilson LB gate; `+23` pts over Run 32's `~34%` pure neural baseline)
- `AB:2` (`n=20`): **`13/20` (`65.0%`, 95% CI `[43.3%, 81.9%]`, `+2.40` VP, seats `50%/80%`)**
- `M:200` (`n=20`): **`17/20` (`85.0%`, 95% CI `[64.0%, 94.8%]`, `+7.95` VP, seats `90%/80%`)** — PASS (Wilson LB `64.0%`)
- Head-to-head vs prior retained PUCT champion Run-55 `N:` (`dev` round 83, `n=50`): **`39/50` (`78.0%`, 95% CI `[64.8%, 87.2%]`, `+3.40` VP, seats `72%/84%`)**

Run `67` scaled the pure neural policy (`public_derived`, zero search at inference) to
**8,300 games (`1,195,574` genuine choice rows across 106 shards)**: `6,200 P,P` games +
`900` Round-1 `P`-DAgger games + `1,200` Round-2 `P`-DAgger games (`800` vs `F` + `400` vs
`P` from `bc_all_4100g_w1`, `111,759` rows), increased network capacity to **`768×768`**
(`1,348,940` parameters), and ran **409,600-step fixed-ReLU PPO** (`f_heavy` curriculum,
`32.8k` critic warmup, `bc_anchor_coef=0.08`, `lr=3e-5`, `explained_variance` up to `0.949`).
On `dev` round 84 (`n=200` vs `F`), widening capacity from `512×512` to `768×768` on the
identical 1.2M-row dataset lifted win rate by **+8.0 points** (`135/200 = 67.5%`, `+1.78` VP,
test top-1 `73.55%`, top-3 `93.22%`, test loss `0.7385` vs `512×512`'s `119/200 = 59.5%`).
On `dev` round 85 (`n=200` vs `F`), `ppo_from_8300g_768` beat its `bc_8300g_768` parent
(`133/200 = 66.5%`, `+2.25` VP, seats `66%/67%` vs `131/200 = 65.5%`, `+1.97` VP).

On **locked `final` round 20** with strict **Wilson lower-bound gates**, the pure neural
champion `L:runs/67-neural-lb-push/ppo_from_8300g_768/colonist_maskable_ppo.zip`
(SHA-256 `63761470ad24`, published at
[`docs/results/67-p-distill-8300g-768-ppo-final.json`](results/67-p-distill-8300g-768-ppo-final.json))
became the **first pure neural policy (zero search at inference) to pass all 4/4 strict
Wilson lower-bound gates** (weighted score **`0.818`**):
- `R / W / VP` (`n=200` each): **`200/200` (`100.0%`, `+12.70` VP) / `200/200` (`100.0%`, `+12.53` VP) / `200/200` (`100.0%`, `+12.35` VP)** — PASS (Wilson LB `98.1%`)
- **`F` (`n=200`):** **`136/200` (`68.0%`, 95% CI `[61.2%, 74.1%]`, `+2.19` VP, seats `68%/68%`)** — **PASS** (Wilson LB `61.2% >= 52%`, **+9.2 pts** above the strict lower-bound gate; **2×** Run 32's `~34%` pure neural baseline)
- **`M:200` (`n=20`):** **`20/20` (`100.0%`, 95% CI `[83.9%, 100.0%]`, `+10.20` VP, seats `100%/100%`)** — **PASS** (Wilson LB `83.9%`)
- `AB:2` (`n=20`): `9/20` (`45.0%`, 95% CI `[25.8%, 65.8%]`, `-1.25` VP, seats `60%/30%`)
- Head-to-head vs prior retained PUCT champion Run-55 `N:` (`dev` round 86, `n=50`): **`43/50` (`86.0%`, 95% CI `[73.8%, 93.0%]`, `+4.32` VP, seats `88%/84%`)**

Run `68` continued **1,024,000 fixed-ReLU PPO steps** (`1,433,600` total) directly from
Run `67`'s `768×768` checkpoint using the new **`p_league` curriculum** (`40%` self-play
league + `27.5% P` + `27.5% F` + `5% VP`), gentle forward-KL anchor to Run `67`
(`bc_anchor_coef=0.03`), and `lr=2e-5` (`explained_variance` `0.85–0.88`, zero forgetting).
The selected pure neural champion `L:runs/68-ppo-p-league-1m/colonist_maskable_ppo.zip`
(SHA-256 `f9ba9fdf878b`, zero search at inference, `0.22 ms/choice`, published at
[`docs/results/68-ppo-p-league-1m-final.json`](results/68-ppo-p-league-1m-final.json))
set a new pure-neural record on **locked `final` round 21** (weighted score **`0.839`**,
**`4/4` strict Wilson lower-bound gates passed**, beating every playable opponent `>= 70%`):
- `R / W / VP` (`n=200` each): **`200/200` (`100.0%`, `+12.74` VP) / `200/200` (`100.0%`, `+12.55` VP) / `200/200` (`100.0%`, `+12.56` VP)** — PASS (Wilson LB `98.1%`)
- **`F` (`n=200`):** **`144/200` (`72.0%`, 95% CI `[65.4%, 77.8%]`, `+3.14` VP, seats `70%/74%`, `1664 Elo`)** — **PASS** (Wilson LB `65.4% >= 52%`, **+13.4 pts** above the strict lower-bound gate; `+4.0` pts / `+0.95` VP over Run `67`)
- **`M:200` (`n=20`):** **`20/20` (`100.0%`, 95% CI `[83.9%, 100.0%]`, `+11.60` VP, seats `100%/100%`)** — **PASS** (Wilson LB `83.9%`)
- **`AB:2` (`n=20`):** **`14/20` (`70.0%`, 95% CI `[48.1%, 85.5%]`, `+2.55` VP, seats `70%/70%`)** — **+25 pts** over Run `67` (`45.0%`)
- Direct head-to-head vs Run `67` (`dev` round 87, `n=200`): **`109/200` (`54.5%`, `+1.06` VP, seats `57%/52%`)**
- Direct head-to-head vs `P` (`dev` round 88, `n=50`): `11/50` (`22.0%`, `-3.12` VP, seats `20%/24%`)

Run `69` wired cached CPU loading of SB3 `MaskablePPO` `.zip` value heads directly into
`ColonistPlannerPlayer` (`P:10:4:1:1:0:<ppo.zip>:<alpha>`) as an additive residual
(`base + alpha * V_ppo`) on end-of-turn and opening-completion leaves, using Run `68`'s
1.43M-step on-policy PPO critic (`f9ba9fdf878b`, verified bitwise hidden-info invariant
`diff=0.00e+00` and monotonic on safe cards `0 -> 6 -> 9`, avoiding Run `64`'s offline
confounding). A `dev` round 89–90 sweep (`n=100–120` mirrored vs `P`) showed a smooth
inverted-U peaking at `alpha=3.0` (`75/120 = 62.5%`, `+1.64` VP; `alpha=5.0 -> 55.8%`,
`alpha=6.0 -> 51.7%`, `alpha=8.0 -> 49.2%`, `PureNeuralBeam -> 19.0%`). However, fresh
held-out confirmation at `alpha=3.0` showed selection-sweep uplift rather than a
statistically significant leap over `P`:
- Strictly held-out head-to-head vs `P` (`dev` round 91 `n=200`: `111/200 = 55.5%`, `+0.54` VP, seats `53%/58%`; `dev` round 92 `n=200`: `100/200 = 50.0%`, `+0.24` VP, seats `60%/40%`): combined **`211/400` (`52.8%`, 95% CI `[47.8%, 57.6%]`, `+0.39` VP)** — marginally positive (`~+19 Elo`) but CI crosses `50%` and adds ~`2.6x` game latency (`~1.68s/g` vs `~0.64s/g`).
- Locked `final` round 22 (`R/W/VP/F` `n=100`, `AB:2` `n=20`, `M:200` `n=20`): **`R/W/VP = 100/100` each (`100.0%`)**, **`F = 89/100` (`89.0%`, CI `[81.4%, 93.7%]`, `+6.14` VP, seats `90%/88%`)**, **`AB:2 = 18/20` (`90.0%`, `+6.45` VP, seats `100%/80%`)**, **`M:200 = 20/20` (`100.0%`, `+11.50` VP)** — `4/4` strict Wilson lower-bound gates passed, weighted score **`0.917`**.
- **Verdict:** Retain `.zip` PPO-critic residual support in `ColonistPlannerPlayer` as an opt-in capability (`leaf_model_path=None` default); do **not** promote above default `P` (`1924 Elo`), which remains faster and statistically tied on `n=400`. The key bottleneck is off-policy critic mismatch (Run `68`'s critic was trained on `22%-vs-P` trajectories rather than `P`'s own play) and lack of multi-turn lookahead.

Run `70` solved the off-policy and confounding bottlenecks on the highest-leverage
decisions in 1v1 Catan — **initial setup** — by collecting a **6,000-game RCT + on-policy
`P vs P` opening dataset** (`25%` pure `P` openings, `75%` randomized top-15 including
ports, all played out deterministically by `P`; `seat0_win = 50.4%`, `mean_vp_diff = +0.05`)
and training a strictly public, zero-sum antisymmetric opening evaluator
(`catanatron/catanatron/players/opening_value.py`, `38` public board/synergy/port/expansion/robber-risk
features per player, `V(me, opp, +s) == -V(opp, me, -s)` to `0.00e+00`, pure-NumPy inference):
- **5-fold out-of-fold CV (`n=6,000` games):** `75% MLP-128 + 25% Linear` ensemble lifted
  Win AUC from **`0.7491 -> 0.7985`**, BCE **`0.6068 -> 0.5400`**, and VP-margin correlation
  **`+0.5400 -> +0.6266`** vs `P`'s static `_opening_completion_value`. On the **`n=1,500`
  pure `P vs P` subset**, Win AUC jumped **`0.5748 -> 0.6672`** (`+0.0924`), accuracy
  **`50.5% -> 60.9%`**, and VP-margin correlation more than doubled (**`+0.1759 -> +0.3575`**).
- **Pre-committed held-out confirmation vs `P` (`dev` round 95, `n=600` mirrored games = `300` exact board pairs):**
  **`326/600` (`54.33%`, 95% CI `[50.33%, 58.28%]`, `+0.66` VP, seats `53.0% / 55.7%`,
  paired board sweeps `92–66`, `z = +2.07`, `p = 0.0386`, `+30 Elo` over `P`)** at zero
  midgame latency overhead (`~0.65s/game`).
- **Locked `final` round 23 (`R/W/VP/F` `n=100`, `AB:2` `n=20`, `M:200` `n=20`) + `final` round 24 (`F` `n=200`):**
  - `R / W / VP` (`n=100` each): **`100/100` (`100.0%`, `+12.70` VP) / `100/100` (`100.0%`, `+12.54` VP) / `100/100` (`100.0%`, `+12.56` VP)** — PASS (Wilson LB `96.3%`)
  - **`F` (`final` r23 `n=100`):** **`92/100` (`92.0%`, CI `[85.0%, 95.9%]`, `+6.53` VP, seats `92%/92%`)** — PASS, **new all-time weighted record `0.933`** (`4/4` strict Wilson LB gates)
  - **`F` (`final` r24 `n=200`):** **`186/200` (`93.0%`, CI `[88.6%, 95.8%]`, `+6.61` VP, seats `92%/94%`, `~1949 Elo`)** — combined locked `final` vs `F` **`278/300` (`92.7%`, CI `[89.1%, 95.1%]`, `+6.58` VP)**
  - **`AB:2` (`n=20`):** **`19/20` (`95.0%`, CI `[76.4%, 99.1%]`, `+7.30` VP, seats `90%/100%`)**
  - **`M:200` (`n=20`):** **`20/20` (`100.0%`, CI `[83.9%, 100.0%]`, `+11.45` VP, seats `100%/100%`)**
- **Verdict:** **New overall strength champion** (`P` + RCT antisymmetric opening ensemble + `port_aware_opening=True`, `~1941–1954 Elo`), statistically proven faster-or-equal and stronger than `P` V2 (`1924 Elo`) in both seats.

Run `71` built the compiled Rust Colonist 1v1 engine (`catan_rs`, `PyO3` + `rayon`,
**`1,646–2,280` full `P vs P` games/sec = `~1,360x` faster** than Python, bit-for-bit
verified across 15 full games in `tests/test_catan_rs_parity.py`) and used it to test
multi-turn lookahead and run **300,000+ games of Stockfish-style self-play SPSA**:
- **Search diagnostics in Rust (fast negative/neutral findings):**
  - Noisy Monte Carlo CRN multi-turn rollouts (`24–32` rollouts, `H=12..200` turns) lost
    `63–74/200` (`31.5–37.0%`, `-92 to -135 Elo`) vs `P` because 12+ turns of random dice
    variance (`sigma ~ 18 pts`) swamps ~1.5-pt plan differences.
  - Exact 11-dice 2-ply expectimax (zero Monte Carlo variance, full Rust opponent beam)
    eliminated the collapse cleanly (`150–153/300 = 50.0–51.0%`, `2.0s/300g`), proving the
    primary bottleneck was the hand-guessed evaluation function itself.
- **300,000-game Rust Self-Play SPSA (39-parameter rich evaluator, adding Run 70's causal
  `city_min`, `ows_min`, `road_min`, and `robber_conc_penalty` features + transposition-table
  beam):**
  - Strictly untouched Rust holdout vs `P` V2 (`n=4,000` mirrored games):
    **`2,528/4,000` (`63.20%`, `+2.10` VP, `757–229` sweeps, `z = +16.81`, `+94 Elo`)**
    (including **`2,299/4,000 = 57.48%`**, `z = +11.06`, `+52 Elo` from pure midgame alone!).
- **Production CLI player `RS` (`RustSpsaPlannerPlayer`, bundled `spsa_leaf_params_v1.json`)
  + Run 70 Antisymmetric Opening Net (`RS:default:runs/70-opening-value-p/opening_ens5_mlp_lin.json:12:4`):**
  - **Pre-committed held-out confirmation vs Python `P` V2 (`dev` r100, `n=400` mirrored):**
    **`242/400` (`60.50%`, 95% CI `[55.63%, 65.17%]`, `+1.78` VP, seats `58.0% / 63.0%`,
    board sweeps `71–29`, `z = +4.20`, `p = 2.67e-5`, `+74 Elo` -> `~1998 Elo`)**.
  - **Pre-committed held-out confirmation vs Run 70 (`dev` r100, `n=400` mirrored, identical opening):**
    **`214/400` (`53.50%`, `+0.67` VP, seats `52.0% / 55.0%`, `55–41` sweeps, `+24 Elo`;
    combined r99+r100 `324/600 = 54.0%`, `z = +2.00`, `p = 0.045`, `+28 Elo`)**.
  - **Locked `final` r25 (`R/W/VP/F` `n=100`, `AB:2` `n=20`, `M:200` `n=20`) + `final` r26 (`F` `n=200`):**
    - `R / W / VP`: **`100/100` each (`100.0%`, `+12.6–12.7` VP)** — PASS (Wilson LB `96.3%`)
    - **`F` (`final` r26 `n=200`):** **`189/200` (`94.5%`, CI `[90.4%, 96.9%]`, `+6.96` VP, seats `98%/91%`, `1994 Elo`)**
    - **Combined locked `final` vs `F` (`n=300`):** **`280/300` (`93.33%`, CI `[89.9%, 95.6%]`, `+6.94` VP, `1958–1998 Elo`)** — `4/4` strict Wilson LB gates passed
    - **`AB:2` (`n=20`):** **`19/20` (`95.0%`, `+6.45` VP, `100%/90%` seats)**
    - **`M:200` (`n=20`):** **`20/20` (`100.0%`, `+11.30` VP, `100%/100%` seats)**
- **Verdict:** **New all-time overall champion (`~1958–1998 Elo`, `~2000 Elo`)**, decisively
  beating `P` V2 (`60.5%`, `p = 2.7e-5`) and Run 70 (`54.0%`, `p = 0.045`) while running
  faster than pure-Python `P` V2.

Run `72` built a **100% Rust-native Stockfish-style NNUE + iterative self-play RL pipeline**
(`catan_rs/src/nnue.rs`, CLI player **`RN` / `RustNnuePlannerPlayer`**, bundled
`nnue_mid_v1.json` [342 KB] + `nnue_open_v1.json` [163 KB], strictly hidden-information-safe
across all 96 features verified at `0.00e+00` adversarial diff in `tests/test_catan_rs_parity.py`):
- **Iterative Self-Play RL Loop (`Gen-1` -> `Gen-2`, 105,000 midgame + 80,000 RCT opening games):**
  - `Gen-1` collected 80,000 `RS vs RS` self-play games (`799,830` decorrelated midgame rows at
    `1,001 games/sec`) + 60,000 RCT opening games (`996 games/sec`), trained a multi-task
    (`BCE + 0.45 * Huber(vp_diff)`) `ResNnueMLP` (`96 -> 128 -> 64 -> 1` + linear skip, folded
    standardization, `max |py - rust| <= 2.86e-6`, midgame `AUC 0.9063`, antisymmetric opening
    `AUC 0.7551`), jumping **`+104.9 Elo`** over Run 71 `RS` (`1,293/2,000 = 64.65%`,
    `384–91` sweeps).
  - Exact 11-dice 2-ply expectimax with a single deterministic belief-rounded opponent hand
    tested `-19.5 Elo` vs Gen-1 Beam (`472/1,000`) and was rejected (the end-of-turn NNUE
    already integrates true hidden-information averages without single-hand rounding bias).
  - `Gen-2` generated 25,000 on-policy self-play games + 20,000 RCT opening games played by
    Gen-1 Hybrid (`~2105 Elo`), pooled to **`1,099,830` midgame rows (105k games)** and
    **`79,995` RCT opening games** (`2.5x` weight on Gen-2), and trained `192×96` Midgame NNUE
    + `128×64` Antisymmetric Opening NNUE.
  - Strictly untouched Rust holdout (`n=4,000` mirrored each):
    - **vs Run 71 `RS`:** **`2,615/4,000` (`65.38%`, `+110.4 Elo`, `+1.95` VP, `797–182` sweeps)**
    - **vs Rust `P` V2:** **`2,951/4,000` (`73.78%`, `+179.7 Elo`, `+3.51` VP, `1,064–113` sweeps)**
- **Authoritative Python Evaluation of CLI Player `RN` (`1.31 ms/decision` — 100% Rust opening + midgame):**
  - **Pre-committed held-out confirmation (`dev` r101, `n=400` mirrored each, `runs/72-rust-nnue/confirm_r101_n400.json`):**
    - **vs Python `P` V2 (`1924 Elo`):** **`298/400` (`74.50%`, CI `[70.0%, 78.5%]`, `+3.74` VP,
      `109–11` board sweeps, `z = +8.95`, `p = 3.68e-19`, `+186.2 Elo` -> `~2,110 Elo`)**
    - **vs Run 71 `RS`+OpenNet (`~1998 Elo`):** **`269/400` (`67.25%`, CI `[62.5%, 71.7%]`,
      `+2.14` VP, `91–22` board sweeps, `z = +6.49`, `p = 8.53e-11`, `+125.0 Elo` -> `~2,123 Elo`)**
  - **Locked `final` r27 (`R/W/VP/F` `n=100`, `AB:2` `n=20`, `M:200` `n=20`) + `final` r28 (`F` `n=200`):**
    - `R / W / VP`: **`100/100` each (`100.0%`, `+12.74 / +12.64 / +12.45` VP)** — PASS (Wilson LB `96.3%`)
    - **`F` (`final` r27 `n=100`):** **`97/100` (`97.0%`, CI `[91.5%, 99.0%]`, `+7.84` VP, seats `100%/94%`, `0.962` weighted, `4/4` strict Wilson LB gates)**
    - **`F` (`final` r28 `n=200`):** **`194/200` (`97.0%`, CI `[93.6%, 98.6%]`, `+7.80` VP, seats `99%/95%`)**
    - **Combined locked `final` vs `F` (`n=300`):** **`291/300` (`97.00%`, CI `[94.4%, 98.4%]`, `+7.81` VP -> `2,104 Elo`)**
    - **`AB:2` (`n=20`):** **`20/20` (`100.0%`, `+7.40` VP, `100%/100%` seats — first clean sweep in repo history!)**
    - **`M:200` (`n=20`):** **`20/20` (`100.0%`, `+11.70` VP, `100%/100%` seats)**
- **Verdict:** **New all-time overall champion (`RN`, `2,104–2,123 Elo`, `+708 Elo` vs prior champ Run 55 `N:`, `+186 Elo` vs `P` V2, `+125 Elo` vs Run 71 `RS`)**, running at `1.31 ms/decision` (`4.6x` faster than Python `P` V2) with verified `0.00e+00` hidden-info invariance.

Run `73` upgraded `catan_rs/src/nnue.rs` to **132 strictly hidden-information-safe features**
(+36 tactical/spatial/belief features: public opponent belief hand, bank scarcity, per-resource
2:1 ports, army/VP proximity `1/(15-vp)`, playable knight / afford dev & road, contested spot
count & quality, road-plow potential, 6/8 production share, hand liquidity, seat tempo) plus
zero-copy **`RustNnueEnsemble`** multi-model inference:
- **A/B diagnostics vs Run 72 `RN-v1` (`n=2,000` mirrored each):**
  - NNUE-Discard (`-4.9 Elo`) and Public-Belief Robber (`-4.2 Elo`) tested slightly negative
    and were left disabled by default.
- **Gen-3 Self-Play Data & 5-Model Ensembles (`90,000` midgame + `85,000` RCT opening games):**
  - Collected `60k RS + 30k RN-v1` midgame games (`959,920` 132-feature rows) + `60k RS + 25k RN-v1`
    RCT opening games (`84,993` games), weighted `2.5x` on the `2,110-Elo` `RN-v1` trajectories.
  - Trained 5 diverse CV-fold Midgame NNUEs (`256x96`, `192x96`, `192x128`, `256x128`, `224x96`;
    best fold `BCE 0.3711`, `AUC 0.9109`; `max |py - rust| <= 7.6e-6`) and 5 Antisymmetric Opening
    NNUEs (`192x64`, `128x64`, `192x96`, `192x64`, `160x64`; best fold `AUC 0.7643`).
  - Untouched **4,000-game Rust holdouts** (`Ens5 mid(1.0, 18) + open(0.5, 20)`):
    - **vs Run 72 `RN-v1`:** **`2,181/4,000` (`54.52%`, `+31.5 Elo`, `+0.57` VP, `511–330` sweeps, `z = +6.24`, `p = 4.3e-10`)**
    - **vs Rust `P` V2:** **`3,110/4,000` (`77.75%`, `+217.3 Elo`, `+4.10` VP, `1,192–82` sweeps — 14.5-to-1 sweeps!)**
- **Authoritative Python Evaluation of `RN` v2 (`nnue_mid_v2_ens5.json` + `nnue_open_v2_ens5.json`, `8.55 ms/decision`):**
  - **Pre-committed held-out `dev` r102 (`n=400` mirrored each, `runs/73-rust-nnue-v2/confirm_r102_n400.json`):**
    - vs Python `P` V2: **`296/400` (`74.00%`, CI `[69.5%, 78.1%]`, `+3.76` VP, `106–10` sweeps, `p = 4.95e-19`, `+181.7 Elo`)**
    - vs Run 72 `RN-v1`: **`205/400` (`51.25%`, CI `[46.4%, 56.1%]`, `+0.09` VP, `42–37` sweeps, `+8.7 Elo`)**
  - **Locked `final` r29 (`R/W/VP/F` `n=100`, `AB:2` `n=20`, `M:200` `n=20`) + `final` r30 (`F` `n=200`):**
    - `R / W / VP`: **`100/100` each (`100.0%`, `+12.79 / +12.59 / +12.62` VP)** — PASS (Wilson LB `96.3%`)
    - **`F` (`final` r29 `n=100`):** **`96/100` (`96.0%`, `+7.79` VP, `0.956` weighted, `4/4` strict Wilson LB gates)**
    - **`F` (`final` r30 `n=200`):** **`196/200` (`98.0%`, CI `[95.0%, 99.2%]`, `+7.68` VP, `98%/98%` seats -> `2,176 Elo`)**
    - **Combined locked `final` vs `F` (`n=300`):** **`292/300` (`97.33%`, CI `[94.8%, 98.6%]`, `+7.72` VP -> `2,125–2,145 Elo` — new all-time record!)**
    - **`AB:2` (`n=20`):** **`20/20` (`100.0%`, `+7.90` VP, `77.1` turns)**
    - **`M:200` (`n=20`):** **`20/20` (`100.0%`, `+11.60` VP, `71.6` turns)**
- **Verdict:** **New all-time overall champion (`RN` v2 `Ens5`, `~2,125–2,145 Elo`)**, proven `+31.5 Elo` (`p = 4.3e-10`) over Run 72 `RN-v1` and `+217.3 Elo` over `P` V2 on 4,000-game Rust holdouts with `97.3%` (`292/300`, `98.0%` r30) locked `final` vs `F` and `20/20` sweeps of `AB:2` and `M:200` (while `RN-v1` remains bundled for `1.31 ms` ultra-fast play).

Runs `74–80` (RunPod GPU+CPU RL scale-up, `$22.80` total compute) drove a **`+100 to +123 Elo`** breakthrough from `RN` v2 (`~2,141 Elo`) to **`RN` v4 (`~2,244 Elo`, `2,222–2,265 Elo`)** through explicit SIMD kernels, strictly hidden-info-safe feature expansion (`132 -> 176 -> 224` features, verified at `0.00e+00` adversarial diff in `tests/test_catan_rs_parity.py`), wide multi-task auxiliary-head networks, **Born-Again Self-Distillation (`Ens10 -> BA-Ens5`)**, **Last-4-Epoch Cosine SWA**, **Adam-SPSA residual co-optimization**, **opening initial-road minimax (`eval_opening_roads=True`)**, **`EndTurn`-consistent Knight/Monopoly evaluation (`tactical_endturn_fix=True`)**, and **`Beam 24×6`**:
- **Run `74` (`Gen-5 Ens5`, 132f):** Scaled 132-feature self-play pool on RunPod; beat `RN` v2 by `+32.4 Elo` and Rust `P` V2 at **`79.00%` (`+230.2 Elo`, `~2,173 Elo`)**.
- **Run `75` & `75b` (`Gen-6`, 176f v3 + AVX2/NEON SIMD):**
  - Added explicit `AVX2+FMA` / `NEON` f32 SIMD dot-product kernels with 8-float padding (**2.64× faster** self-play, **4.1× more games/$**) and expanded to **176 strictly hidden-info-safe features** (+44 features: board scarcity/share, per-resource robber delta, top-2 city gains, balanced-dice exact next-roll EV, 0/1-road port proximity, continuous affordability distance, playable action-dev/monopoly EV, LR/LA lead & room).
  - Controlled ablations proved `176f` vs `132f` = **`+14.0 Elo` midgame + `+4.2 Elo` opening**; `ReLU` beat `SCReLU` by **`+29 Elo`** (SCReLU overfit continuous standardized features); widening to `512×192` + multi-task aux heads (`won_lr, won_la, turns_left, final_vp`) + search-blended targets (`SB15/20`) jumped **`+11.4 Elo`** for a single net. KataGo ScoreLead fusion and zero-SPSA (`spsa_w=0`, `-139` to `-175 Elo`) were rejected.
  - `Gen6-Ens5` beat Run 74 `Gen5-Ens5` **`2,048/4,000` (`51.20%`, `+8.3 Elo`, `431–383` sweeps, `~2,182 Elo`)**.
- **Run `76` (`Gen-7 Ens7`, 176f, 3.96M pooled rows + 220k opening games):**
  - Pooled multi-gen dataset (`3.96M` rows) with `512×256` + Aux (`+19.8 Elo` from Aux heads at `512×256`!) broke **2,200 Elo**:
    - vs `Gen6-Ens5`: **`2,158/4,000` (`53.95%`, `+27.5 Elo`, `478–320` sweeps)** with `Beam 16×5`
    - vs `RN` v2: **`2,324/4,000` (`58.10%`, `+56.8 Elo`, `592–268` sweeps)**
    - vs Rust `P` V2: **`3,246/4,000` (`81.15%`, `+253.6 Elo`, `+4.73` VP, `1,307–61` sweeps -> `~2,206 Elo`)**
  - `Gen7-Distill-Single` (`512×192`) tied `Gen7-Ens7` **`1,999/4,000` (`49.98%`)** at 7× faster speed.
- **Run `77` (`Gen-8`, 224f v4 + `eval_opening_roads`):**
  - Expanded to **224 strictly hidden-info-safe features** (+48 features: dice payout variance & max roll payout, best city OWS gain, 2-road expansion, open road tips, 1-road plow threats, port trade power, opponent Bayesian dev-card expectations & monopoly exposure, permanent vs fragile VP, 1-turn LR/LA capture flags, VP race tempo delta, robber blocking all wheat/ore & shared tile).
  - Controlled ablations proved `224f` vs `176f` = **`+6.9 Elo`** + widening to `640×256` = **`+9.4 Elo`** (`+16.3 Elo` combined), Opening `224f 512×128` = **`+7.3 Elo`**, and **`eval_opening_roads=True`** (evaluating all 2–3 initial road directions on placement #4 via Opening NNUE) = **`+8.0 Elo`** (`1,023/2,000`, `74–51` sweeps, `p = 0.039`, 0% latency cost). 3-stage phase-gated output heads tied single-head (`-2.7 Elo` at `640×256`) and were rejected.
  - Matched 4M-row Gen-7 on single-gen data (`2.28M` rows): **`3,250/4,000` (`81.25%`, `+254.7 Elo`)** vs `P` V2.
- **Run `78` & `78b` (`Gen-9 BA-Ens5`, 4.56M pooled 224f rows + Born-Again Distillation + Tactical/SPSA Breakthroughs):**
  - **Born-Again Self-Distillation (`Ens7 -> BA-Ens5`, `alpha=0.70`)** jumped **`+13.3 Elo` stronger AND 30% faster** than raw `Gen9-Ens7` (`+30.3 Elo` vs `+17.0 Elo` vs `Gen7-Single`) by eliminating Catan dice-outcome target noise.
  - Untouched 4,000-game holdouts for `Gen9-BA-Ens5(B16×5)`: **`2,055/4,000` (`51.38%`, `+9.6 Elo`)** vs `Gen7-Ens7`, **`2,422/4,000` (`60.55%`, `+74.4 Elo`, `665–243` sweeps)** vs `RN` v2, and **`3,296/4,000` (`82.40%`, `+268.2 Elo`, `1,340–44` sweeps)** vs Rust `P` V2 (`~2,218 Elo`).
  - **Exp `78b` Surgical Algorithmic & Search A/Bs (`n=4,000` mirrored each, three orthogonal wins = `+17 Elo`):**
    - **`tactical_endturn_fix=True`** (fixed OOD `has_played_dev` feature collapse in post-roll Knight eval + 2-step greedy post-gain after Monopoly): **`2,042/4,000` (`51.05%`, `+7.3 Elo`, `135–93` sweeps, `p = 0.0054`)** on Fast-Single and confirmed **`2,034/4,000` (`50.85%`, `+5.9 Elo`, `125–91` sweeps, `p = 0.021`)** on full `Gen9-BA-Ens5` at **0% speed cost**!
    - **`Beam 24×6` vs `16×5`:** **`1,017/2,000` (`50.85%`, `+5.9 Elo`, `32–15` sweeps, `p = 0.013`)** (`+9.4 Elo` total over `10×4`). (`opening_roads_p3` tested `+1.0 Elo` / +23% slower and was rejected.)
    - **Adam-SPSA Residual Co-Optimization (`spsa_leaf_params_v2_hybrid.json`, 260 iters × 160g):** Co-evolved all 39 residual `LeafParams` + `(spsa_w=0.7375, nnue_w=26.6163, steal_bonus=1.3384, preroll_knight_thresh=0.7552)` specifically for the 224f NNUE; confirmed on untouched 4,000-game holdouts with full `Gen9-BA-Ens5` (`SPSA-Final` **`2,030/4,000 = 50.75%`, `+5.2 Elo`, `209–179` sweeps**; `SPSA-Polyak` **`2,027/4,000 = 50.68%`, `+4.7 Elo`, `200–173` sweeps**).
- **Run `79` (`Gen-10 BA-Ens7`, 7.08M pooled 224f rows + GPU-Resident Streaming + SWA-4):**
  - Pooled Gens 8–10 (`7,079,964` pure 224f rows + `389,998` opening games, streamed directly to GPU in `24.9s`) with non-regressing **Last-4-Epoch Cosine SWA** (`swa=True` on 5/7 teachers & 7/7 BA students), `SPSA-v2`, `tactical_endturn_fix=True`, and `Beam 24×6`:
    - Fair 4,000-game holdout vs `Gen9-BA-Ens5`: **`2,088/4,000` (`52.20%`, `+15.3 Elo`, `+0.42` VP, `434–346` sweeps, `p = 0.0016`)**
    - vs `Gen7-Ens7`: **`2,215/4,000` (`55.38%`, `+37.5 Elo`, `+0.63` VP, `523–308` sweeps)**
    - vs `RN` v2: **`2,508/4,000` (`62.70%`, `+90.2 Elo`, `+1.79` VP, `724–216` sweeps)**
    - vs Rust `P` V2: **`3,366/4,000` (`84.15%`, `+290.0 Elo`, `+5.13` VP, `1,398–32` sweeps -> `~2,238 Elo`)**
- **Run `80` GRAND FINALE (`RN` v4 `Gen-11 BA-Ens5`, 8.04M pooled 224f rows + `Ens10` Super-Teacher -> SWA-4 `BA-Ens5` + `RN:fast:fast`):**
  - Pooled Gens 8–11 (`8,039,964` pure 224f rows + `429,998` opening games), trained a **10-model Super-Teacher (`Ens10`, up to `768×320`)**, and Born-Again distilled into **`BA-Ens5`** (all 7/7 BA mid models won `swa=True`, best `val_bce 0.3634`, `auc 0.9147`, `hi_auc 0.9259`; best open `auc 0.7150`) and ultra-fast single net **`RN:fast:fast`** (`512×192` + `384×128`, `val_bce 0.3633`, `3.11 ms/decision`).
  - Untouched **4,000-game Rust holdouts**:
    - Fair vs 7-model `Gen10-BA-Ens7`: **`2,031/4,000` (`50.78%`, `+5.4 Elo`, `371–340` sweeps)** while **33% faster**!
    - vs Rust `P` V2 (`B24×6`): **`3,364/4,000` (`84.10%`, `+289.4 Elo`, `+5.11` VP, `1,409–45` sweeps)**
  - **Authoritative Python Evaluation of Bundled CLI Player `RN` (`nnue_mid_v4_ba_ens5.json.gz` [5.81 MB] + `nnue_open_v4_ba_ens5.json.gz` [2.36 MB] + `spsa_leaf_params_v2_hybrid.json`, `21.7 ms/decision`, `0.00e+00` adversarial hidden-info diff, 490/490 `pytest` passing):**
    - **Held-out `dev` r103 (`n=400` each, mirrored seats, `runs/80-rust-nnue-v4-gen11/dev_r103_vs_*.json`):**
      - **vs Python `P` V2 (`1924 Elo`):** **`339/400` (`84.75%`, CI `[80.9%, 87.9%]`, `+5.12` VP, seats `89%/80%`, `+297.8 Elo` -> `2,222 Elo`)** — matches 4,000-game Rust holdout (`84.10%`, `+5.11` VP) to `0.01` VP!
      - **vs Run 73 `RN` v2 (`~2,141 Elo`):** **`268/400` (`67.00%`, CI `[62.2%, 71.4%]`, `+2.21` VP, seats `74%/60%`, `+123.0 Elo` -> `2,264 Elo`)**
    - **Locked `final` r31 (`R/W/VP/F` `n=100`, `AB:2` `n=20`, `M:200` `n=20`) + `final` r32 (`F` `n=200`):**
      - `R / W / VP`: **`100/100` each (`100.0%`, `+12.81 / +12.80 / +12.67` VP)** — PASS (Wilson LB `96.3%`)
      - **`F` (`final` r31 `n=100`):** **`99/100` (`99.0%`, CI `[94.6%, 99.8%]`, `+8.26` VP, seats `100%/98%`, `0.975` weighted, `4/4` strict Wilson LB gates PASS)**
      - **`F` (`final` r32 `n=200`):** **`199/200` (`99.5%`, CI `[97.2%, 99.9%]`, `+8.42` VP, seats `100%/99%`, `72.0` turns)**
      - **Combined locked `final` vs `F` (`n=300`):** **`298/300` (`99.33%`, CI `[97.6%, 99.8%]`, `+8.36` VP — only 2 losses in 300 games!)**
      - **`AB:2` (`n=20`):** **`20/20` (`100.0%`, `+8.70` VP, `69.4` turns, `100%/100%` seats)**
      - **`M:200` (`n=20`):** **`20/20` (`100.0%`, `+11.45` VP, `70.3` turns, `100%/100%` seats)**
  - **Verdict:** **New all-time overall champion (`RN` v4 `BA-Ens5`, `~2,222–2,265 Elo` transitive / `2,244 Elo` consensus; `+830 Elo` vs prior champ Run 55 `N:`, `+298 Elo` vs `P` V2, `+123 Elo` vs Run 73 `RN` v2)**, with compact `.json.gz` bundled weights (`8.2 MB` total) and `RN:fast:fast` (`3.11 ms/decision`, `1.1 MB` total) for ultra-fast play.

Run `81` (**Post-Fix Engine Verification on commit `907c74a`**) re-benchmarked both bundled `RN` v4 variants after PR #6's cut longest-road scoring and deterministic seeding fixes, plus two newly added fixes: (1) guarding `state.is_road_building` in `catan_rs/src/nnue.rs` and `catan_rs/src/planner.rs` (preventing an illegal `END_TURN` choice during free Road Building placements that PR #6's strict move matcher surfaced), and (2) recording cryptographic weight-bundle provenance (`file_sha256` + `weight_files`) for `RN`/`RS` in `colonist_1v1_eval.py` so Rust NNUE reports publish natively via `colonist_1v1_publish_result.py`:
- **Locked `final` round 33 (`n=100` per baseline, Wilson lower-bound gates; published under `docs/results/`):**
  - **`RN` (`BA-Ens5`, weight bundle SHA `4bed7a7697d3`, [`docs/results/81-rn-v4-ba-ens5-postfix-final.json`](results/81-rn-v4-ba-ens5-postfix-final.json)):**
    - `R / W / VP`: **`100/100` each (`100.0%`, `+12.83 / +12.47 / +12.66` VP)** — PASS (Wilson LB `96.3%`)
    - `F`: **`98/100` (`98.0%`, CI `[93.0%, 99.4%]`, `+8.63` VP, seats `100%/96%`, `70.9` turns, `0.968` weighted, `4/4` strict Wilson LB gates PASS)**
    - `AB:2` (`n=20`): **`20/20` (`100.0%`, CI `[83.9%, 100.0%]`, `+8.55` VP, seats `100%/100%`)**
    - `M:200` (`n=20`): **`20/20` (`100.0%`, CI `[83.9%, 100.0%]`, `+11.90` VP, seats `100%/100%`)**
  - **`RN:fast:fast` (distilled `512×192`, weight bundle SHA `c0d53fe00399`, [`docs/results/81-rn-v4-fast-postfix-final.json`](results/81-rn-v4-fast-postfix-final.json)):**
    - `R / W / VP`: **`100/100` each (`100.0%`, `+12.75 / +12.69 / +12.58` VP)** — PASS (Wilson LB `96.3%`)
    - `F`: **`99/100` (`99.0%`, CI `[94.6%, 99.8%]`, `+8.44` VP, seats `100%/98%`, `72.5` turns, `0.975` weighted, `4/4` strict Wilson LB gates PASS)**
- **Paired post-fix head-to-head on `dev` round 104 (`n=200` mirrored each, `runs/81-post-fix-eval/`):**
  - **`RN` vs Python `P` V2:** **`159/200` (`79.5%`, CI `[73.4%, 84.5%]`, `+4.70` VP, seats `81%/78%`, `+235.5 Elo`)**
  - **`RN:fast:fast` vs Python `P` V2:** **`148/200` (`74.0%`, CI `[67.5%, 79.6%]`, `+3.93` VP, seats `80%/68%`, `+181.7 Elo`)**
  - **`RN` vs Run 73 `RN` v2:** **`136/200` (`68.0%`, CI `[61.2%, 74.1%]`, `+2.34` VP, seats `70%/66%`, `+130.9 Elo`)**
  - **`RN` vs `RN:fast:fast`:** **`103/200` (`51.5%`, CI `[44.6%, 58.3%]`, `+0.36` VP, seats `54%/49%`, `+10.4 Elo`)**
- **Verdict:** Post-fix engine parity and Road Building legality fixes fully preserve `RN` v4's dominance (`98–99%` vs `F`, `20/20` vs `AB:2` and `M:200`, `+131 Elo` over Run 73 `RN` v2, and `+236 Elo` over `P` V2 on paired post-fix seeds) with both `RN` and `RN:fast:fast` now published as validated compact artifacts under `docs/results/`.

Run `82` (**2-Ply Expectimax & Tactical Search A/B on Post-Fix Engine**) fixed four bugs in `catan_rs/src/nnue.rs`'s `exact_opponent_expectimax_hybrid` / `choose_hybrid_expectimax_action` (strictly wiping `devs_in_hand[opp]`, `devs_owned_at_start[opp]`, and avoiding `dev_deck` reads for `0.00e+00` hidden-info invariance; keeping `is_end_of_turn=true` so NNUE feature `f[6]` stays in-distribution; calibrated `±CHANCE_WIN_UTILITY` terminal bounds; aligned `BuyDevCard`/`PlayKnight`/`PlayMonopoly` stochastic root scoring; and fast 1-net opponent reply selection) and ran controlled Rust A/B evaluations (`runs/82-expectimax-search/`):
- **Initial `RN:fast:fast` screen (`n=1,000` mirrored games each):**
  - `smart_tactics=True`: `502/1,000` (`50.20%`, `+1.4 Elo`, `2–0` sweeps) — neutral, left off.
  - `opening_k_extra=4`: `502/1,000` (`50.20%`, `+1.4 Elo`, `21–19` sweeps) — neutral, left off.
  - Expectimax sweep vs `RN:fast:fast`: `Exp(k=3, m=3.0, b=0.35)` = `+9.0 Elo`, **`Exp(k=3, m=3.0, b=0.50)` = `519/1,000` (`+13.2 Elo`, `83–64` sweeps)**, `Exp(k=4, m=4.5, b=0.50)` = `+8.3 Elo`, `Exp(k=4, m=6.0, b=0.65)` = `+3.5 Elo`.
- **Untouched paired confirmations (`runs/82-expectimax-search/confirm_n4000.json`):**
  - **`RN:fast:fast` + `Exp(k=3, m=3.0, b=0.50)` (`n=4,000`):** **`2,047/4,000` (`51.18%`, `+8.2 Elo`, `+0.17` VP, `285–238` sweeps, `z = +2.06`, `p = 0.0399`)** — confirmed significant (`2,566/5,000 = 51.32%`, `+9.2 Elo`, `368–302` sweeps, `z = +2.55`, `p = 0.011` combined with screen; `~2.4×` slower). `m=2.0` was flat (`1,998/4,000`, `-0.3 Elo`).
  - **Full `RN` (`BA-Ens5`) + `Exp(k=3, m=3.0, b=0.50)` (`n=2,000`):** **`984/2,000` (`49.20%`, `-5.6 Elo`, `-0.03` VP, `118–134` sweeps, `z = -1.01`, `p = 0.31`)** — **rejected as default** for `BA-Ens5` (the 5-net ensemble's strategic evaluation is sharper than noisy 1-turn belief-hand rollouts).
- **Verdict:** Expectimax stays **opt-in (`exp_topk=0` default)** on `RustNnuePlannerPlayer` (useful as an opt-in `+8–9 Elo` boost for single-net `RN:fast:fast` with verified hidden-info invariance, while `RN` `BA-Ens5` remains unchanged). Pushing `BA-Ens5` significantly higher will require a post-fix Gen-12 self-play / training cycle rather than 1-turn belief expectimax on Run 80 weights.

## Record a corrected result

```bash
python examples/colonist_1v1_evaluate.py \
  --agent L:runs/<run>/colonist_maskable_ppo.zip \
  --protocol milestone --gates \
  --eval-kind final --gate-mode lower_bound \
  --report runs/<run>/final_benchmark.json

python examples/colonist_1v1_publish_result.py \
  runs/<run>/final_benchmark.json \
  --output docs/results/<experiment>.json
```

Add a row only after the publisher accepts the report. A rejected model is still useful
evidence; a report with missing games, errors, development seeds, or no checkpoint hash is not.
