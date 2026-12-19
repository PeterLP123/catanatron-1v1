# Catanatron 1v1

A focused GPL-3.0 fork of [Catanatron](https://github.com/bcollazo/catanatron) for training and evaluating bots under Colonist-style 1v1 settings.

This repository is a local simulator and model-training toolkit. It does not connect to Colonist, automate play on its service, or include Catanatron's former web application.

## Scope

The retained project contains:

- a tested Catan game engine and classical search opponents;
- a two-player rules preset with a 15-point target, balanced dice, friendly robber, and a 9-card discard limit;
- a Gymnasium environment with action masks;
- schema-bound teacher-data generation and streaming behavioral cloning;
- legal-action and candidate-value losses plus factored and narrow spatial road/robber BC residuals;
- deterministic DAgger/search-distillation data collection with terminal outcome targets;
- path-scoped, bounded loss/VP-deficit weighting for fresh outcome-labelled DAgger rows;
- leakage-safe outcome-target audits, a standalone factored critic, and a bounded
  frozen-policy critic reranker;
- MaskablePPO training with curriculum and checkpoint-league opponents;
- paired evidence-grade strength reports, artifact retention, and an optional terminal dashboard.

The upstream React UI, Flask API, database replay service, experimental package, hosted documentation, deployment files, and cloud scripts are intentionally excluded. This fork has a small CPU GitHub Actions workflow for installed-package, lint, and test checks.

## Performance highlights

Historical rows below (Runs 22–80) predate the [road scoring and seed fixes](docs/RULES.md#replaying-an-experiment).
Post-fix verification on commit `907c74a` (after road scoring, deterministic seeding, and Rust Road Building legality fixes) is published under [`docs/results/`](docs/results/README.md):
- **`RN` (`BA-Ens5`, [`81-rn-v4-ba-ens5-postfix-final.json`](docs/results/81-rn-v4-ba-ens5-postfix-final.json)):** locked `final` r33 **`100/100`** vs `R/W/VP`, **`98/100` (`98.0%`, `+8.63` VP, `4/4` Wilson LB gates)** vs `F`, **`20/20` (`+8.55` VP)** vs `AB:2`, **`20/20` (`+11.90` VP)** vs `M:200`; paired `dev` r104 (`n=200`): **`159/200` (`79.5%`, `+4.70` VP)** vs `P`, **`136/200` (`68.0%`, `+2.34` VP)** vs Run 73 `RN` v2, **`103/200` (`51.5%`, `+0.36` VP)** vs `RN:fast:fast`.
- **`RN:fast:fast` ([`81-rn-v4-fast-postfix-final.json`](docs/results/81-rn-v4-fast-postfix-final.json)):** locked `final` r33 **`100/100`** vs `R/W/VP`, **`99/100` (`99.0%`, `+8.44` VP, `4/4` Wilson LB gates)** vs `F`; paired `dev` r104 (`n=200`): **`148/200` (`74.0%`, `+3.93` VP)** vs `P`.

All evaluations use the Colonist 1v1 preset (15 VP, balanced dice, friendly robber, discard limit 9) and enforce the repository's **hidden-information boundary** (zero access to opponent hand composition, hidden dev cards, hidden VPs, opponent 7-discard identities, or dev-deck order).

![Elo progression across Runs 22–80](docs/assets/elo_over_experiments.png)

| Agent | Mode | `R / W / VP` | `F` (Locked `final`) | `M:200` | `AB:2` | Elo (`F = 1500`) | Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| Run 33 DAgger BC *(prior neural best)* | Pure neural (`512×512`) | `96–100%` | `32.4%` (`259/800`) | — | — | `1372` | `0.22 ms` |
| Run 55 `N:` *(prior champion)* | Neural + PUCT | `96/98/100%` | `38.0%` (`19/50`) | — | — | `1415` | `1.75 ms` |
| **Run 68 PPO** *(pure neural champ)* | **Pure neural (`768×768`, 1M `p_league`, zero search)** | **`100/100/100%`** | **`72.0%` (`144/200`, `+3.14` VP)** | **`100%` (`20/20`)** | **`70%` (`14/20`)** | **`1664`** | **`0.22 ms`** |
| `ColonistPlannerPlayer` (`P` V2) | Hidden-info beam + heuristic opening | `100/100/100%` | `92.0%` (`46/50`, `+5.98` VP) | `100%` (`20/20`) | `95%` (`19/20`) | `1924` | `6.06 ms` |
| Run 70 `P` + RCT Opening Net | Python beam + antisymmetric 5-fold opening value | `100/100/100%` | `92.7%` (`278/300`, `+6.58` VP) | `100%` (`20/20`) | `95%` (`19/20`) | `1941–1954` | `6.1 ms` |
| Run 71 `RS` + RCT Opening Net | Rust `catan_rs` 300k-game SPSA beam + opening net | `100/100/100%` | `93.3%` (`280/300`, `+6.94` VP) | `100%` (`20/20`) | `95%` (`19/20`) | `1958–1998` | `1.5 ms` |
| Run 72 `RN` v1 Rust NNUE | 100% Rust Gen-2 NNUE (`96`-feat single net) + SPSA | `100/100/100%` | `97.0%` (`291/300`, `+7.81` VP) | `100%` (`20/20`) | `100%` (`20/20`) | `2104–2123` | `1.31 ms` |
| Run 73 `RN` v2 Rust NNUE Ens5 | 100% Rust Gen-3 132-feat 5-model Mid+Open NNUE + SPSA | `100/100/100%` | `97.3%` (`292/300`, `+7.72` VP) | `100%` (`20/20`) | `100%` (`20/20`) | `2125–2145` | `8.55 ms` |
| Run 76 Gen-7 Rust NNUE Ens7 | SIMD Rust 176-feat 7-model (`512×256`+Aux, 4M rows) | — | — | — | — | `2206` *(4k vs P)* | `~12 ms` |
| **Run 80 `RN` v4-Fast (`RN:fast:fast`)** | **SIMD Rust 224-feat single distilled (`512×192`, 8.04M rows)** | — | `10/10` *(smoke)* | — | — | **`~2220`** | **`3.11 ms`** |
| **Run 80 `RN` v4 BA-Ens5 (`RN`, CHAMP)** | **SIMD Rust 224-feat SWA Born-Again 5-net (`Ens10`, 8.04M) + SPSA-v2 + `B24×6`** | **`100/100/100%`** | **`99.3%` (`298/300`, `+8.36` VP; `99.5%` r32)** | **`100%` (`20/20`)** | **`100%` (`20/20`)** | **`2222–2265`** | **`21.7 ms`** |

*(Run 80 `RN` v4 `BA-Ens5` crushed Run 73 `RN` v2 **`268/400` (`67.0%`, `+123.0 Elo`, `+2.21` VP, seats `74%/60%`)** and Python `P` V2 **`339/400` (`84.8%`, `+297.8 Elo`, `+5.12` VP, seats `89%/80%`)** in held-out Python `dev` r103 (`n=400`), matching its 4,000-game Rust holdout vs `P` V2 (`3,364/4,000 = 84.10%`, `+5.11` VP, `1,409–45` sweeps) to `0.01` VP. On locked `final` r31/r32 it scored **`298/300` (`99.33%`, `+8.36` VP; only 2 losses in 300 games)** vs `F`, **`100/100`** vs `R/W/VP` (`4/4` strict Wilson LB gates), **`20/20` (`+8.70` VP)** vs `AB:2`, and **`20/20` (`+11.45` VP)** vs `M:200` — all at verified `0.00e+00` adversarial hidden-info diff. Use `RN:fast:fast` for 7× faster `3.11 ms/decision` play.)*

See the 1-page [Elo progression PDF](docs/ELO_PROGRESSION.pdf), validated artifacts under [`docs/results/`](docs/results/README.md), and the full [results log](docs/RESULTS_LOG.md).

## Quick start

Python 3.11 or newer is required.

For baseline games and CLI help, `python -m pip install -e .` installs just the core
dependencies. Learned players (`L`, `T`, `C`, `O`, `N`, `Q`) load their dependencies
when selected and require the `gym,colonist` extras. The full development setup is:

```bash
git clone https://github.com/PeterLP123/catanatron-1v1.git
cd catanatron-1v1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -c requirements/training-constraints.txt \
  -e ".[dev,gym,colonist,tui]"
```

Verify the 1v1 path and run a baseline match:

```bash
make test-1v1
catanatron-play --colonist-1v1 --players=F,F --num=10
```

For `RS`, `RN` and `RN:fast:fast`, install Rust and Cargo, then build the optional
extension from the repository root. Repeat the install after changing Rust code.

```bash
python -m pip install ./catan_rs
catanatron-play --colonist-1v1 --players=RN:fast:fast,RS --num=1 --seed=42
python -m pytest -q tests/test_catan_rs_parity.py
```

The Python package includes the planner weights. The parity tests require the
development and training dependencies above. CI installs both packages and
plays a game outside the checkout before running the suite.

Run a short training smoke test:

```bash
make smoke RUN_DIR=runs/smoke
```

## Training a bot

The supported workflow is hidden-info-safe teacher games (`P,P`), behavioral cloning / `P`-labelled DAgger (`public_derived` features), fixed-`ReLU` anchored MaskablePPO with critic warmup (`f_heavy` / `p_league` curricula), and locked lower-bound evaluation.

```bash
# 1. Generate teacher trajectories from ColonistPlannerPlayer (P).
python examples/colonist_1v1_generate_data.py \
  --num 1000 --teachers P,P --choices-only --feature-profile public_derived \
  --output data/p_v2

# 2. Pre-train the policy on legal teacher choices.
python examples/colonist_1v1_bc.py \
  --data-dir data/p_v2 --feature-profile public_derived --loss legal_ce \
  --hidden 768 768 --epochs 20 --batch-size 4096 \
  --out runs/my_bot/bc.pt --run-dir runs/my_bot

# 3. Fine-tune with fixed-ReLU anchored MaskablePPO (critic warmup + p_league).
python examples/colonist_1v1_train.py \
  --timesteps 409600 --run-dir runs/my_bot/ppo \
  --bc-checkpoint runs/my_bot/bc.pt --hidden 768 768 --activation relu \
  --critic-warmup-steps 32768 --bc-anchor-coef 0.08 --learning-rate 3e-5 \
  --curriculum p_league --mixed-league --feature-profile public_derived

# 4. Evaluate on locked final seeds with Wilson lower-bound gates.
python examples/colonist_1v1_evaluate.py \
  --agent L:runs/my_bot/ppo/colonist_maskable_ppo.zip \
  --protocol fast --num-games 200 --gates --eval-kind final \
  --gate-mode lower_bound --report runs/my_bot/final_benchmark.json
```

See [the training guide](docs/TRAINING.md) for feature profiles, BC objectives, distillation, PPO settings, evidence suites, artifacts, and troubleshooting. Historical model numbers recorded before the 2026-07-12 evaluation-accounting fix are provisional; see [the results log](docs/RESULTS_LOG.md) before comparing checkpoints.

For NVIDIA CUDA runs, the portable wrappers under `scripts/gpu/` set up the environment,
check the device, and launch training with a dashboard in `tmux`. The
[gated GPU experiment backlog](docs/GPU_EXPERIMENT_BACKLOG.md) provides matched runs,
resource estimates, and promotion rules.

## Rules preset

The preset currently configures exactly two players, 15 victory points, the base map with official number placement, balanced dice, a friendly robber threshold based on visible victory points, and a 9-card discard limit. The implementation is documented in [the rules reference](docs/RULES.md).

Use it through the CLI or Python:

```bash
catanatron-play --colonist-1v1 --players=F,VP --num=100
```

```python
from catanatron import Color, RandomPlayer
from catanatron.colonist_1v1 import create_colonist_1v1_game

players = [RandomPlayer(Color.BLUE), RandomPlayer(Color.RED)]
game = create_colonist_1v1_game(players, seed=42)
winner = game.play()
```

## Bot codes

Player specifications are accepted by `catanatron-play` and the evaluation script.

| Code | Player |
|---|---|
| `R` | Random baseline |
| `W` | Build-weighted random baseline |
| `VP` | Immediate victory-point greedy baseline |
| `F` | Hand-crafted value-function player |
| `P` | Hidden-info-safe Colonist 1v1 planner (opening minimax + beam + public card counter) |
| `RS` | Rust `catan_rs` 39-parameter SPSA beam planner |
| `RN` | Rust `catan_rs` 224-feature SWA Born-Again 5-net NNUE + Adam-SPSA v2 + `Beam 24×6` (`RN:fast:fast` for 3.1 ms single net) |
| `G:N` | Greedy player using `N` playouts per action |
| `M:N` | Monte Carlo tree search with `N` simulations |
| `AB:D` | Alpha-beta search to depth `D` |
| `L:path.zip` | MaskablePPO checkpoint |
| `T:path.pt` | Behavioral-cloning checkpoint with adjacent metadata/schema sidecars |
| `C:path.json` | Frozen BC policy plus hidden-safe outcome-critic reranker manifest |
| `O:path.json` | Frozen BC policy plus deterministic setup-only value fallback manifest |
| `N:path.json` | Frozen policy-guided same-turn PUCT with a hidden-information boundary |
| `Q:path.json` | Experimental public-chance PUCT over dice and development-card beliefs |

Run `catanatron-play --help-players` for the complete built-in list.

## Useful commands

| Command | Purpose |
|---|---|
| `make test` | Run the retained test suite |
| `make benchmark` | Run optional engine and player speed measurements |
| `make test-1v1` | Run rules, Gym, training, and evaluation tests |
| `make test-installed` | Verify imports from outside the checkout |
| `make test-gpu-ready` | Run CPU checks required before a GPU experiment |
| `make smoke` | Run the smoke training preset |
| `make train` | Run the standard preset |
| `make evaluate` | Evaluate `$(RUN_DIR)/colonist_maskable_ppo.zip` |
| `make tui` | Open the optional training dashboard |
| `python examples/colonist_1v1_backlog.py list` | Show evidence-gated experiment status |

Generated datasets, checkpoints, TensorBoard events, and run metadata belong under `data/` and `runs/`; both directories are ignored by Git. Compact validated promotion/final summaries can be published under [`docs/results/`](docs/results/README.md).

## Repository map

| Path | Responsibility |
|---|---|
| `catanatron/catanatron/` | Engine, rules adapter, players, Gym environment, training utilities |
| `examples/colonist_1v1_*.py` | Data, BC, distillation, PPO, evaluation, evidence, and TUI entry points |
| `tests/` | Engine and 1v1 regression tests |
| `benchmarks/` | Optional speed measurements, separate from regression tests |
| `docs/` | Rules, training, and architecture documentation |
| `requirements/training-constraints.txt` | Validated training compatibility envelope |
| `scripts/local_strength_eval.sh` | Reproducible local end-to-end pipeline |

For module boundaries and extension points, see [the architecture guide](docs/ARCHITECTURE.md).

## License and attribution

This fork remains licensed under GPL-3.0-or-later. Catanatron was created by Bryan Collazo and contributors; fork-specific changes are maintained in this repository. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).

Colonist is a third-party product and trademark. This project is not affiliated with or endorsed by Colonist.
