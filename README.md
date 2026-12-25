# BC-SAC-APF

Code for the paper **BC-SAC-APF: Behavioral Cloning-Guided Soft Actor-Critic With Artificial Potential
Fields for Safe Autonomous Driving** (Shwetha Baliga, M. Uttara Kumari, Eshanye J, M. L. Varshitha,
Rahil Khan, Mohammed Iqbal; RV College of Engineering, Bengaluru), submitted to *Scientific Reports*.

A Soft Actor-Critic driving policy for CARLA that blends behavioural cloning into every actor update
(with a decaying weight and a Q-filter), shapes the reward with an artificial potential field, and
cuts the throttle near obstacles at deployment. See the paper for the full method.

## Installation

Python 3.8 and the [CARLA 0.9.14](https://github.com/carla-simulator/carla/releases/tag/0.9.14) simulator.

```bash
git clone https://github.com/esha60/BC-SAC-APF.git
cd BC-SAC-APF
pip install -r requirements.txt
python -m pytest -q tests        # 66 tests, no simulator needed
```

For CARLA 0.9.15, install `carla==0.9.15` and set `WIRIN_CARLA_VERSION=0.9.15`.

## Usage

Start CARLA (`./CarlaUE4.sh -RenderOffScreen`), then:

```bash
# 1. expert demonstrations and episode-level 70/15/15 split
python bc_sac_collect.py --out data/demos --frames 50000
python bc_sac_dataset.py split --data data/demos

# 2. train (seeds 42, 123, 7) and evaluate on the held-out routes
./run_seeds.sh full data/demos

# 3. ablations
for c in bc_only sac_scratch alternating no_qfilter no_apf; do ./run_seeds.sh $c data/demos; done

# 4. generalisation: C2 new weather, C3 dense traffic, C4 Town02
python bc_sac_inference.py eval --ckpt runs/full/seed_42/final.pt --condition C2 --filter on

# 5. figures and summary tables
python bc_sac_plots.py --runs runs --eval eval --out figures
```

Training logs and checkpoints are written to `runs/<config>/seed_<seed>/`, and evaluation results
to `eval/`. Run any script with `--help` for its options.

## Code layout

| Path | Content |
|---|---|
| `wirin/config.py` | all hyperparameters and ablation configurations |
| `wirin/model.py`, `wirin/losses.py`, `wirin/agent.py` | networks, objective and training update |
| `wirin/apf.py` | APF reward and deployment filter |
| `wirin/carla_env.py`, `wirin/state.py`, `wirin/lane.py` | simulator, observation and reward |
| `wirin/trainer.py`, `wirin/evaluation.py`, `wirin/metrics.py` | training loop and evaluation |
| `IMPLEMENTATION_NOTES.md` | implementation details the paper does not specify |

## Citation

```bibtex
@article{baliga2026bcsacapf,
  title   = {{BC-SAC-APF}: Behavioral Cloning-Guided Soft Actor-Critic With Artificial Potential
             Fields for Safe Autonomous Driving},
  author  = {Baliga, Shwetha and Kumari, M. Uttara and J, Eshanye and Varshitha, M. L. and
             Khan, Rahil and Iqbal, Mohammed},
  journal = {Scientific Reports},
  note    = {Under review},
  year    = {2026}
}
```

## License

[MIT](LICENSE)
