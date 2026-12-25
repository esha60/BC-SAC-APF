# BC-SAC-APF

**Behavioral Cloning-Guided Soft Actor-Critic With Artificial Potential Fields for Safe Autonomous Driving**

![Python 3.8](https://img.shields.io/badge/python-3.8-blue)
![CARLA 0.9.14](https://img.shields.io/badge/CARLA-0.9.14-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-red)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Official implementation of the paper *BC-SAC-APF: Behavioral Cloning-Guided Soft Actor-Critic With
Artificial Potential Fields for Safe Autonomous Driving* (Shwetha Baliga, M. Uttara Kumari, Eshanye J,
M. L. Varshitha, Rahil Khan, Mohammed Iqbal; RV College of Engineering, Bengaluru), submitted to
*Scientific Reports*.

BC-SAC-APF is an end-to-end driving policy for dense urban traffic in the CARLA simulator. It combines
three ideas:

* **Behavioural cloning inside every actor update.** Expert demonstrations are blended into the Soft
  Actor-Critic policy loss with a weight ζ that decays from 0.70 to 0.05. A critic-based Q-filter stops
  the policy from imitating the expert where it has already found a better action.
* **An artificial potential field (APF) reward.** A speed-dependent elliptical field around every
  vehicle and pedestrian penalises unsafe proximity *before* contact occurs.
* **A deployment filter.** At test time, a classical repulsive potential cuts the throttle when an
  obstacle is closer than 1.5 m. It never steers and never brakes on its own.

---

## Contents

1. [Method overview](#method-overview)
2. [Repository structure](#repository-structure)
3. [Installation](#installation)
4. [Quick check (no simulator)](#quick-check-no-simulator)
5. [Full pipeline](#full-pipeline)
6. [Configurations and ablations](#configurations-and-ablations)
7. [Evaluation protocol and metrics](#evaluation-protocol-and-metrics)
8. [Hyperparameters](#hyperparameters)
9. [Outputs and logs](#outputs-and-logs)
10. [Reproducibility](#reproducibility)
11. [Citation](#citation)
12. [License and acknowledgements](#license-and-acknowledgements)

---

## Method overview

```mermaid
flowchart LR
    subgraph SIM["CARLA 0.9.14 · Town01 · synchronous 10 Hz"]
        CAM["3 RGB cameras<br/>400×224, 90° FOV<br/>yaw −85° / 0° / +85°"]
        GT["Simulator ground truth<br/>route, ego motion,<br/>vehicles and pedestrians"]
    end
    CAM --> PANO["Panorama<br/>336×112"]
    CAM -- "centre frame" --> LANE["Lane features<br/>Canny + Hough, Eq. 6"]
    GT --> STATE["40-D state<br/>(Table 2)"]
    LANE --> STATE
    PANO --> CNN["ResNet-18 strips<br/>+ camera attention<br/>→ 512"]
    STATE --> TF["12-token Transformer<br/>→ 128"]
    CNN --> FUSE["Fusion<br/>640 → 256 → 256"]
    TF --> FUSE
    FUSE --> ACT["Actor<br/>tanh-Gaussian π(a|o)"]
    FUSE --> CRIT["Twin critics<br/>Q1, Q2"]
    ACT -- "a = [steer, accel]" --> FILT["Deployment filter<br/>(evaluation only)"]
    FILT --> SIM
```

The actor and each critic have their own copy of the observation encoder.

### Observation

* **Panorama:** the three camera frames are placed side by side and resized to 336×112, so each
  camera becomes one 112×112 strip. Each strip passes through a shared ImageNet ResNet-18 (stem,
  layer1 and layer2 frozen). The three 512-D features are weighted by a learned camera attention.
* **40-D state:** ego speed, yaw rate, sin/cos yaw; distance and angle of the next 5 route waypoints;
  camera lane offset, heading error and left/right boundary flags; ego-frame position, velocity and
  range of the 4 nearest vehicles or pedestrians within 40 m; previous action. The vector is split into
  12 tokens and encoded by a 2-layer, 4-head pre-norm Transformer.
* **Action:** `a = [steer, accel] ∈ [−1, 1]²`, with throttle = max(accel, 0) and brake = max(−accel, 0).

### Training objective

Critics learn only from rollouts, with the clipped double-Q target. The episode flag d = 1 only for
collisions and unrecovered lane departures. Reaching the goal or the 500-step limit is a truncation and
still bootstraps.

$$y = r + \gamma (1-d)\left[\min_{k}\bar Q_k(o', a') - \alpha \log \pi(a' \mid o')\right]$$

The actor blends the SAC loss on a rollout batch with a behavioural-cloning loss on a demonstration batch:

$$\mathcal{L}_{\pi} = (1-\zeta)\,\frac{\mathbb{E}\left[\alpha \log\pi(\tilde a \mid o) - Q_{\min}(o,\tilde a)\right]}{\lambda_Q} + \zeta\,\frac{1}{2|B|}\sum_{j} m_j \left\lVert \tanh\mu(o_j) - a^{\text{demo}}_j \right\rVert^2$$

* ζ decays linearly from 0.70 to 0.05 over 20,000 actor updates.
* λ_Q = max(1, mean |Q_min|), with no gradient, keeps the SAC term on the scale of the BC term.
* Q-filter: after 5,000 updates, m_j = 1 only if the critics rate the expert action above the
  policy's action.
* The temperature α starts at 0.7, is learned towards a target entropy of −2 and is clamped to [0.05, 1].

### APF reward

For each road user i within 40 m, with longitudinal and lateral box gaps g_lon and g_lat:

$$d_{\text{lon},i} = d_s + v\,t_h + \frac{\max(0,\, v^2 - v_i^2)}{2b}, \qquad \eta_i = \max\left(0.05,\ \sqrt{\left(\tfrac{g_{\text{lon}}}{d_{\text{lon},i}}\right)^2 + \left(\tfrac{g_{\text{lat}}}{d_{\text{lat}}}\right)^2}\right)$$

$$U_i = \tfrac12\left(\tfrac{1}{\eta_i} - 1\right)^2 \ (\eta_i < 1), \qquad R_{\text{APF}} = -w \tanh\left(\frac{\sum_i U_i}{U_{\text{ref}}}\right)$$

The step reward is `r = r_v + r_off + R_APF − C·d`. Here `r_v = 0.5·clip(v cos ψ / 11.1, 0, 1)`,
`r_off = clip(−1 − d_edge, −2, 0)` and C = 40.

### Deployment filter

$$F_i = k_{\text{rep}}\left(\tfrac{1}{\rho_i} - \tfrac{1}{d_0}\right)\rho_i^{-2}\,\hat\rho_i, \qquad F_{\text{lon}} = \sum_i \max(0,\ -F_i \cdot \hat h)$$

If `F_lon > F_thr = F(d_min) ≈ 0.741`, then `accel ← min(0, accel)`. The filter cuts the throttle only:
it never steers, never brakes by itself, and is never used during training.

---

## Repository structure

```
BC-SAC-APF/
├── wirin/                     core package
│   ├── config.py              all hyperparameters, evaluation conditions, ablation configs
│   ├── state.py               panorama, 40-D state, action mapping, route geometry
│   ├── lane.py                camera lane features (Eq. 6)
│   ├── model.py               observation encoder, actor, twin critics
│   ├── losses.py              critic, SAC, BC, Q-filter, λ_Q and temperature losses (Eqs. 9-17)
│   ├── apf.py                 APF reward (Eqs. 18-24) and deployment filter (Eqs. 26-29)
│   ├── agent.py               one Algorithm 1 update, ablation modes, checkpoints
│   ├── buffers.py             rollout buffer (FIFO 50k) and demonstration buffer
│   ├── dataset.py             episode shards, 70/15/15 episode-level split
│   ├── carla_env.py           CARLA environment: sensors, traffic, route, reward, termination
│   ├── trainer.py             online training loop with periodic evaluation
│   ├── evaluation.py          evaluation protocol
│   ├── metrics.py             evaluation metrics
│   └── seeding.py
├── bc_sac_collect.py          collect expert demonstrations
├── bc_sac_dataset.py          split / pack / inspect the dataset
├── bc_sac_train.py            train BC-SAC-APF or an ablation
├── bc_sac_inference.py        evaluate checkpoints, expert MSE, live view
├── bc_sac_plots.py            learning curves and summary tables
├── bc_sac_model.py            convenience imports
├── run_seeds.sh               three seeds + evaluation for one configuration
├── tests/                     66 unit and pipeline tests (no simulator needed)
├── IMPLEMENTATION_NOTES.md    implementation details the paper leaves open
├── requirements.txt
└── LICENSE
```

---

## Installation

**Requirements:** Python 3.8, the CARLA 0.9.14 simulator (Linux or Windows), and an NVIDIA GPU
for training (the tests run on CPU).

1. Install the CARLA 0.9.14 simulator from the
   [CARLA releases page](https://github.com/carla-simulator/carla/releases/tag/0.9.14).
2. Create an environment and install the Python packages:

```bash
git clone https://github.com/esha60/BC-SAC-APF.git
cd BC-SAC-APF
python3.8 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Using CARLA 0.9.15:** install `carla==0.9.15` and run `export WIRIN_CARLA_VERSION=0.9.15`.
If no `carla` wheel exists for your platform, leave it out of `requirements.txt` and point
`CARLA_ROOT` at the simulator folder. The environment then loads the client from
`PythonAPI/carla/dist/`.

---

## Quick check (no simulator)

```bash
python -m pytest -q tests
```

The tests check the APF reward and filter against hand-computed values, every loss term, the network
architecture, the state vector, the buffers and dataset split, checkpointing, and the full training
and evaluation loop with a simulated environment.

---

## Full pipeline

Start the simulator first (it is put into synchronous mode by the code):

```bash
./CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2000
```

**1. Collect 50,000 expert frames** (Traffic Manager autopilot at 11.1 m/s, training spawn points 0–49):

```bash
python bc_sac_collect.py --out data/demos --frames 50000 --seed 0
```

**2. Split the dataset by episode** (70/15/15, seed 0; written once and reused by every run):

```bash
python bc_sac_dataset.py split --data data/demos
python bc_sac_dataset.py pack  --data data/demos
```

**3. Train BC-SAC-APF** (100,000 environment steps):

```bash
python bc_sac_train.py --config full --seed 42 --data data/demos --out runs
```

**4. Train all three seeds (42, 123, 7) and evaluate on held-out routes:**

```bash
./run_seeds.sh full data/demos
```

**5. Train the ablations:**

```bash
for c in bc_only sac_scratch alternating no_qfilter no_apf; do ./run_seeds.sh $c data/demos; done
```

**6. Evaluate a checkpoint** (20 routes × 5 traffic seeds = 100 episodes), with and without the filter:

```bash
python bc_sac_inference.py eval --ckpt runs/full/seed_42/final.pt --condition C1 --filter on
python bc_sac_inference.py eval --ckpt runs/full/seed_42/final.pt --condition C1 --filter off
```

**7. Generalisation without retraining** (new weather, dense traffic, unseen town):

```bash
for s in 42 123 7; do for c in C2 C3 C4; do
  python bc_sac_inference.py eval --ckpt runs/full/seed_$s/final.pt --condition $c --filter on
done; done
```

**8. Autopilot reference and expert MSE:**

```bash
python bc_sac_inference.py eval --autopilot --condition C1 --out eval/autopilot
python bc_sac_inference.py expert-mse --ckpt runs/full/seed_42/final.pt --data data/demos
```

**9. Figures and summary tables:**

```bash
python bc_sac_plots.py --runs runs --eval eval --out figures
```

**Watch a trained policy drive** (needs a display):

```bash
python bc_sac_inference.py live --ckpt runs/full/seed_42/final.pt --route 0
```

---

## Configurations and ablations

| `--config` | Description |
|---|---|
| `full` | BC-SAC-APF: blended objective, Q-filter, APF reward; deployment filter at evaluation |
| `no_qfilter` | Blended objective without the Q-filter (m_j = 1) |
| `no_apf` | No APF reward and no deployment filter; the terminal penalty is kept |
| `sac_scratch` | SAC from scratch: ζ = 0, no APF reward |
| `bc_only` | Behavioural cloning only: ζ = 1, no Q-filter |
| `alternating` | Alternating BC-SAC: a log-likelihood BC step every 8 SAC updates (lr 5e-5) |
| `full_no_filter` | Not trained separately: the `full` checkpoints evaluated with `--filter off` |

Each ablation changes only its own component; every other setting is identical.

---

## Evaluation protocol and metrics

| Condition | Town | Weather | Traffic | Spawn points |
|---|---|---|---|---|
| C1 held-out routes | Town01 | ClearNoon | 20 vehicles, 10 pedestrians | 50–69 |
| C2 new weather | Town01 | WetCloudySunset | 20 vehicles, 10 pedestrians | 50–69 |
| C3 dense traffic | Town01 | ClearNoon | 40 vehicles, 30 pedestrians | 50–69 |
| C4 unseen town | Town02 | ClearNoon | 20 vehicles, 10 pedestrians | 0–19 |

Each route is about 60 m (30 waypoints, 2 m apart) and is driven with five fixed, route-dependent
traffic seeds that are identical for every method. Three training seeds give 300 episodes per
configuration and condition. The policy acts deterministically (tanh μ).

**Metrics:** success, collision, lane-departure and timeout rates; route completion; mean speed;
RMS lane deviation; mean absolute jerk; near-miss rate (gap < 1.5 m); mean minimum gap; filter
overrides per km; normalised return (relative to the autopilot); steps to 90 % of the final return;
and expert MSE on the held-out demonstration split.

---

## Hyperparameters

All values are in [`wirin/config.py`](wirin/config.py).

| Group | Parameter | Value |
|---|---|---|
| SAC | discount γ / target rate τ | 0.92 / 0.005 |
| | actor and critic learning rate | 1e-4 |
| | temperature: α₀, learning rate, target entropy, clamp | 0.7, 3e-5, −2, [0.05, 1] |
| | batch (rollout + demonstration) | 64 + 64 |
| | rollout buffer / warm-up / gradient clip | 50,000 / 1,000 steps / 1.0 |
| | training budget | 100,000 environment steps |
| Blending | ζ schedule | 0.70 → 0.05 over 20,000 actor updates |
| | Q-filter start T_q / λ_Q floor | 5,000 updates / 1 |
| APF reward | d_s, t_h, b | 2 m, 0.5 s, 6 m/s² |
| | d_lat, η floor, w, U_ref | 1.5 m, 0.05, 1, 0.5 |
| Driving reward | v_ref, speed weight, terminal penalty C | 11.1 m/s, 0.5, 40 |
| Filter | k_rep, d₀, d_min, F_thr | 4, 4 m, 1.5 m, ≈ 0.741 |
| Episodes | step limit, goal radius, lane departure | 500 steps, 5 m, 20 consecutive steps |

---

## Outputs and logs

Each run writes to `runs/<config>/seed_<seed>/`:

| File | Content |
|---|---|
| `config.json` | the exact configuration of the run |
| `ckpt_step_*.pt`, `final.pt` | checkpoints every 5,000 steps and at the end |
| `train_updates.csv` | actor, critic 1/2, BC and SAC losses; ζ, λ_Q, α, Q-filter pass rate |
| `train_episodes.csv` | return, length, outcome and reward components per training episode |
| `periodic_eval.csv` | evaluation every 5,000 steps (20 routes, filter on) and validation expert MSE |

Evaluations write per-episode CSV files and a metrics JSON to `eval/<config>/seed_<seed>/`.
`bc_sac_plots.py` turns these into learning curves and `figures/summary.csv`.

---

## Reproducibility

* **Seeds:** training seeds 42, 123 and 7; the dataset split and validation subset use seed 0;
  evaluation traffic seeds depend only on the route.
* **No leakage:** training uses spawn points 0–49 and evaluation uses 50–69 (and Town02 for C4).
  The demonstration split is by episode, so no episode appears in two splits.
* **Same preprocessing everywhere:** collection, training, evaluation and inference share one state
  builder and one panorama function.
* **Version pinning:** `requirements.txt` lists the exact package versions; the CARLA server version
  is checked at start-up.
* **Implementation details:** choices the paper leaves open (for example the Hough parameters) are
  documented in [`IMPLEMENTATION_NOTES.md`](IMPLEMENTATION_NOTES.md).

---

## Citation

If you use this code, please cite:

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

---

## License and acknowledgements

This project is released under the [MIT License](LICENSE).

The work was carried out at RV College of Engineering, Bengaluru. It builds on the
[CARLA simulator](https://carla.org), [PyTorch](https://pytorch.org) and
[torchvision](https://pytorch.org/vision) (ImageNet ResNet-18 weights).

For questions, please open an issue on this repository.
