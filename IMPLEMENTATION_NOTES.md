# Implementation notes: interpretations and known differences

The paper (`wirin_draft.pdf`, Sections III–V) is the specification. Where the paper is silent,
the choice below was made and is marked `INTERPRETATION` in the code. None of these changes a
value the paper states. All values live in `wirin/config.py`.

## Interpretations (paper silent)

| # | Item | Choice | Where |
|---|---|---|---|
| 1 | Hough / ROI parameters of the lane detector | ρ 1 px, θ 1°, threshold 20, min length 20 px, max gap 50 px; trapezoid ROI from 55 % of the height, top width 30 %, full bottom width; slopes with \|m\| in [0.3, 5] | `LaneDetectionConfig`, `wirin/lane.py` |
| 2 | Eq. (6) when one boundary is missing | lane centre placed half a nominal width (300 px) from the detected boundary; flag of the missing side = 0; no boundary at all → δ_lane = 0 | `wirin/lane.py` |
| 3 | Pixel normalisation | ImageNet mean/std inside the encoder, so collection, training, evaluation and inference all use identical preprocessing (uint8 panorama → /255 → ImageNet normalisation) | `ModelConfig.imagenet_normalize` |
| 4 | Frozen ResNet layers | stem, layer1, layer2 run under `no_grad` and stay in eval mode (BatchNorm statistics frozen at ImageNet values) | `CameraEncoder.train` |
| 5 | "Oncoming and crossing" road users (v_i = 0, Eq. 18) | direction of motion more than 45° away from the ego heading, or speed below 1 mm/s | `RewardConfig.same_direction_max_angle_deg` |
| 6 | g_lon, g_lat (Eq. 19) | separation of the two boxes' projected intervals on ĥ and on its normal (0 when they overlap); the field is symmetric, so users behind the ego also count | `apf.projected_gaps` |
| 7 | e_lat, ψ, w_lane, lane departure | measured from the nearest route waypoint (map lane of the planned route), not from the camera | `state.route_lane_geometry` |
| 8 | Route shorter than 5 waypoints ahead | missing waypoints repeat the last one | `state.next_route_waypoints` |
| 9 | State scaling | raw physical units (m, m/s, rad), no normalisation; NaN/inf replaced by 0 | `state.build_state` |
| 10 | "Previous action" in the state | the action actually executed (after clipping, and after the filter at deployment) | `CarlaDrivingEnv.step` |
| 11 | Yaw rate | CARLA reports deg/s; converted to rad/s | `CarlaDrivingEnv._observe` |
| 12 | Obstacle velocities in the state | rotated into the ego frame, like their positions | `state.build_state` |
| 13 | Expert label alignment | observation recorded before the tick; the label is the control the Traffic Manager applied in that tick (`get_control()` after the tick), mapped by Eq. (5) | `CarlaDrivingEnv.step` |
| 14 | Expert route | `TrafficManager.set_path` with the 30 route waypoints and `set_desired_speed(40 km/h)` (fallback: percentage below the speed limit) | `CarlaDrivingEnv.reset` |
| 15 | Split by frames | episodes shuffled once (seed 0) and assigned to train until 70 % of the frames, then val to 85 %, then test; validation subset of 2,000 frames drawn with seed 0 and stored in `split.json` | `wirin/dataset.py` |
| 16 | Traffic seeds for evaluation | route i, seed k → `10000 + 100·i + k`, identical for every method and training seed | `evaluation.traffic_seed` |
| 17 | Periodic evaluation | the 20 evaluation routes with one traffic seed each, filter on, every 5,000 environment steps; afterwards the interrupted training episode is restarted (its last transition keeps d = 0) | `Trainer.periodic` |
| 18 | Override count | rising edges of the filter's "fired" flag (one activation may last several steps), divided by distance driven | `metrics.EpisodeRecorder` |
| 19 | Near miss | steps with minimum box gap ρ < d_min = 1.5 m and no collision in that step | `metrics.EpisodeRecorder` |
| 20 | Steps to 90 % | first step at which the periodic return reaches 90 % of that seed's final periodic return (linear interpolation); undefined (NaN) when the final return ≤ 0 | `metrics.steps_to_fraction` |
| 21 | BC-only | the same number of actor updates as the online runs (one per step after the 1,000-step warm-up), ζ = 1, m = 1, no environment interaction except the periodic evaluations | `Trainer._train_bc_only` |
| 22 | Alternating BC-SAC | log-likelihood labels clipped to ±(1 − 1e-6) before `atanh`; its own Adam optimiser, lr 5e-5 | `ObjectiveConfig.alt_*` |
| 23 | full_no_filter | not a separate training run: the `full` checkpoints evaluated with `--filter off` | `bc_sac_train.py`, `bc_sac_inference.py` |
| 24 | Blocked spawn point | tick and retry; after 10 attempts remove the NPC parked on it. The start point is never changed | `CarlaDrivingEnv._spawn_ego` |
| 25 | α update in the blended objective | uses log π of the rollout batch sampled for the actor step (detached), after the actor step | `BCSACAPFAgent.update_actor_and_alpha` |

## Points in the paper to be aware of

* **Eq. (25) and C = 40.** With α₀ = 0.7 the bound is 55; with α at its floor 0.05 it is 38.75.
  The paper uses C = 40, which covers the bound only once α has decayed. The code keeps C = 40
  (`RewardConfig.terminal_penalty`) and does not change it. `config.eq25_bound` computes both values.
* **CARLA version.** Paper 0.9.14. Default 0.9.14; for 0.9.15 set `WIRIN_CARLA_VERSION=0.9.15`.

## Limitations

* The rollout buffer is not saved in checkpoints. `--resume` restarts with an empty buffer
  and does not repeat the warm-up; prefer uninterrupted runs.
