"""CARLA environment of Sections III-A, III-B and V-A/B/E.

* synchronous mode, dt = 0.1 s; Traffic Manager NPCs and expert at 11.1 m/s, 2.5 m gap
* ego 2017 Lincoln MKZ; three 400x224 90-degree RGB cameras at yaw -85/0/+85, x=2.0, z=1.5;
  collision sensor; optional LiDAR for visualisation only (never observed)
* route of 30 lane waypoints 2 m apart from the spawn point
* terminal (d = 1): collision, or the centre outside the route lane for 20 consecutive steps
* truncated (d = 0): within 5 m of the last waypoint, or 500 steps
* reward Eq. (21) from `wirin.apf`, deployment filter Eqs. (26)-(29) when enabled

`step()` returns (obs, reward, terminal, truncated, info) with obs = (image uint8 (3,112,336),
state float32 (40,)). The `carla` module is imported lazily so the rest of the package (and
the tests) work without a simulator.
"""
from __future__ import annotations

import math
import queue
import random
import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .apf import Box, deployment_filter, min_gap, step_reward
from .config import Condition, Config
from .lane import detect_lane
from .state import (RoutePoint, action_to_control, build_state, carla_image_to_rgb,
                    control_to_action, next_route_waypoints, route_lane_geometry, stitch_panorama)


def _carla():
    """Import the CARLA client lazily. If it is not pip-installed, $CARLA_ROOT is searched for
    PythonAPI/carla/dist/carla-*.egg (or .whl) matching this Python version."""
    try:
        import carla  # noqa: WPS433 (lazy on purpose)
    except ImportError:
        import glob
        import os
        import sys
        root = os.environ.get("CARLA_ROOT")
        tag = f"py{sys.version_info.major}.{sys.version_info.minor}"
        eggs = sorted(glob.glob(os.path.join(root, "PythonAPI", "carla", "dist", f"carla-*{tag}*"))) if root else []
        if not eggs:
            raise ImportError("CARLA Python API not found: `pip install carla==0.9.14` (or 0.9.15) "
                              "or set CARLA_ROOT to the simulator folder")
        sys.path.append(eggs[-1])
        import carla  # noqa: WPS433
    return carla


# --------------------------------------------------------------------------- actor -> record
def actor_to_box(actor, kind: Optional[str] = None) -> Box:
    """Simulator actor -> oriented box record (world frame). Duck-typed for the tests."""
    tf = actor.get_transform()
    bb = actor.bounding_box
    yaw = math.radians(tf.rotation.yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    cx = tf.location.x + bb.location.x * c - bb.location.y * s
    cy = tf.location.y + bb.location.x * s + bb.location.y * c
    v = actor.get_velocity()
    if kind is None:
        kind = "pedestrian" if actor.type_id.startswith("walker") else "vehicle"
    return Box(cx, cy, yaw, float(bb.extent.x), float(bb.extent.y), float(v.x), float(v.y), kind, int(actor.id))


class CarlaDrivingEnv:
    def __init__(self, cfg: Config, condition: Optional[Condition] = None, seed: int = 0):
        carla = _carla()
        self.cfg = cfg
        self.cond = condition or Condition("train", town=cfg.sim.town, weather=cfg.sim.weather,
                                           n_vehicles=cfg.sim.n_vehicles, n_pedestrians=cfg.sim.n_pedestrians,
                                           spawn_points=cfg.task.train_spawn_points)
        self.client = carla.Client(cfg.sim.host, cfg.sim.port)
        self.client.set_timeout(cfg.sim.client_timeout)
        self._check_version()
        self.world = self.client.get_world()
        if not self.world.get_map().name.endswith(self.cond.town):
            self.world = self.client.load_world(self.cond.town)
        self.map = self.world.get_map()
        self.bp = self.world.get_blueprint_library()
        self._orig_settings = self.world.get_settings()
        st = self.world.get_settings()
        st.synchronous_mode = True
        st.fixed_delta_seconds = cfg.sim.dt
        self.world.apply_settings(st)
        self.world.set_weather(getattr(carla.WeatherParameters, self.cond.weather))
        self.tm = self.client.get_trafficmanager(cfg.sim.tm_port)
        self.tm.set_synchronous_mode(True)
        self.tm.set_global_distance_to_leading_vehicle(cfg.sim.tm_min_distance)
        self.spawn_points = self.map.get_spawn_points()
        self.npc_ids: List[int] = []
        self.walker_ids: List[int] = []
        self.walker_ctrl_ids: List[int] = []
        self.ego = None
        self.sensors = []
        self.lidar = None
        self.last_lidar = None
        self.seed_traffic(seed)

    # ------------------------------------------------------------------ setup
    def _check_version(self) -> None:
        try:
            server = self.client.get_server_version()
        except Exception:                                    # pragma: no cover
            return
        if not str(server).startswith(self.cfg.sim.carla_version):
            warnings.warn(f"CARLA server {server} != configured {self.cfg.sim.carla_version} "
                          "(paper: 0.9.14). Results may not be comparable.")

    def _set_speed(self, actor) -> None:
        kmh = self.cfg.sim.tm_target_speed * 3.6
        if hasattr(self.tm, "set_desired_speed"):
            self.tm.set_desired_speed(actor, kmh)
        else:                                                # older API: % below the speed limit
            limit = max(actor.get_speed_limit(), 1.0)
            self.tm.vehicle_percentage_speed_difference(actor, 100.0 * (1.0 - kmh / limit))

    def seed_traffic(self, seed: int) -> None:
        """(Re)spawn NPC vehicles and pedestrians from `seed` (TM and walker generator seeded)."""
        carla = _carla()
        self._destroy_traffic()
        rng = random.Random(seed)
        self.tm.set_random_device_seed(seed)
        self.world.set_pedestrians_seed(seed)
        vbps = [b for b in self.bp.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
        pts = list(self.spawn_points)
        rng.shuffle(pts)
        batch = []
        for sp in pts[: self.cond.n_vehicles]:
            b = rng.choice(vbps)
            b.set_attribute("role_name", "npc")
            batch.append(carla.command.SpawnActor(b, sp).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, self.cfg.sim.tm_port)))
        for r in self.client.apply_batch_sync(batch, True):
            if not r.error:
                self.npc_ids.append(r.actor_id)
        for a in self.world.get_actors(self.npc_ids):
            self._set_speed(a)
        # pedestrians with CARLA's walker AI controller
        wbps = self.bp.filter("walker.pedestrian.*")
        locs = []
        for _ in range(self.cond.n_pedestrians * 3):
            loc = self.world.get_random_location_from_navigation()
            if loc is not None:
                locs.append(loc)
            if len(locs) >= self.cond.n_pedestrians:
                break
        batch = []
        for loc in locs:
            b = rng.choice(wbps)
            if b.has_attribute("is_invincible"):
                b.set_attribute("is_invincible", "false")
            batch.append(carla.command.SpawnActor(b, carla.Transform(loc)))
        for r in self.client.apply_batch_sync(batch, True):
            if not r.error:
                self.walker_ids.append(r.actor_id)
        cbp = self.bp.find("controller.ai.walker")
        batch = [carla.command.SpawnActor(cbp, carla.Transform(), wid) for wid in self.walker_ids]
        for r in self.client.apply_batch_sync(batch, True):
            if not r.error:
                self.walker_ctrl_ids.append(r.actor_id)
        self.world.tick()
        for c in self.world.get_actors(self.walker_ctrl_ids):
            c.start()
            c.go_to_location(self.world.get_random_location_from_navigation())
            c.set_max_speed(1.0 + rng.random() * 0.5)
        self.world.tick()

    def _destroy_traffic(self) -> None:
        carla = _carla()
        for c in self.world.get_actors(self.walker_ctrl_ids):
            c.stop()
        ids = self.walker_ctrl_ids + self.walker_ids + self.npc_ids
        if ids:
            self.client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)
        self.npc_ids, self.walker_ids, self.walker_ctrl_ids = [], [], []

    # ------------------------------------------------------------------ episode
    def build_route(self, start_tf) -> List[RoutePoint]:
        t = self.cfg.task
        wp = self.map.get_waypoint(start_tf.location)
        route = []
        for _ in range(t.route_waypoints):
            nxt = wp.next(t.waypoint_spacing)
            if not nxt:
                break
            wp = nxt[0]
            tf = wp.transform
            route.append(RoutePoint(tf.location.x, tf.location.y, math.radians(tf.rotation.yaw), wp.lane_width))
        return route

    def _spawn_ego(self, sp_index: int):
        """Spawn at the given spawn point. If it is blocked, tick and retry; as a last resort the
        NPC occupying it is removed (the start point is never changed)."""
        b = self.bp.find(self.cfg.sim.ego_blueprint)
        b.set_attribute("role_name", "hero")
        sp = self.spawn_points[sp_index]
        for attempt in range(20):
            actor = self.world.try_spawn_actor(b, sp)
            if actor is not None:
                return actor, sp
            self.world.tick()
            if attempt == 10:
                for a in self.world.get_actors(self.npc_ids):
                    if a.get_location().distance(sp.location) < 6.0:
                        a.destroy()
                        self.npc_ids.remove(a.id)
        raise RuntimeError(f"spawn point {sp_index} stayed blocked")

    def _attach_sensors(self) -> None:
        carla = _carla()
        s = self.cfg.sensors
        cam = self.bp.find("sensor.camera.rgb")
        cam.set_attribute("image_size_x", str(s.cam_width))
        cam.set_attribute("image_size_y", str(s.cam_height))
        cam.set_attribute("fov", str(s.cam_fov))
        self._cam_q = [queue.Queue() for _ in range(3)]
        for q, yaw in zip(self._cam_q, s.cam_yaws):
            a = self.world.spawn_actor(cam, carla.Transform(carla.Location(x=s.cam_x, z=s.cam_z),
                                                            carla.Rotation(yaw=yaw)), attach_to=self.ego)
            a.listen(q.put)
            self.sensors.append(a)
        col = self.world.spawn_actor(self.bp.find("sensor.other.collision"), carla.Transform(), attach_to=self.ego)
        self._collided = False
        col.listen(lambda e: setattr(self, "_collided", True))
        self.sensors.append(col)
        if s.lidar_for_visualization:
            lb = self.bp.find("sensor.lidar.ray_cast")
            for k, v in (("range", s.lidar_range), ("rotation_frequency", s.lidar_rotation_frequency),
                         ("channels", s.lidar_channels), ("points_per_second", s.lidar_points_per_second),
                         ("upper_fov", s.lidar_upper_fov), ("lower_fov", s.lidar_lower_fov)):
                lb.set_attribute(k, str(v))
            self.lidar = self.world.spawn_actor(lb, carla.Transform(carla.Location(x=s.lidar_x, z=s.lidar_z)),
                                                attach_to=self.ego)
            self.lidar.listen(lambda d: setattr(self, "last_lidar", d))   # visualisation only
            self.sensors.append(self.lidar)

    def reset(self, spawn_index: int, traffic_seed: Optional[int] = None, autopilot: bool = False):
        if traffic_seed is not None:
            self.seed_traffic(traffic_seed)
        self._destroy_ego()
        self.ego, sp = self._spawn_ego(spawn_index)
        self.spawn_index = spawn_index
        self.route = self.build_route(sp)
        self._attach_sensors()
        self.autopilot = autopilot
        if autopilot:
            self.ego.set_autopilot(True, self.cfg.sim.tm_port)
            self._set_speed(self.ego)
            if hasattr(self.tm, "set_path"):
                carla = _carla()
                self.tm.set_path(self.ego, [carla.Location(p.x, p.y, 0.5) for p in self.route])
        self.t = 0
        self.outside_steps = 0
        self.max_route_idx = 0
        self.prev_action = np.zeros(2, np.float32)
        self.frame = self.world.tick()
        return self._observe()

    # ------------------------------------------------------------------ observation
    def _frames(self) -> List[np.ndarray]:
        s = self.cfg.sensors
        out = []
        for q in self._cam_q:
            img = None
            while True:
                try:
                    d = q.get(timeout=2.0)
                except queue.Empty:
                    break
                if d.frame >= self.frame:
                    img = d
                    break
            out.append(carla_image_to_rgb(img.raw_data, s.cam_height, s.cam_width) if img is not None
                       else np.zeros((s.cam_height, s.cam_width, 3), np.uint8))
        return out

    def ego_box(self) -> Box:
        return actor_to_box(self.ego, "vehicle")

    def obstacles(self) -> List[Box]:
        out = []
        for pat in ("vehicle.*", "walker.pedestrian.*"):
            for a in self.world.get_actors().filter(pat):
                if a.id != self.ego.id:
                    out.append(actor_to_box(a))
        ego = self.ego_box()
        r = self.cfg.task.obstacle_radius
        return [o for o in out if math.hypot(o.x - ego.x, o.y - ego.y) <= r]

    def _observe(self):
        left, centre, right = self._frames()
        s = self.cfg.sensors
        image = stitch_panorama(left, centre, right, s.pano_width, s.pano_height)
        ego = self.ego_box()
        e_lat, psi, lane_w, idx = route_lane_geometry(self.route, ego)
        self.max_route_idx = max(self.max_route_idx, idx)
        delta, ldet, rdet = detect_lane(centre, self.cfg.lane)
        yaw_rate = math.radians(self.ego.get_angular_velocity().z)     # CARLA gives deg/s
        obs = self.obstacles()
        state = build_state(ego, yaw_rate, next_route_waypoints(self.route, ego, idx), delta, psi,
                            ldet, rdet, obs, self.prev_action, self.cfg)
        self._cache = {"ego": ego, "obstacles": obs, "e_lat": e_lat, "psi": psi, "lane_w": lane_w,
                       "idx": idx, "centre": centre}
        return image, state

    # ------------------------------------------------------------------ step
    def step(self, action: Optional[Sequence[float]] = None, apply_filter: bool = False):
        carla = _carla()
        c = self._cache
        fired, f_lon = False, 0.0
        if self.autopilot:
            executed = None                                  # read after the tick
        else:
            a = np.clip(np.asarray(action, np.float32), -1, 1)
            if apply_filter:
                a, fired, f_lon = deployment_filter(a, c["ego"], c["obstacles"], self.cfg.filter,
                                                    self.cfg.task.obstacle_radius)
            steer, thr, brk = action_to_control(a)
            self.ego.apply_control(carla.VehicleControl(steer=steer, throttle=thr, brake=brk))
            executed = a
        self.frame = self.world.tick()
        if self.autopilot:
            ctl = self.ego.get_control()
            executed = control_to_action(ctl.steer, ctl.throttle, ctl.brake)
        self.t += 1
        self.prev_action = np.asarray(executed, np.float32)
        obs = self._observe()
        c = self._cache
        ego, t = c["ego"], self.cfg.task
        collision = bool(self._collided)
        outside = abs(c["e_lat"]) > c["lane_w"] / 2.0
        self.outside_steps = self.outside_steps + 1 if outside else 0
        departure = self.outside_steps >= t.lane_departure_steps
        goal = self.route[-1]
        at_goal = math.hypot(ego.x - goal.x, ego.y - goal.y) < t.goal_radius
        terminal = collision or departure
        truncated = (not terminal) and (at_goal or self.t >= t.max_episode_steps)
        r = step_reward(ego, c["psi"], c["e_lat"], c["lane_w"], c["obstacles"], terminal,
                        self.cfg.reward, t.obstacle_radius)
        outcome = None
        if terminal:
            outcome = "collision" if collision else "lane_departure"
        elif truncated:
            outcome = "success" if at_goal else "timeout"
        h = ego.heading()
        info = {"speed": ego.speed, "v_lon": float(np.dot([ego.vx, ego.vy], h)), "e_lat": c["e_lat"],
                "psi": c["psi"], "min_gap": min_gap(ego, c["obstacles"], t.obstacle_radius),
                "collision": collision, "lane_departure": departure, "filter_fired": fired, "F_lon": f_lon,
                "route_fraction": self.max_route_idx / max(len(self.route) - 1, 1),
                "executed_action": self.prev_action.copy(), "outcome": outcome, **{k: r[k] for k in
                ("r_v", "r_off", "R_APF", "U_sum", "r_terminal")}}
        return obs, float(r["reward"]), terminal, truncated, info

    # ------------------------------------------------------------------ cleanup
    def _destroy_ego(self) -> None:
        for s in self.sensors:
            if s.is_alive:
                s.stop()
                s.destroy()
        self.sensors = []
        self.lidar = None
        if self.ego is not None and self.ego.is_alive:
            self.ego.destroy()
        self.ego = None

    def close(self) -> None:
        self._destroy_ego()
        self._destroy_traffic()
        self.world.apply_settings(self._orig_settings)
        self.tm.set_synchronous_mode(False)
