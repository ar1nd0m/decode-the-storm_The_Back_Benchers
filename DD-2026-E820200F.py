"""SkyFleetController with Priority-Weighted SJF scheduling, global matching, batching, hazard waypoints, recon, perishables, and blackout awareness."""

from __future__ import annotations

import math
from typing import Any

from skyfleet.helpers import (
    CHARGE_RATE_PER_TICK,
    DELIVERY_RADIUS,
    DIST_DRAIN_COEFF,
    DRONE_SPECS,
    HUB_DOCK_RADIUS,
    NFZ_EXTRA_DRAIN,
    NFZ_SPEED_MULT,
    PERISHABLE_MIN_FRESHNESS,
    STORM_BATTERY_MULT,
    STORM_SPEED_MULT,
    STORM_WIND_COUPLING,
    WEIGHT_DRAIN_COEFF,
    WIND_DRIFT_FACTOR,
    distance,
    estimate_battery,
    eta_ticks,
    in_nfz,
    in_storm,
    intersects_nfz,
    intersects_storm,
    nearest_hub,
    reachable_hubs,
    segment_intersects_circle,
)

PRIORITY_WEIGHT: dict[str, float] = {
    "CRITICAL": 4.0,
    "URGENT": 2.0,
    "STANDARD": 1.0,
}


class SkyFleetController:
    """Online controller with WSJF + priority/deadline scheduling and exact hazard/battery routing."""

    ENABLE_EMERGENCY_RELAY = True

    def __init__(
        self,
        config: dict[str, Any],
        safety_margin: float = 6.0,
        margin_pct: float = 0.06,
    ) -> None:
        self.hubs: dict[str, dict[str, Any]] = {h["id"]: h for h in config["hubs"]}
        self.initial_recon_zones: dict[str, dict[str, Any]] = {
            rz["id"]: rz for rz in config.get("initial_recon_zones", [])
        }
        self.initial_blackouts: list[dict[str, Any]] = list(
            config.get("initial_hub_blackouts", [])
        )
        self.scanned_recon_ids: set[str] = set()
        self.relay_cargo_dest: dict[str, str] = {}
        self.relayed_done: set[str] = set()
        self.safety_margin: float = float(safety_margin)
        self.margin_pct: float = float(margin_pct)
        self._tick_env_cache: dict[
            int, tuple[float, float, list[dict[str, Any]], list[dict[str, Any]]]
        ] = {}

    def select_fleet(self, config: dict[str, Any]) -> list[dict[str, str]] | None:
        """Draft a deterministic, budget-safe fleet ordered HEAVY -> RUNNER -> SCOUT."""
        budget = int(config["fleet_budget"])
        max_size = int(config["max_fleet_size"])
        map_center = float(config.get("map_size", 1000.0)) * 0.5
        specs = config.get("drone_specs") or DRONE_SPECS
        hubs = sorted(config.get("hubs", []), key=lambda h: h["id"])
        if not hubs or max_size <= 0 or budget <= 0:
            return None

        c_scout = int(specs["SCOUT"]["cost"])
        c_runner = int(specs["RUNNER"]["cost"])
        c_heavy = int(specs["HEAVY"]["cost"])
        if budget < min(c_scout, c_runner, c_heavy):
            return None

        recon_zones = config.get("initial_recon_zones", [])
        blackouts = config.get("initial_hub_blackouts", [])
        storms = config.get("initial_storms", [])
        total_pads = sum(max(1, int(h.get("charge_pads", 1))) for h in hubs)
        num_hubs = len(hubs)

        est_fleet = min(max_size, max(1, budget // c_runner))
        pad_scarcity = est_fleet > total_pads * 1.4
        avg_hub_dist = 0.0
        if num_hubs > 1:
            pair_dists = [
                distance(hubs[i]["x"], hubs[i]["y"], hubs[j]["x"], hubs[j]["y"])
                for i in range(num_hubs)
                for j in range(i + 1, num_hubs)
            ]
            avg_hub_dist = sum(pair_dists) / len(pair_dists)

        scout_target = 2 + min(2, len(recon_zones))
        if len(recon_zones) == 0 and pad_scarcity:
            scout_target = 2
        if avg_hub_dist > 550.0 and len(recon_zones) > 0:
            scout_target = max(scout_target, 3)

        heavy_target = 2 if budget >= (c_heavy * 2 + c_runner * 2 + c_scout) else 1
        if budget >= 1200 and num_hubs >= 3:
            heavy_target = 3

        counts: dict[str, int] = {"HEAVY": 0, "RUNNER": 0, "SCOUT": 0}
        spent = 0

        for cls in ("HEAVY", "RUNNER", "SCOUT"):
            cost = int(specs[cls]["cost"])
            if sum(counts.values()) < max_size and spent + cost <= budget:
                counts[cls] += 1
                spent += cost

        while counts["HEAVY"] < heavy_target and sum(counts.values()) < max_size and spent + c_heavy <= budget:
            counts["HEAVY"] += 1
            spent += c_heavy

        while counts["SCOUT"] < scout_target and sum(counts.values()) < max_size and spent + c_scout <= budget:
            counts["SCOUT"] += 1
            spent += c_scout

        while sum(counts.values()) < max_size:
            if spent + c_runner <= budget:
                counts["RUNNER"] += 1
                spent += c_runner
            elif spent + c_scout <= budget:
                counts["SCOUT"] += 1
                spent += c_scout
            else:
                break

        rem = budget - spent
        upgrade_runner_delta = c_runner - c_scout
        upgrade_heavy_delta = c_heavy - c_runner
        while rem > 0:
            if rem >= upgrade_heavy_delta and counts["RUNNER"] > 3 and counts["HEAVY"] < heavy_target:
                counts["RUNNER"] -= 1
                counts["HEAVY"] += 1
                rem -= upgrade_heavy_delta
            elif rem >= upgrade_runner_delta and counts["SCOUT"] > max(2, len(recon_zones) + 2):
                counts["SCOUT"] -= 1
                counts["RUNNER"] += 1
                rem -= upgrade_runner_delta
            else:
                break

        early_blackout_hubs = {
            b["hub_id"] for b in blackouts if int(b.get("start_tick", 999)) <= 60
        }
        hub_weights: dict[str, float] = {}
        for h in hubs:
            hid = h["id"]
            w = float(max(1, int(h.get("charge_pads", 1))))
            if hid in early_blackout_hubs:
                w *= 0.6
            d_center = distance(h["x"], h["y"], map_center, map_center)
            w *= 1.0 + max(0.0, (map_center - d_center) / (8.0 * map_center))
            if any(distance(h["x"], h["y"], s["x"], s["y"]) <= float(s["radius"]) + 40.0 for s in storms):
                w *= 0.85
            hub_weights[hid] = w

        hub_assigned = {h["id"]: 0 for h in hubs}

        def pick_hub_for_class(dclass: str) -> str:
            if dclass == "SCOUT" and recon_zones:
                rz = sorted(recon_zones, key=lambda r: (int(r.get("active_tick", 0)), r["id"]))[0]
                best_h = min(
                    hubs,
                    key=lambda h: (
                        hub_assigned[h["id"]] / hub_weights[h["id"]],
                        distance(h["x"], h["y"], rz["x"], rz["y"]),
                        h["id"],
                    ),
                )
                return best_h["id"]
            best_h = min(
                hubs,
                key=lambda h: (
                    hub_assigned[h["id"]] / hub_weights[h["id"]],
                    -int(h.get("charge_pads", 1)),
                    h["id"],
                ),
            )
            return best_h["id"]

        draft: list[dict[str, str]] = []
        for dclass in ("HEAVY", "RUNNER", "SCOUT"):
            for _ in range(counts[dclass]):
                hid = pick_hub_for_class(dclass)
                hub_assigned[hid] += 1
                draft.append({"drone_class": dclass, "home_hub": hid})

        return draft if draft else None

    @staticmethod
    def _reflect_coord(val: float, limit: float) -> float:
        """Reflect coordinate across [0, limit] walls matching SimulationEngine."""
        if limit <= 0.0:
            return 0.0
        period = 2.0 * limit
        m = val % period
        if m > limit:
            m = period - m
        return max(0.0, min(limit, m))

    def _wind_at_tick(self, sim_tick: int, state: dict[str, Any]) -> tuple[float, float]:
        """Return forecasted wind (vx, vy) at sim_tick."""
        wx = float(state["wind"]["vx"])
        wy = float(state["wind"]["vy"])
        for entry in state.get("wind_forecast", []):
            if int(entry["tick"]) <= sim_tick:
                wx = float(entry["vx"])
                wy = float(entry["vy"])
            else:
                break
        return wx, wy

    def _get_step_env(
        self,
        sim_tick: int,
        state: dict[str, Any],
    ) -> tuple[float, float, list[dict[str, Any]], list[dict[str, Any]]]:
        """Cached per-tick (wx, wy, projected_storms, active_nfzs) at sim_tick."""
        cached = self._tick_env_cache.get(sim_tick)
        if cached is not None:
            return cached

        base_tick = int(state["tick"])
        step_offset = max(0, sim_tick - base_tick)
        wx, wy = self._wind_at_tick(sim_tick, state)
        map_size = float(state.get("map_size", 1000.0))

        step_storms: list[dict[str, Any]] = []
        for s in state.get("storms", []):
            raw_x = float(s["x"]) + step_offset * (float(s.get("vx", 0.0)) + STORM_WIND_COUPLING * wx)
            raw_y = float(s["y"]) + step_offset * (float(s.get("vy", 0.0)) + STORM_WIND_COUPLING * wy)
            sx = self._reflect_coord(raw_x, map_size)
            sy = self._reflect_coord(raw_y, map_size)
            rad = float(s["radius"])
            if s.get("surge_status") in ("WARNING", "SURGE") and step_offset >= 5:
                rad = max(rad, float(s.get("target_radius", rad)))
            step_storms.append({"id": s.get("id", "S"), "x": sx, "y": sy, "radius": rad})

        step_nfzs = [
            {**z, "status": "ACTIVE"}
            for z in state.get("no_fly_zones", [])
            if int(z.get("start_tick", 0)) <= sim_tick <= int(z.get("end_tick", 9999))
        ]
        res = (wx, wy, step_storms, step_nfzs)
        self._tick_env_cache[sim_tick] = res
        return res

    def _raw_move_step(
        self,
        x: float,
        y: float,
        aim_x: float,
        aim_y: float,
        eff_speed: float,
        wx: float,
        wy: float,
        map_size: float,
        base_drain: float,
        payload_weight: float,
        step_storms: list[dict[str, Any]],
        step_nfzs: list[dict[str, Any]],
    ) -> tuple[float, float, float, bool, bool]:
        """Execute exact single-tick MOVE math given an aim coordinate."""
        dx = aim_x - x
        dy = aim_y - y
        dist_rem = math.hypot(dx, dy)
        if dist_rem > 1e-6:
            step_len = min(dist_rem, eff_speed)
            move_dx = (dx / dist_rem) * step_len + WIND_DRIFT_FACTOR * wx
            move_dy = (dy / dist_rem) * step_len + WIND_DRIFT_FACTOR * wy
        else:
            move_dx = WIND_DRIFT_FACTOR * wx
            move_dy = WIND_DRIFT_FACTOR * wy

        nx = max(0.0, min(map_size, x + move_dx))
        ny = max(0.0, min(map_size, y + move_dy))
        actual_dist = math.hypot(nx - x, ny - y)

        storm_hit = intersects_storm(x, y, nx, ny, step_storms)
        nfz_hit = intersects_nfz(x, y, nx, ny, step_nfzs)
        mult = STORM_BATTERY_MULT if storm_hit else 1.0
        tick_drain = (
            base_drain
            + DIST_DRAIN_COEFF * actual_dist
            + WEIGHT_DRAIN_COEFF * payload_weight
        ) * mult + (NFZ_EXTRA_DRAIN if nfz_hit else 0.0)
        return tick_drain, nx, ny, nfz_hit, storm_hit

    def _wind_compensated_aim(
        self,
        x: float,
        y: float,
        target_x: float,
        target_y: float,
        eff_speed: float,
        wx: float,
        wy: float,
        map_size: float,
        base_drain: float,
        payload_weight: float,
        step_storms: list[dict[str, Any]],
        step_nfzs: list[dict[str, Any]],
    ) -> tuple[float, float]:
        """Compute wind-compensated MOVE target in [0, map_size], verified not to worsen hazard hits."""
        drift_x = WIND_DRIFT_FACTOR * wx
        drift_y = WIND_DRIFT_FACTOR * wy
        dx = target_x - x
        dy = target_y - y
        dist_rem = math.hypot(dx, dy)

        raw_x = max(0.0, min(map_size, target_x))
        raw_y = max(0.0, min(map_size, target_y))
        if dist_rem <= 1e-6 or math.hypot(drift_x, drift_y) <= 0.25:
            return raw_x, raw_y

        if dist_rem <= eff_speed:
            cand_x = max(0.0, min(map_size, target_x - drift_x))
            cand_y = max(0.0, min(map_size, target_y - drift_y))
        else:
            ux = dx / dist_rem
            uy = dy / dist_rem
            req_x = ux * eff_speed - drift_x
            req_y = uy * eff_speed - drift_y
            req_len = math.hypot(req_x, req_y)
            if req_len <= 1e-6 or (req_x * dx + req_y * dy) <= 0.0:
                return raw_x, raw_y
            scale = max(1.0, min(dist_rem, eff_speed * 2.0) / req_len)
            cand_x = max(0.0, min(map_size, x + req_x * scale))
            cand_y = max(0.0, min(map_size, y + req_y * scale))
            if distance(x, y, cand_x, cand_y) < min(dist_rem, eff_speed) * 0.85:
                return raw_x, raw_y

        _, r_nx, r_ny, r_nfz, r_storm = self._raw_move_step(
            x, y, raw_x, raw_y, eff_speed, wx, wy, map_size, base_drain, payload_weight, step_storms, step_nfzs
        )
        _, c_nx, c_ny, c_nfz, c_storm = self._raw_move_step(
            x, y, cand_x, cand_y, eff_speed, wx, wy, map_size, base_drain, payload_weight, step_storms, step_nfzs
        )

        raw_score = (1 if r_nfz else 0, 1 if r_storm else 0, distance(r_nx, r_ny, target_x, target_y))
        comp_score = (1 if c_nfz else 0, 1 if c_storm else 0, distance(c_nx, c_ny, target_x, target_y))
        if comp_score <= raw_score:
            return cand_x, cand_y
        return raw_x, raw_y

    def _simulate_one_move(
        self,
        x: float,
        y: float,
        target_x: float,
        target_y: float,
        drone_class: str,
        payload_weight: float,
        sim_tick: int,
        state: dict[str, Any],
        use_wind_comp: bool = False,
    ) -> tuple[float, float, float, bool, bool, float, float]:
        """Simulate a single tick MOVE toward target."""
        spec = DRONE_SPECS[drone_class]
        max_speed = float(spec["max_speed"])
        base_drain = float(spec["base_drain"])
        map_size = float(state.get("map_size", 1000.0))
        wx, wy, step_storms, step_nfzs = self._get_step_env(sim_tick, state)

        storm_start = in_storm(x, y, step_storms)
        nfz_start = in_nfz(x, y, step_nfzs)
        eff_speed = (
            max_speed
            * (STORM_SPEED_MULT if storm_start else 1.0)
            * (NFZ_SPEED_MULT if nfz_start else 1.0)
        )

        if use_wind_comp:
            aim_x, aim_y = self._wind_compensated_aim(
                x, y, target_x, target_y, eff_speed, wx, wy, map_size, base_drain, payload_weight, step_storms, step_nfzs
            )
        else:
            aim_x = max(0.0, min(map_size, target_x))
            aim_y = max(0.0, min(map_size, target_y))

        tick_drain, nx, ny, nfz_hit, storm_hit = self._raw_move_step(
            x, y, aim_x, aim_y, eff_speed, wx, wy, map_size, base_drain, payload_weight, step_storms, step_nfzs
        )
        return tick_drain, nx, ny, nfz_hit, storm_hit, aim_x, aim_y

    def _deliver_drain(
        self,
        x: float,
        y: float,
        sim_tick: int,
        state: dict[str, Any],
    ) -> float:
        """Compute exact battery drain of a DELIVER action at (x, y) at sim_tick."""
        for h in state["hubs"]:
            if distance(x, y, h["x"], h["y"]) <= HUB_DOCK_RADIUS:
                return 0.0
        _, _, storms, nfzs = self._get_step_env(sim_tick, state)
        mult = STORM_BATTERY_MULT if in_storm(x, y, storms) else 1.0
        drain = 0.3 * mult
        if in_nfz(x, y, nfzs):
            drain += NFZ_EXTRA_DRAIN
        return drain

    def _fast_leg_sim(
        self,
        start_x: float,
        start_y: float,
        target_x: float,
        target_y: float,
        drone_class: str,
        payload_weight: float,
        start_tick: int,
        state: dict[str, Any],
        stop_radius: float = 0.0,
        max_steps: int = 90,
        avoid_hazards: bool = False,
    ) -> tuple[float, int, float, float]:
        """Fast single-path rollout (optionally using hazard bypass when NFZ/storm blocks path)."""
        if distance(start_x, start_y, target_x, target_y) <= max(1e-6, stop_radius):
            return 0.0, 0, float(start_x), float(start_y)

        if avoid_hazards:
            _, _, storms_now, nfzs_now = self._get_step_env(start_tick, state)
            if intersects_nfz(start_x, start_y, target_x, target_y, nfzs_now) or intersects_storm(
                start_x, start_y, target_x, target_y, storms_now
            ):
                _, drain, ticks, _, _, _, ex, ey = self._plan_route(
                    start_x,
                    start_y,
                    target_x,
                    target_y,
                    drone_class,
                    payload_weight,
                    start_tick,
                    state,
                    stop_radius=stop_radius,
                    time_weight=0.5,
                )
                return drain, ticks, ex, ey

        x = float(start_x)
        y = float(start_y)
        total_drain = 0.0
        ticks = 0

        for _ in range(max_steps):
            tick_drain, nx, ny, _, _, _, _ = self._simulate_one_move(
                x, y, target_x, target_y, drone_class, payload_weight, start_tick + ticks, state, use_wind_comp=False
            )
            total_drain += tick_drain
            ticks += 1
            x, y = nx, ny
            if distance(x, y, target_x, target_y) <= max(1e-6, stop_radius):
                break

        rem_dist = distance(x, y, target_x, target_y)
        if rem_dist > max(1e-6, stop_radius):
            total_drain += estimate_battery(
                drone_class,
                max(0.0, rem_dist - stop_radius),
                payload_weight=payload_weight,
                through_storm=True,
                through_nfz=False,
            )
        return total_drain, ticks, x, y

    def _simulate_waypoint_route(
        self,
        start_x: float,
        start_y: float,
        waypoints: list[tuple[float, float]],
        drone_class: str,
        payload_weight: float,
        start_tick: int,
        state: dict[str, Any],
        stop_radius: float = 0.0,
        max_steps: int = 95,
    ) -> tuple[float, int, float, int, int, float, float, bool]:
        """Simulate following a deterministic list of waypoints to final goal within stop_radius."""
        gx, gy = waypoints[-1]
        if distance(start_x, start_y, gx, gy) <= max(1e-6, stop_radius):
            return 0.0, 0, 0.0, 0, 0, float(start_x), float(start_y), True

        max_speed = float(DRONE_SPECS[drone_class]["max_speed"])
        wp_switch_r = max(18.0, max_speed * 0.65)
        x = float(start_x)
        y = float(start_y)
        wp_idx = 0
        total_drain = 0.0
        total_dist = 0.0
        nfz_hits = 0
        storm_hits = 0
        ticks = 0
        reached = False

        for _ in range(max_steps):
            while wp_idx < len(waypoints) - 1:
                wx_pt, wy_pt = waypoints[wp_idx]
                if distance(x, y, wx_pt, wy_pt) <= wp_switch_r:
                    wp_idx += 1
                else:
                    break

            tx, ty = waypoints[wp_idx]
            tick_drain, nx, ny, nfz_hit, storm_hit, _, _ = self._simulate_one_move(
                x, y, tx, ty, drone_class, payload_weight, start_tick + ticks, state, use_wind_comp=False
            )
            total_drain += tick_drain
            total_dist += math.hypot(nx - x, ny - y)
            if nfz_hit:
                nfz_hits += 1
            if storm_hit:
                storm_hits += 1
            ticks += 1
            x, y = nx, ny

            if distance(x, y, gx, gy) <= max(1e-6, stop_radius):
                reached = True
                break

        if not reached:
            rem_dist = distance(x, y, gx, gy)
            total_drain += estimate_battery(
                drone_class,
                max(0.0, rem_dist - stop_radius),
                payload_weight=payload_weight,
                through_storm=True,
                through_nfz=False,
            )

        return total_drain, ticks, total_dist, nfz_hits, storm_hits, x, y, reached

    def _collect_hazards_for_leg(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        drone_class: str,
        start_tick: int,
        state: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Collect active/imminent NFZs and projected storms relevant to leg (sx,sy)->(gx,gy)."""
        map_size = float(state.get("map_size", 1000.0))
        approx_ticks = max(1, int(math.ceil(distance(sx, sy, gx, gy) / float(DRONE_SPECS[drone_class]["max_speed"]))))
        mid_offset = approx_ticks // 2
        wx_cur, wy_cur = self._wind_at_tick(start_tick, state)
        wx_mid, wy_mid = self._wind_at_tick(start_tick + mid_offset, state)
        wind_pad = min(12.0, WIND_DRIFT_FACTOR * max(math.hypot(wx_cur, wy_cur), math.hypot(wx_mid, wy_mid)))

        nfz_hazards: list[dict[str, Any]] = []
        for z in state.get("no_fly_zones", []):
            z_start = int(z.get("start_tick", 0))
            z_end = int(z.get("end_tick", 9999))
            if z_end >= start_tick and z_start <= start_tick + approx_ticks + 4:
                nfz_hazards.append(
                    {
                        "id": z.get("id", "NFZ"),
                        "x": float(z["x"]),
                        "y": float(z["y"]),
                        "radius": float(z["radius"]),
                        "clear_r": float(z["radius"]) + max(8.0, wind_pad + 5.0),
                        "kind": "NFZ",
                    }
                )

        storm_hazards: list[dict[str, Any]] = []
        for s in state.get("storms", []):
            sx0, sy0 = float(s["x"]), float(s["y"])
            rad0 = float(s["radius"])
            raw_mx = sx0 + mid_offset * (float(s.get("vx", 0.0)) + STORM_WIND_COUPLING * wx_mid)
            raw_my = sy0 + mid_offset * (float(s.get("vy", 0.0)) + STORM_WIND_COUPLING * wy_mid)
            mx = self._reflect_coord(raw_mx, map_size)
            my = self._reflect_coord(raw_my, map_size)
            rad_m = rad0
            if s.get("surge_status") in ("WARNING", "SURGE"):
                rad_m = max(rad_m, float(s.get("target_radius", rad_m)))
            storm_hazards.append(
                {
                    "id": s.get("id", "S"),
                    "x": mx,
                    "y": my,
                    "radius": rad_m,
                    "clear_r": rad_m + max(7.0, wind_pad + 3.0),
                    "kind": "STORM",
                }
            )

        return nfz_hazards, storm_hazards

    def _hazard_bypass_points(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        hz: dict[str, Any],
        map_size: float,
        wide_scale: float = 1.0,
    ) -> list[tuple[float, float]]:
        """Generate deterministic left/right bypass waypoints around circular hazard hz."""
        dx = gx - sx
        dy = gy - sy
        seg_len = math.hypot(dx, dy)
        if seg_len <= 1e-6:
            return []
        ux = dx / seg_len
        uy = dy / seg_len
        nx = -uy
        ny = ux
        cx, cy = hz["x"], hz["y"]
        cr = hz["clear_r"] * wide_scale
        margin = 6.0

        pts: list[tuple[float, float]] = []
        for sign in (1.0, -1.0):
            px = max(margin, min(map_size - margin, cx + sign * nx * cr))
            py = max(margin, min(map_size - margin, cy + sign * ny * cr))
            pts.append((px, py))

            fx = max(margin, min(map_size - margin, cx + sign * nx * (cr * 1.05) + ux * (cr * 0.4)))
            fy = max(margin, min(map_size - margin, cy + sign * ny * (cr * 1.05) + uy * (cr * 0.4)))
            pts.append((fx, fy))
        return pts

    def _generate_candidate_routes(
        self,
        sx: float,
        sy: float,
        gx: float,
        gy: float,
        nfz_hazards: list[dict[str, Any]],
        storm_hazards: list[dict[str, Any]],
        map_size: float,
    ) -> list[list[tuple[float, float]]]:
        """Generate direct + multi-hazard tangent bypass alternatives."""
        candidates: list[list[tuple[float, float]]] = [[(gx, gy)]]
        all_hazards = nfz_hazards + storm_hazards

        blocking_nfzs = [
            z for z in nfz_hazards if segment_intersects_circle(sx, sy, gx, gy, z["x"], z["y"], z["clear_r"])
        ]
        blocking_storms = [
            s for s in storm_hazards if segment_intersects_circle(sx, sy, gx, gy, s["x"], s["y"], s["clear_r"])
        ]
        blocking = blocking_nfzs + blocking_storms
        if not blocking:
            return candidates

        blocking.sort(key=lambda h: (0 if h["kind"] == "NFZ" else 1, distance(sx, sy, h["x"], h["y"]), h["id"]))
        primary = blocking[0]
        wp_pool = self._hazard_bypass_points(sx, sy, gx, gy, primary, map_size)
        if len(blocking) > 1:
            wp_pool.extend(self._hazard_bypass_points(sx, sy, gx, gy, primary, map_size, wide_scale=1.35)[:2])

        for idx_wp, wp in enumerate(wp_pool):
            candidates.append([wp, (gx, gy)])
            if idx_wp < 2:
                leg1_hit = next(
                    (
                        h
                        for h in all_hazards
                        if h["id"] != primary["id"]
                        and segment_intersects_circle(sx, sy, wp[0], wp[1], h["x"], h["y"], h["clear_r"])
                    ),
                    None,
                )
                leg2_hit = next(
                    (
                        h
                        for h in all_hazards
                        if h["id"] != primary["id"]
                        and segment_intersects_circle(wp[0], wp[1], gx, gy, h["x"], h["y"], h["clear_r"])
                    ),
                    None,
                )
                if leg1_hit is not None:
                    sub1 = self._hazard_bypass_points(sx, sy, wp[0], wp[1], leg1_hit, map_size)
                    for sw in sub1[:2]:
                        candidates.append([sw, wp, (gx, gy)])
                if leg2_hit is not None:
                    sub2 = self._hazard_bypass_points(wp[0], wp[1], gx, gy, leg2_hit, map_size)
                    if sub2:
                        candidates.append([wp, sub2[0], (gx, gy)])
                        if len(sub2) > 2:
                            candidates.append([wp, sub2[2], (gx, gy)])

        seen: set[tuple[tuple[float, float], ...]] = set()
        unique: list[list[tuple[float, float]]] = []
        for route in candidates:
            key = tuple((round(pt[0], 1), round(pt[1], 1)) for pt in route)
            if key not in seen:
                seen.add(key)
                unique.append(route)
        return unique[:8]

    def _plan_route(
        self,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
        drone_class: str,
        payload_weight: float,
        start_tick: int,
        state: dict[str, Any],
        stop_radius: float = 0.0,
        time_weight: float = 0.6,
        max_battery_budget: float | None = None,
        post_goal_rtb_drain: float = 0.0,
    ) -> tuple[list[tuple[float, float]], float, int, float, int, int, float, float]:
        """Plan optimal deterministic route (direct vs waypoint bypasses)."""
        if distance(start_x, start_y, goal_x, goal_y) <= max(1e-6, stop_radius):
            return [(goal_x, goal_y)], 0.0, 0, 0.0, 0, 0, float(start_x), float(start_y)

        map_size = float(state.get("map_size", 1000.0))
        storms_now = state.get("storms", [])
        active_nfzs_now = [
            z for z in state.get("no_fly_zones", []) if z.get("status", "ACTIVE") == "ACTIVE"
        ]

        nfz_hazards, storm_hazards = self._collect_hazards_for_leg(
            start_x, start_y, goal_x, goal_y, drone_class, start_tick, state
        )

        direct_hits_now = intersects_nfz(start_x, start_y, goal_x, goal_y, active_nfzs_now) or intersects_storm(
            start_x, start_y, goal_x, goal_y, storms_now
        )
        direct_hits_proj = any(
            segment_intersects_circle(start_x, start_y, goal_x, goal_y, h["x"], h["y"], h["clear_r"])
            for h in (nfz_hazards + storm_hazards)
        )

        if not direct_hits_now and not direct_hits_proj:
            candidates: list[list[tuple[float, float]]] = [[(goal_x, goal_y)]]
        else:
            candidates = self._generate_candidate_routes(
                start_x, start_y, goal_x, goal_y, nfz_hazards, storm_hazards, map_size
            )

        best_rank: tuple[Any, ...] | None = None
        best_res: tuple[list[tuple[float, float]], float, int, float, int, int, float, float] | None = None

        for route in candidates:
            drain, ticks, dist, nfz_hits, storm_hits, ex, ey, reached = self._simulate_waypoint_route(
                start_x, start_y, route, drone_class, payload_weight, start_tick, state, stop_radius=stop_radius
            )

            unsafe_bat = 0
            if max_battery_budget is not None:
                needed = drain + post_goal_rtb_drain + self._dynamic_margin(drain + post_goal_rtb_drain)
                if needed > max_battery_budget + 1e-6:
                    unsafe_bat = 1

            combined_cost = drain + time_weight * ticks + 0.005 * dist
            first_wp = route[0]
            rank = (
                nfz_hits,
                0 if reached else 1,
                unsafe_bat,
                round(combined_cost, 4),
                ticks,
                round(drain, 4),
                round(dist, 2),
                round(first_wp[0], 2),
                round(first_wp[1], 2),
            )
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_res = (route, drain, ticks, dist, nfz_hits, storm_hits, ex, ey)

        assert best_res is not None
        return best_res

    def _blackout_windows_for_hub(
        self,
        hub: dict[str, Any],
        state: dict[str, Any],
    ) -> list[tuple[int, int]]:
        """Return known blackout (start_tick, end_tick) windows for hub from state + initial config."""
        current_tick = int(state["tick"])
        hid = hub["id"]
        windows: list[tuple[int, int]] = []

        pstatus = hub.get("power_status", "ONLINE")
        b_end = hub.get("blackout_end")
        if pstatus == "OUTAGE" and b_end is not None:
            windows.append((current_tick, int(b_end)))
        elif pstatus == "WARNING" and hub.get("blackout_in") is not None and b_end is not None:
            windows.append((current_tick + int(hub["blackout_in"]), int(b_end)))

        for b in state.get("hub_blackouts", []):
            if b.get("hub_id") == hid:
                windows.append((int(b["start_tick"]), int(b["end_tick"])))

        for b in self.initial_blackouts:
            if b.get("hub_id") == hid and int(b["end_tick"]) >= current_tick:
                windows.append((int(b["start_tick"]), int(b["end_tick"])))

        return windows

    def _hub_powered_at(
        self,
        hub: dict[str, Any],
        check_tick: int,
        state: dict[str, Any],
    ) -> bool:
        """Return True if hub is expected to have power at check_tick."""
        for start_t, end_t in self._blackout_windows_for_hub(hub, state):
            if start_t <= check_tick <= end_t:
                return False
        return True

    def _hub_usable_charging_ticks(
        self,
        hub: dict[str, Any],
        arrival_tick: int,
        horizon_ticks: int,
        state: dict[str, Any],
    ) -> int:
        """Count how many ticks in [arrival_tick, arrival_tick + horizon_ticks) the hub is powered."""
        windows = self._blackout_windows_for_hub(hub, state)
        usable = 0
        for dt in range(horizon_ticks):
            t_chk = arrival_tick + dt
            if not any(st <= t_chk <= en for st, en in windows):
                usable += 1
        return usable

    def _min_hub_rtb_info(
        self,
        from_x: float,
        from_y: float,
        drone_class: str,
        payload_weight: float,
        start_tick: int,
        state: dict[str, Any],
        prefer_powered: bool = True,
        avoid_hazards: bool = False,
    ) -> tuple[float, int]:
        """Return (min_rtb_drain, rtb_eta_ticks) to reach a hub (with endgame relaxation)."""
        max_ticks = int(state.get("max_ticks", 240))
        if start_tick >= max_ticks:
            return 0.0, 0

        best_powered: tuple[float, int] | None = None
        best_any: tuple[float, int] | None = None

        hubs_sorted = sorted(
            state["hubs"],
            key=lambda h: (distance(from_x, from_y, h["x"], h["y"]), h["id"]),
        )
        for h in hubs_sorted:
            drain, eta, _, _ = self._fast_leg_sim(
                from_x,
                from_y,
                float(h["x"]),
                float(h["y"]),
                drone_class,
                payload_weight=payload_weight,
                start_tick=start_tick,
                state=state,
                stop_radius=HUB_DOCK_RADIUS,
                avoid_hazards=avoid_hazards,
            )
            if best_any is None or drain < best_any[0]:
                best_any = (drain, eta)
            if prefer_powered and self._hub_powered_at(h, start_tick + eta, state):
                if best_powered is None or drain < best_powered[0]:
                    best_powered = (drain, eta)

        if prefer_powered and best_powered is not None:
            return best_powered
        return best_any if best_any is not None else (0.0, 0)

    def _min_hub_rtb_drain(
        self,
        from_x: float,
        from_y: float,
        drone_class: str,
        payload_weight: float,
        start_tick: int,
        state: dict[str, Any],
        prefer_powered: bool = True,
        avoid_hazards: bool = False,
    ) -> float:
        """Minimum battery to reach a hub."""
        drain, _ = self._min_hub_rtb_info(
            from_x,
            from_y,
            drone_class,
            payload_weight,
            start_tick,
            state,
            prefer_powered=prefer_powered,
            avoid_hazards=avoid_hazards,
        )
        return drain

    def _can_survive_move(
        self,
        drone: dict[str, Any],
        aim_x: float,
        aim_y: float,
        state: dict[str, Any],
        extra_buffer: float = 3.0,
    ) -> bool:
        """1-tick lookahead invariant: ensure taking 1 step leaves enough battery for remaining sim or hub RTB."""
        tick = int(state["tick"])
        max_ticks = int(state.get("max_ticks", 240))
        bat = float(drone["battery"])
        dclass = drone["drone_class"]
        cur_w = float(drone.get("payload_weight", 0.0))

        step_drain, nx, ny, _, _, _, _ = self._simulate_one_move(
            float(drone["x"]), float(drone["y"]), aim_x, aim_y, dclass, cur_w, tick, state, use_wind_comp=False
        )
        if bat + 1e-6 < step_drain:
            return False

        rem_bat = bat - step_drain
        for h in state["hubs"]:
            if distance(nx, ny, h["x"], h["y"]) <= HUB_DOCK_RADIUS:
                return True

        rem_sim_ticks = max_ticks - 1 - tick
        if rem_sim_ticks <= 8:
            endgame_cap = max(0, rem_sim_ticks) * (
                float(DRONE_SPECS[dclass]["base_drain"])
                + DIST_DRAIN_COEFF * float(DRONE_SPECS[dclass]["max_speed"])
                + WEIGHT_DRAIN_COEFF * cur_w
            ) * 1.3 + 2.0
            if rem_bat >= endgame_cap:
                return True

        min_rtb = self._min_hub_rtb_drain(
            nx, ny, dclass, payload_weight=cur_w, start_tick=tick + 1, state=state, prefer_powered=False
        )
        return rem_bat >= min_rtb + extra_buffer

    def _next_aim_for_goal(
        self,
        drone: dict[str, Any],
        goal_x: float,
        goal_y: float,
        state: dict[str, Any],
        stop_radius: float = 0.0,
        time_weight: float = 0.6,
        post_goal_rtb_drain: float = 0.0,
    ) -> tuple[float, float, int]:
        """Plan hazard-aware waypoints and return (aim_x, aim_y, est_ticks) for this tick's MOVE."""
        tick = int(state["tick"])
        dx, dy = float(drone["x"]), float(drone["y"])
        dclass = drone["drone_class"]
        cur_w = float(drone.get("payload_weight", 0.0))

        waypoints, _, ticks, _, _, _, _, _ = self._plan_route(
            dx,
            dy,
            goal_x,
            goal_y,
            dclass,
            cur_w,
            tick,
            state,
            stop_radius=stop_radius,
            time_weight=time_weight,
            max_battery_budget=float(drone["battery"]),
            post_goal_rtb_drain=post_goal_rtb_drain,
        )

        max_speed = float(DRONE_SPECS[dclass]["max_speed"])
        wp_switch_r = max(18.0, max_speed * 0.65)
        tx, ty = waypoints[0]
        if len(waypoints) > 1 and distance(dx, dy, tx, ty) <= wp_switch_r:
            tx, ty = waypoints[1]

        _, _, _, _, _, aim_x, aim_y = self._simulate_one_move(
            dx, dy, tx, ty, dclass, cur_w, tick, state, use_wind_comp=True
        )
        return aim_x, aim_y, ticks

    def _dynamic_margin(self, mission_drain: float) -> float:
        """Configurable safety margin scaling modestly with route energy."""
        return self.safety_margin + self.margin_pct * mission_drain

    def _estimate_route_battery(
        self,
        drone: dict[str, Any],
        hub: dict[str, Any],
        order: dict[str, Any],
        state: dict[str, Any],
        leg2_cache: dict[tuple[Any, ...], tuple[float, int, float, float]] | None = None,
        rtb_cache: dict[tuple[Any, ...], tuple[float, int]] | None = None,
    ) -> tuple[float, float, int, int]:
        """Compute (mission_drain, total_required_with_rtb_and_margin, sim_total_ticks, rtb_ticks)."""
        tick = int(state["tick"])
        max_ticks = int(state.get("max_ticks", 240))
        dclass = drone["drone_class"]
        cur_w = float(drone.get("payload_weight", 0.0))
        ord_w = float(order["weight"])

        d_pickup, t_pickup, px, py = self._fast_leg_sim(
            float(drone["x"]),
            float(drone["y"]),
            float(hub["x"]),
            float(hub["y"]),
            dclass,
            payload_weight=cur_w,
            start_tick=tick,
            state=state,
            stop_radius=HUB_DOCK_RADIUS,
            avoid_hazards=True,
        )

        load_end_tick = tick + t_pickup + 1
        l2_key = (hub["id"], order["id"], dclass, round(cur_w + ord_w, 2), load_end_tick)
        if leg2_cache is not None and l2_key in leg2_cache:
            d_drop, t_drop, ex, ey = leg2_cache[l2_key]
        else:
            sx = float(hub["x"]) if t_pickup == 0 else px
            sy = float(hub["y"]) if t_pickup == 0 else py
            if distance(drone["x"], drone["y"], hub["x"], hub["y"]) <= HUB_DOCK_RADIUS:
                sx, sy = float(drone["x"]), float(drone["y"])
            d_drop, t_drop, ex, ey = self._fast_leg_sim(
                sx,
                sy,
                float(order["x"]),
                float(order["y"]),
                dclass,
                payload_weight=cur_w + ord_w,
                start_tick=load_end_tick,
                state=state,
                stop_radius=DELIVERY_RADIUS,
                avoid_hazards=True,
            )
            if leg2_cache is not None and t_pickup > 0:
                leg2_cache[l2_key] = (d_drop, t_drop, ex, ey)

        drop_tick = load_end_tick + t_drop
        d_deliver = self._deliver_drain(ex, ey, drop_tick, state)

        if drop_tick + 1 >= max_ticks - 8:
            rem_t = max(0, max_ticks - 1 - drop_tick)
            d_rtb = rem_t * (float(DRONE_SPECS[dclass]["base_drain"]) + 0.5)
            rtb_ticks = rem_t
        else:
            rtb_key = (order["id"], dclass, drop_tick + 1)
            if rtb_cache is not None and rtb_key in rtb_cache:
                d_rtb, rtb_ticks = rtb_cache[rtb_key]
            else:
                d_rtb, rtb_ticks = self._min_hub_rtb_info(
                    ex,
                    ey,
                    dclass,
                    payload_weight=0.0,
                    start_tick=drop_tick + 1,
                    state=state,
                    prefer_powered=True,
                    avoid_hazards=True,
                )
                if rtb_cache is not None:
                    rtb_cache[rtb_key] = (d_rtb, rtb_ticks)

        mission_drain = d_pickup + d_drop + d_deliver
        total_with_rtb = mission_drain + d_rtb
        required = total_with_rtb + self._dynamic_margin(total_with_rtb)
        total_ticks = t_pickup + 1 + t_drop + 1
        return mission_drain, required, total_ticks, rtb_ticks

    def _select_charging_hub(
        self,
        drone: dict[str, Any],
        state: dict[str, Any],
        planned_chargers: dict[str, int],
        allow_outage_fallback: bool = True,
    ) -> tuple[dict[str, Any], float, int] | None:
        """Pick the best reachable powered hub anticipating blackout windows and pad contention."""
        tick = int(state["tick"])
        storms = state.get("storms", [])
        active_nfzs = [
            z for z in state.get("no_fly_zones", []) if z.get("status", "ACTIVE") == "ACTIVE"
        ]
        bat = float(drone["battery"])
        max_bat = float(drone["max_battery"])
        dclass = drone["drone_class"]
        cur_w = float(drone.get("payload_weight", 0.0))

        official_powered_ids = {
            h["id"]
            for h in reachable_hubs(
                drone, state["hubs"], storms=storms, safety_margin=0.0, no_fly_zones=active_nfzs, require_power=True
            )
        }

        powered_safe: list[tuple[tuple[int, int, float, int, float, str], dict[str, Any], float, int]] = []
        any_survivable: list[tuple[tuple[int, float, int, str], dict[str, Any], float, int]] = []
        all_hubs: list[tuple[tuple[float, int, str], dict[str, Any], float, int]] = []

        for h in state["hubs"]:
            at_this_hub = distance(drone["x"], drone["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS
            if at_this_hub:
                eff_drain, eta = 0.0, 0
            else:
                eff_drain, eta, _, _ = self._fast_leg_sim(
                    float(drone["x"]),
                    float(drone["y"]),
                    float(h["x"]),
                    float(h["y"]),
                    dclass,
                    payload_weight=cur_w,
                    start_tick=tick,
                    state=state,
                    stop_radius=HUB_DOCK_RADIUS,
                    avoid_hazards=True,
                )

            all_hubs.append(((eff_drain, eta, h["id"]), h, eff_drain, eta))
            arrival_tick = tick + eta
            bat_on_arrival = max(0.0, bat - eff_drain)
            ticks_needed = max(1, int(math.ceil(max(0.0, 0.85 * max_bat - bat_on_arrival) / CHARGE_RATE_PER_TICK)))
            usable_ticks = self._hub_usable_charging_ticks(h, arrival_tick, max(3, min(8, ticks_needed)), state)
            powered_on_arrival = self._hub_powered_at(h, arrival_tick, state) and usable_ticks >= 2

            if bat + 1e-6 >= eff_drain:
                outage_pen = 0 if powered_on_arrival else 1
                any_survivable.append(((outage_pen, eff_drain, eta, h["id"]), h, eff_drain, eta))

            req_bat = 0.0 if at_this_hub else (eff_drain + self._dynamic_margin(eff_drain))
            if bat < req_bat or not powered_on_arrival:
                continue

            warn_penalty = 0 if usable_ticks >= min(6, ticks_needed) else 1

            total_pads = max(1, int(h.get("charge_pads", 1)))
            used_est = max(int(h.get("occupied_pads", 0)), planned_chargers.get(h["id"], 0))
            free_pads = max(0, total_pads - used_est)
            pad_full_tier = 0 if free_pads > 0 else 1
            pad_wait_pen = 0.0 if free_pads > 0 else 8.0 * (used_est - total_pads + 1) / total_pads

            off_pen = 0 if (h["id"] in official_powered_ids or at_this_hub) else 1
            score_key = (warn_penalty + off_pen, pad_full_tier, pad_wait_pen, eta, eff_drain, h["id"])
            powered_safe.append((score_key, h, eff_drain, eta))

        if powered_safe:
            powered_safe.sort(key=lambda item: item[0])
            _, hub, drain, eta = powered_safe[0]
            return hub, drain, eta

        if allow_outage_fallback:
            if any_survivable:
                any_survivable.sort(key=lambda item: item[0])
                _, hub, drain, eta = any_survivable[0]
                return hub, drain, eta
            if all_hubs:
                all_hubs.sort(key=lambda item: item[0])
                _, hub, drain, eta = all_hubs[0]
                return hub, drain, eta

        return None

    def _order_freshness_at(self, order: dict[str, Any], load_tick: int, delivery_tick: int) -> float:
        """Authoritative perishable freshness computation matching skyfleet.scoring."""
        if not order.get("perishable", False):
            return 1.0
        decay_rate = float(order.get("decay_rate", 0.0))
        if decay_rate <= 0.0:
            return 1.0
        transit_ticks = max(0, delivery_tick - load_tick)
        return max(PERISHABLE_MIN_FRESHNESS, min(1.0, 1.0 - decay_rate * transit_ticks))

    def _score_value_formula(
        self,
        order: dict[str, Any],
        drone_class: str,
        load_tick: int,
        est_delivery_tick: int,
        est_ticks: int,
        rtb_ticks: int,
        mission_drain: float,
        dist_hub_to_drop: float,
    ) -> float:
        """Priority-Weighted Shortest Job First (WSJF) + deadline aging & perishable/efficiency scoring."""
        freshness = self._order_freshness_at(order, load_tick, est_delivery_tick)
        priority = order["priority"]
        pw = PRIORITY_WEIGHT.get(priority, 1.0)
        fresh_val = float(order["base_reward"]) * pw * freshness

        deadline_tick = int(order["deadline_tick"])
        expire_tick = int(order["expire_tick"])
        spawn_tick = int(order.get("spawn_tick", 0))
        slack = deadline_tick - est_delivery_tick
        expiry_slack = expire_tick - est_delivery_tick
        ontime = slack >= 0

        if ontime:
            span = max(1, deadline_tick - spawn_tick)
            slack_frac = max(0.0, min(1.0, slack / span))
            early_factor = 0.133 * slack_frac if priority in ("CRITICAL", "URGENT") else 0.0
            expected_value = fresh_val * (1.556 + early_factor)
            # Priority-aware deadline aging: prevents high-priority starvation while prioritizing short jobs
            tightness = 1.0 - min(slack, 10) / 10.0
            if priority == "CRITICAL":
                urgency_mult = 1.0 + 0.45 * tightness
            elif priority == "URGENT":
                urgency_mult = 1.0 + 0.30 * tightness
            else:
                urgency_mult = 1.0 + 0.18 * tightness
        else:
            expected_value = 0.5 * fresh_val
            urgency_mult = 0.85

        perishable_mult = 1.0
        if order.get("perishable", False):
            if order.get("first_loaded_tick") is not None:
                perishable_mult *= 1.25
            if expiry_slack <= 8 and ontime:
                perishable_mult *= 1.15
            elif ontime:
                perishable_mult *= 1.08

            w = float(order["weight"])
            if drone_class == "SCOUT" and w <= 4.0:
                perishable_mult *= 1.10
            elif drone_class == "HEAVY" and w <= 4.0 and dist_hub_to_drop > 250.0:
                perishable_mult *= 0.85

        # WSJF denominator: full job turnaround (outbound + half RTB reposition) with mild super-linear SJF bias
        cycle_ticks = max(1.0, float(est_ticks) + 0.5 * float(rtb_ticks))
        sjf_denom = cycle_ticks ** 1.12
        sjf_quick_bonus = 1.0 + (0.20 / (1.0 + 0.12 * float(est_ticks)))
        energy_factor = 1.0 / (1.0 + 0.015 * mission_drain)
        return (expected_value / sjf_denom) * sjf_quick_bonus * urgency_mult * perishable_mult * energy_factor

    def order_score(
        self,
        drone: dict[str, Any],
        order: dict[str, Any],
        hub: dict[str, Any],
        state: dict[str, Any],
        leg2_cache: dict[tuple[Any, ...], tuple[float, int, float, float]] | None = None,
        rtb_cache: dict[tuple[Any, ...], tuple[float, int]] | None = None,
    ) -> float | None:
        """Score an AVAILABLE order using Priority-Weighted SJF + exact route feasibility."""
        if order.get("status") != "AVAILABLE":
            return None
        if order.get("assigned_drone") is not None:
            return None

        weight = float(order["weight"])
        max_payload = float(drone["max_payload"])
        cur_payload = float(drone.get("payload_weight", 0.0))
        if weight > max_payload + 1e-6 or cur_payload + weight > max_payload + 1e-6:
            return None

        tick = int(state["tick"])
        max_ticks = int(state.get("max_ticks", 240))
        wind = state.get("wind")
        storms = state.get("storms", [])
        active_nfzs = [
            z for z in state.get("no_fly_zones", []) if z.get("status", "ACTIVE") == "ACTIVE"
        ]

        dist_to_hub = distance(drone["x"], drone["y"], hub["x"], hub["y"])
        at_target_hub = dist_to_hub <= HUB_DOCK_RADIUS
        official_leg1 = (
            0
            if at_target_hub
            else eta_ticks(drone, hub["x"], hub["y"], wind=wind, storms=storms, no_fly_zones=active_nfzs)
        )
        hub_drone = {
            "drone_class": drone["drone_class"],
            "max_speed": drone["max_speed"],
            "x": hub["x"],
            "y": hub["y"],
        }
        dist_hub_to_drop = distance(hub["x"], hub["y"], order["x"], order["y"])
        official_leg2 = (
            0
            if dist_hub_to_drop <= DELIVERY_RADIUS
            else eta_ticks(hub_drone, order["x"], order["y"], wind=wind, storms=storms, no_fly_zones=active_nfzs)
        )
        official_eta = official_leg1 + 1 + official_leg2 + 1
        expire_tick = int(order["expire_tick"])
        if tick + official_eta > expire_tick or tick + official_eta >= max_ticks:
            return None

        mission_drain, required_bat, sim_ticks, rtb_ticks = self._estimate_route_battery(
            drone, hub, order, state, leg2_cache=leg2_cache, rtb_cache=rtb_cache
        )
        est_ticks = max(official_eta, sim_ticks)
        est_delivery_tick = tick + est_ticks
        if est_delivery_tick > expire_tick or est_delivery_tick >= max_ticks:
            return None

        if not at_target_hub and float(drone["battery"]) < required_bat:
            return None

        if required_bat > float(drone["max_battery"]) + 1e-6:
            return None

        first_loaded = order.get("first_loaded_tick")
        load_tick = int(first_loaded) if first_loaded is not None else (tick + official_leg1)
        return self._score_value_formula(
            order,
            drone["drone_class"],
            load_tick,
            est_delivery_tick,
            est_ticks,
            rtb_ticks,
            mission_drain,
            dist_hub_to_drop,
        )

    def _evaluate_emergency_relay(
        self,
        feeder: dict[str, Any],
        order: dict[str, Any],
        origin_hub: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[float, dict[str, Any], float] | None:
        """Emergency-only relay: triggers ONLY if no live drone in fleet can deliver order directly."""
        if not self.ENABLE_EMERGENCY_RELAY:
            return None
        if order["id"] in self.relayed_done or order.get("first_loaded_tick") is not None:
            return None
        if order.get("status") != "AVAILABLE" or order.get("assigned_drone") is not None:
            return None

        weight = float(order["weight"])
        if weight > float(feeder["max_payload"]) + 1e-6:
            return None

        for cand in state["drones"]:
            if cand["crashed"] or weight > float(cand["max_payload"]) + 1e-6:
                continue
            virtual_cand = {**cand, "x": origin_hub["x"], "y": origin_hub["y"], "payload_weight": 0.0}
            _, req_dir, _, _ = self._estimate_route_battery(virtual_cand, origin_hub, order, state)
            if req_dir <= float(cand["max_battery"]) + 1e-6:
                return None

        tick = int(state["tick"])
        max_ticks = int(state.get("max_ticks", 240))
        expire_tick = int(order["expire_tick"])
        fclass = feeder["drone_class"]
        cur_w = float(feeder.get("payload_weight", 0.0))
        direct_dist = distance(origin_hub["x"], origin_hub["y"], order["x"], order["y"])

        best_choice: tuple[float, dict[str, Any], float] | None = None
        for rhub in sorted(state["hubs"], key=lambda h: h["id"]):
            if rhub["id"] == origin_hub["id"]:
                continue
            d_orig_relay = distance(origin_hub["x"], origin_hub["y"], rhub["x"], rhub["y"])
            d_relay_drop = distance(rhub["x"], rhub["y"], order["x"], order["y"])
            if d_orig_relay + d_relay_drop > direct_dist * 1.25:
                continue

            finisher = next(
                (
                    d
                    for d in state["drones"]
                    if not d["crashed"]
                    and d["id"] != feeder["id"]
                    and weight <= float(d["max_payload"]) + 1e-6
                ),
                None,
            )
            if finisher is None:
                continue

            load_tick = tick + 1
            d_feed, t_feed, rx, ry = self._fast_leg_sim(
                float(origin_hub["x"]),
                float(origin_hub["y"]),
                float(rhub["x"]),
                float(rhub["y"]),
                fclass,
                payload_weight=cur_w + weight,
                start_tick=load_tick,
                state=state,
                stop_radius=HUB_DOCK_RADIUS,
                avoid_hazards=True,
            )
            arrival_relay_tick = load_tick + t_feed
            d_feed_rtb = self._min_hub_rtb_drain(
                rx, ry, fclass, payload_weight=0.0, start_tick=arrival_relay_tick + 1, state=state, prefer_powered=True, avoid_hazards=True
            )
            req_feeder_bat = d_feed + d_feed_rtb + self._dynamic_margin(d_feed + d_feed_rtb)
            if req_feeder_bat > float(feeder["max_battery"]) + 1e-6:
                continue

            d_fin, t_fin, fx, fy = self._fast_leg_sim(
                rx, ry, float(order["x"]), float(order["y"]), finisher["drone_class"], weight, arrival_relay_tick + 1, state, stop_radius=DELIVERY_RADIUS, avoid_hazards=True
            )
            drop_tick = arrival_relay_tick + 1 + t_fin
            if drop_tick >= max_ticks or drop_tick > expire_tick:
                continue
            d_fin_deliv = self._deliver_drain(fx, fy, drop_tick, state)
            d_fin_rtb, fin_rtb_ticks = self._min_hub_rtb_info(
                fx, fy, finisher["drone_class"], payload_weight=0.0, start_tick=drop_tick + 1, state=state, prefer_powered=True, avoid_hazards=True
            )
            if d_fin + d_fin_deliv + d_fin_rtb + self._dynamic_margin(d_fin + d_fin_rtb) > float(finisher["max_battery"]) + 1e-6:
                continue

            sc = self._score_value_formula(
                order, finisher["drone_class"], load_tick, drop_tick + 1, (drop_tick - tick) + 1, fin_rtb_ticks, d_feed + d_fin, d_relay_drop
            )
            if best_choice is None or sc > best_choice[0]:
                best_choice = (sc, rhub, req_feeder_bat)

        return best_choice

    def _select_load_batch(
        self,
        drone: dict[str, Any],
        hub: dict[str, Any],
        anchor: dict[str, Any],
        unclaimed_local: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], float]:
        """Greedily batch up to 2 unclaimed co-located orders onto RUNNER/HEAVY in SJF stop order."""
        tick = int(state["tick"])
        max_ticks = int(state.get("max_ticks", 240))
        dclass = drone["drone_class"]
        bat = float(drone["battery"])
        max_payload = float(drone["max_payload"])
        cur_w = float(drone.get("payload_weight", 0.0))

        anchor_perish_fast = bool(anchor.get("perishable")) and float(anchor.get("decay_rate", 0.0)) >= 0.024

        batch = [anchor]
        rem_cap = max_payload - cur_w - float(anchor["weight"])
        if dclass == "SCOUT" or rem_cap < 1.0:
            _, req_bat, _, _ = self._estimate_route_battery(drone, hub, anchor, state)
            return batch, req_bat

        candidates = [
            o
            for o in unclaimed_local
            if o["id"] != anchor["id"]
            and float(o["weight"]) <= rem_cap + 1e-6
            and distance(anchor["x"], anchor["y"], o["x"], o["y"]) <= 270.0
            and not (anchor_perish_fast and distance(anchor["x"], anchor["y"], o["x"], o["y"]) > 110.0)
        ]
        candidates.sort(
            key=lambda o: (
                distance(anchor["x"], anchor["y"], o["x"], o["y"]),
                -PRIORITY_WEIGHT.get(o["priority"], 1.0),
                int(o["deadline_tick"]),
                o["id"],
            )
        )

        for cand in candidates[:6]:
            if len(batch) >= 3:
                break
            if float(cand["weight"]) > rem_cap + 1e-6:
                continue

            trial = batch + [cand]
            ordered_stops: list[dict[str, Any]] = []
            pool_copy = list(trial)
            cx, cy = float(drone["x"]), float(drone["y"])
            while pool_copy:
                nxt = min(
                    pool_copy,
                    key=lambda o: (
                        distance(cx, cy, o["x"], o["y"]) - (35.0 if o["priority"] == "CRITICAL" else 0.0),
                        int(o["deadline_tick"]),
                        o["id"],
                    ),
                )
                ordered_stops.append(nxt)
                pool_copy.remove(nxt)
                cx, cy = float(nxt["x"]), float(nxt["y"])

            sim_t = tick + 1
            total_w = cur_w + sum(float(o["weight"]) for o in ordered_stops)
            px, py = float(drone["x"]), float(drone["y"])
            total_drain = 0.0
            feasible = True

            for o in ordered_stops:
                d_leg, t_leg, ex, ey = self._fast_leg_sim(
                    px,
                    py,
                    float(o["x"]),
                    float(o["y"]),
                    dclass,
                    payload_weight=total_w,
                    start_tick=sim_t,
                    state=state,
                    stop_radius=DELIVERY_RADIUS,
                    avoid_hazards=True,
                )
                drop_tick = sim_t + t_leg
                if drop_tick > int(o["expire_tick"]) or drop_tick >= max_ticks:
                    feasible = False
                    break
                if o["priority"] in ("CRITICAL", "URGENT") and drop_tick > int(o["deadline_tick"]):
                    feasible = False
                    break
                if o.get("perishable") and (drop_tick - tick) * float(o.get("decay_rate", 0.0)) > 0.45:
                    feasible = False
                    break

                d_deliv = self._deliver_drain(ex, ey, drop_tick, state)
                total_drain += d_leg + d_deliv
                total_w = max(0.0, total_w - float(o["weight"]))
                px, py = ex, ey
                sim_t = drop_tick + 1

            if not feasible:
                continue

            if sim_t >= max_ticks - 8:
                d_rtb = max(0, max_ticks - 1 - sim_t) * (float(DRONE_SPECS[dclass]["base_drain"]) + 0.5)
            else:
                d_rtb = self._min_hub_rtb_drain(
                    px, py, dclass, payload_weight=0.0, start_tick=sim_t, state=state, prefer_powered=True, avoid_hazards=True
                )

            req_bat = total_drain + d_rtb + self._dynamic_margin(total_drain + d_rtb)
            if bat >= req_bat:
                batch = ordered_stops
                rem_cap -= float(cand["weight"])

        if len(batch) == 1:
            _, req_bat, _, _ = self._estimate_route_battery(drone, hub, batch[0], state)
            return batch, req_bat

        sim_t = tick + 1
        total_w = cur_w + sum(float(o["weight"]) for o in batch)
        px, py = float(drone["x"]), float(drone["y"])
        total_drain = 0.0
        for o in batch:
            d_leg, t_leg, ex, ey = self._fast_leg_sim(
                px, py, float(o["x"]), float(o["y"]), dclass, total_w, sim_t, state, stop_radius=DELIVERY_RADIUS, avoid_hazards=True
            )
            drop_tick = sim_t + t_leg
            total_drain += d_leg + self._deliver_drain(ex, ey, drop_tick, state)
            total_w = max(0.0, total_w - float(o["weight"]))
            px, py = ex, ey
            sim_t = drop_tick + 1
        if sim_t >= max_ticks - 8:
            d_rtb = max(0, max_ticks - 1 - sim_t) * (float(DRONE_SPECS[dclass]["base_drain"]) + 0.5)
        else:
            d_rtb = self._min_hub_rtb_drain(
                px, py, dclass, payload_weight=0.0, start_tick=sim_t, state=state, prefer_powered=True, avoid_hazards=True
            )
        return batch, total_drain + d_rtb + self._dynamic_margin(total_drain + d_rtb)

    def _cargo_route_eval(
        self,
        drone: dict[str, Any],
        ordered_cargo: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> tuple[float, float, int]:
        """Simulate exact remaining battery and ETA across all carried cargo stops + RTB."""
        tick = int(state["tick"])
        max_ticks = int(state.get("max_ticks", 240))
        dclass = drone["drone_class"]
        px, py = float(drone["x"]), float(drone["y"])
        total_w = float(drone.get("payload_weight", 0.0))
        sim_t = tick
        total_drain = 0.0
        first_drop_tick = tick

        for idx, o in enumerate(ordered_cargo):
            d_leg, t_leg, ex, ey = self._fast_leg_sim(
                px,
                py,
                float(o["x"]),
                float(o["y"]),
                dclass,
                payload_weight=total_w,
                start_tick=sim_t,
                state=state,
                stop_radius=DELIVERY_RADIUS,
                avoid_hazards=True,
            )
            drop_tick = sim_t + t_leg
            if idx == 0:
                first_drop_tick = drop_tick
            total_drain += d_leg + self._deliver_drain(ex, ey, drop_tick, state)
            total_w = max(0.0, total_w - float(o["weight"]))
            px, py = ex, ey
            sim_t = drop_tick + 1

        if sim_t >= max_ticks - 8:
            d_rtb = max(0, max_ticks - 1 - sim_t) * (float(DRONE_SPECS[dclass]["base_drain"]) + 0.5)
        else:
            d_rtb = self._min_hub_rtb_drain(
                px, py, dclass, payload_weight=0.0, start_tick=sim_t, state=state, prefer_powered=False, avoid_hazards=True
            )
        return total_drain, d_rtb, first_drop_tick

    def _order_carried_cargo(
        self,
        drone: dict[str, Any],
        orders_by_id: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Order carried cargo stops by SJF proximity + priority/expiry protection."""
        carried = [orders_by_id[oid] for oid in drone.get("cargo", []) if oid in orders_by_id]
        if len(carried) <= 1:
            return carried
        ordered: list[dict[str, Any]] = []
        pool = list(carried)
        cx, cy = float(drone["x"]), float(drone["y"])
        while pool:
            nxt = min(
                pool,
                key=lambda o: (
                    0 if distance(cx, cy, o["x"], o["y"]) <= DELIVERY_RADIUS else 1,
                    distance(cx, cy, o["x"], o["y"]) - (35.0 if o.get("perishable") else 0.0),
                    int(o["expire_tick"]),
                    int(o["deadline_tick"]),
                    o["id"],
                ),
            )
            ordered.append(nxt)
            pool.remove(nxt)
            cx, cy = float(nxt["x"]), float(nxt["y"])
        return ordered

    def _recon_scan_target(
        self,
        drone: dict[str, Any],
        rz: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[float, float]:
        """Compute closest safe perimeter point within official drone['sensor_radius'] of rz center."""
        map_size = float(state.get("map_size", 1000.0))
        rx, ry = float(rz["x"]), float(rz["y"])
        dx, dy = float(drone["x"]), float(drone["y"])
        sensor_r = float(drone.get("sensor_radius", DRONE_SPECS[drone["drone_class"]]["sensor_radius"]))
        eff_scan_r = max(5.0, sensor_r - 14.0)
        dist_center = distance(dx, dy, rx, ry)
        if dist_center <= eff_scan_r:
            return dx, dy
        ux = (dx - rx) / dist_center
        uy = (dy - ry) / dist_center
        tx = max(5.0, min(map_size - 5.0, rx + ux * eff_scan_r))
        ty = max(5.0, min(map_size - 5.0, ry + uy * eff_scan_r))
        return tx, ty

    def _recon_opportunity_score(
        self,
        drone: dict[str, Any],
        rz: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[float, float, int, float, float] | None:
        """Evaluate recon opportunity: (score, required_battery, eta, target_x, target_y) or None."""
        tick = int(state["tick"])
        max_ticks = int(state.get("max_ticks", 240))
        if rz.get("scanned", False):
            return None
        if not (int(rz.get("active_tick", 0)) <= tick <= int(rz.get("expire_tick", 9999))):
            return None

        tx, ty = self._recon_scan_target(drone, rz, state)
        dclass = drone["drone_class"]
        cur_w = float(drone.get("payload_weight", 0.0))
        scan_drain, eta, ex, ey = self._fast_leg_sim(
            float(drone["x"]),
            float(drone["y"]),
            tx,
            ty,
            dclass,
            payload_weight=cur_w,
            start_tick=tick,
            state=state,
            stop_radius=12.0,
            avoid_hazards=True,
        )
        scan_tick = tick + eta
        if scan_tick > int(rz["expire_tick"]) or scan_tick >= max_ticks - 12:
            return None

        rtb_drain = self._min_hub_rtb_drain(
            ex, ey, dclass, payload_weight=cur_w, start_tick=scan_tick, state=state, prefer_powered=True, avoid_hazards=True
        )
        required_bat = scan_drain + rtb_drain + self._dynamic_margin(scan_drain + rtb_drain)
        if required_bat > float(drone["max_battery"]) + 1e-6:
            return None

        hidden_cnt = max(1, int(rz.get("hidden_order_count", 4)))
        expected_unlock_val = hidden_cnt * 240.0
        class_mult = 1.35 if dclass == "SCOUT" else 0.70
        time_denom = max(4.0, float(eta * 2 + 4))
        energy_factor = 1.0 / (1.0 + 0.012 * scan_drain)
        score = (expected_unlock_val / time_denom) * class_mult * energy_factor
        return score, required_bat, eta, tx, ty

    def _plan_recon_assignments(
        self,
        state: dict[str, Any],
        available: list[dict[str, Any]],
        hubs_by_id: dict[str, dict[str, Any]],
        eligible_drones: list[dict[str, Any]],
        leg2_cache: dict[tuple[Any, ...], tuple[float, int, float, float]],
        rtb_cache: dict[tuple[Any, ...], tuple[float, int]],
    ) -> dict[str, tuple[dict[str, Any], float, float, float]]:
        """Assign suitable empty drones (SCOUT preferred) to unscanned active recon zones."""
        tick = int(state["tick"])
        active_recons = [
            rz
            for rz in state.get("recon_zones", [])
            if not rz.get("scanned", False)
            and int(rz.get("active_tick", 0)) <= tick <= int(rz.get("expire_tick", 9999))
        ]
        active_ids = {rz["id"] for rz in active_recons}
        for zid, meta in self.initial_recon_zones.items():
            if tick >= int(meta.get("active_tick", 0)) and zid not in active_ids:
                self.scanned_recon_ids.add(zid)

        if not active_recons:
            return {}

        live_scouts = [d for d in eligible_drones if d["drone_class"] == "SCOUT"]
        eligible_classes = {"SCOUT"} if live_scouts else {"RUNNER"}

        candidates: list[tuple[tuple[float, int, str, str], dict[str, Any], dict[str, Any], float, float, float]] = []
        for drone in eligible_drones:
            if drone["drone_class"] not in eligible_classes:
                continue

            best_urgent_score = 0.0
            for o in available:
                if o["priority"] == "STANDARD":
                    continue
                hub = hubs_by_id.get(o["hub_id"]) or self.hubs.get(o["hub_id"])
                if hub is None:
                    continue
                sc = self.order_score(drone, o, hub, state, leg2_cache=leg2_cache, rtb_cache=rtb_cache)
                if sc is not None and sc > best_urgent_score:
                    best_urgent_score = sc

            here = nearest_hub(drone["x"], drone["y"], state["hubs"])
            at_hub = distance(drone["x"], drone["y"], here["x"], here["y"]) <= HUB_DOCK_RADIUS

            for rz in active_recons:
                res = self._recon_opportunity_score(drone, rz, state)
                if res is None:
                    continue
                r_score, req_bat, eta, tx, ty = res
                if best_urgent_score > r_score * 1.15:
                    continue
                if not at_hub and float(drone["battery"]) < req_bat:
                    continue
                rank = (-r_score, eta, drone["id"], rz["id"])
                candidates.append((rank, drone, rz, req_bat, tx, ty))

        candidates.sort(key=lambda item: item[0])
        assignments: dict[str, tuple[dict[str, Any], float, float, float]] = {}
        assigned_zones: set[str] = set()
        for _, drone, rz, req_bat, tx, ty in candidates:
            if drone["id"] in assignments or rz["id"] in assigned_zones:
                continue
            assignments[drone["id"]] = (rz, req_bat, tx, ty)
            assigned_zones.add(rz["id"])
        return assignments

    def decide(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        self._tick_env_cache.clear()
        tick = int(state["tick"])
        orders = {o["id"]: o for o in state["orders"]}
        for oid in list(self.relay_cargo_dest.keys()):
            o_cur = orders.get(oid)
            if o_cur is None or o_cur.get("status") != "LOADED":
                self.relay_cargo_dest.pop(oid, None)

        available = [
            o
            for o in state["orders"]
            if o.get("status") == "AVAILABLE" and o.get("assigned_drone") is None
        ]
        hubs_by_id = {h["id"]: h for h in state["hubs"]}
        drones_by_id = {d["id"]: d for d in state["drones"]}

        actions_by_drone: dict[str, dict[str, Any]] = {}
        claimed: set[str] = set()
        planned_chargers: dict[str, int] = {}
        just_unloaded_at_hub: dict[str, list[dict[str, Any]]] = {}
        leg2_cache: dict[tuple[Any, ...], tuple[float, int, float, float]] = {}
        rtb_cache: dict[tuple[Any, ...], tuple[float, int]] = {}

        # Phase A: Cargo deliveries & airborne low-battery RTBs
        for drone in state["drones"]:
            if drone["crashed"]:
                continue
            did = drone["id"]
            dx, dy = float(drone["x"]), float(drone["y"])
            bat = float(drone["battery"])
            here = nearest_hub(dx, dy, state["hubs"])
            at_hub = distance(dx, dy, here["x"], here["y"]) <= HUB_DOCK_RADIUS

            if drone["cargo"]:
                ordered_cargo = self._order_carried_cargo(drone, orders)
                if ordered_cargo:
                    target = ordered_cargo[0]
                    relay_hid = self.relay_cargo_dest.get(target["id"])
                    if relay_hid and relay_hid in hubs_by_id:
                        rhub = hubs_by_id[relay_hid]
                        if distance(dx, dy, rhub["x"], rhub["y"]) <= HUB_DOCK_RADIUS:
                            self.relay_cargo_dest.pop(target["id"], None)
                            self.relayed_done.add(target["id"])
                            just_unloaded_at_hub.setdefault(rhub["id"], []).append(
                                {**target, "hub_id": rhub["id"], "status": "AVAILABLE", "assigned_drone": None}
                            )
                            actions_by_drone[did] = {
                                "type": "UNLOAD",
                                "drone_id": did,
                                "hub_id": rhub["id"],
                                "order_ids": [target["id"]],
                                "debug_label": f"unload_{rhub['id']}",
                            }
                            continue
                        aim_x, aim_y, _ = self._next_aim_for_goal(
                            drone, float(rhub["x"]), float(rhub["y"]), state, stop_radius=HUB_DOCK_RADIUS, time_weight=0.9
                        )
                        if self._can_survive_move(drone, aim_x, aim_y, state):
                            actions_by_drone[did] = {
                                "type": "MOVE",
                                "drone_id": did,
                                "x": aim_x,
                                "y": aim_y,
                                "debug_label": f"relay_{rhub['id']}",
                            }
                            continue
                        self.relay_cargo_dest.pop(target["id"], None)

                    cargo_drain, rtb_after_all, first_drop_tick = self._cargo_route_eval(
                        drone, ordered_cargo, state
                    )

                    if distance(dx, dy, target["x"], target["y"]) <= DELIVERY_RADIUS:
                        if bat >= cargo_drain + rtb_after_all + 1.0:
                            actions_by_drone[did] = {
                                "type": "DELIVER",
                                "drone_id": did,
                                "order_id": target["id"],
                                "debug_label": "deliver",
                            }
                            continue
                    else:
                        min_survivable = cargo_drain + rtb_after_all + 3.0
                        hold_threshold = min_survivable if target.get("perishable", False) else (
                            cargo_drain + rtb_after_all + self._dynamic_margin(cargo_drain + rtb_after_all)
                        )

                        if at_hub and bat < hold_threshold:
                            if self._hub_powered_at(here, tick + 1, state) and first_drop_tick + 2 <= int(target["expire_tick"]):
                                planned_chargers[here["id"]] = planned_chargers.get(here["id"], 0) + 1
                                actions_by_drone[did] = {
                                    "type": "CHARGE",
                                    "drone_id": did,
                                    "hub_id": here["id"],
                                    "debug_label": "chg_cargo",
                                }
                                continue

                        t_wt = 1.2 if (target.get("perishable") or target["priority"] != "STANDARD") else 0.6
                        aim_x, aim_y, _ = self._next_aim_for_goal(
                            drone,
                            float(target["x"]),
                            float(target["y"]),
                            state,
                            stop_radius=DELIVERY_RADIUS,
                            time_weight=t_wt,
                            post_goal_rtb_drain=rtb_after_all,
                        )
                        if bat >= min_survivable and self._can_survive_move(drone, aim_x, aim_y, state):
                            actions_by_drone[did] = {
                                "type": "MOVE",
                                "drone_id": did,
                                "x": aim_x,
                                "y": aim_y,
                                "debug_label": "to_drop",
                            }
                            continue

                        if at_hub:
                            if self._hub_powered_at(here, tick + 1, state):
                                planned_chargers[here["id"]] = planned_chargers.get(here["id"], 0) + 1
                                actions_by_drone[did] = {
                                    "type": "CHARGE",
                                    "drone_id": did,
                                    "hub_id": here["id"],
                                    "debug_label": "chg_hold",
                                }
                                continue
                            alt = self._select_charging_hub(drone, state, planned_chargers, allow_outage_fallback=False)
                            if alt is not None and alt[0]["id"] != here["id"]:
                                aim_x, aim_y, _ = self._next_aim_for_goal(
                                    drone, float(alt[0]["x"]), float(alt[0]["y"]), state, stop_radius=HUB_DOCK_RADIUS
                                )
                                if self._can_survive_move(drone, aim_x, aim_y, state):
                                    planned_chargers[alt[0]["id"]] = planned_chargers.get(alt[0]["id"], 0) + 1
                                    actions_by_drone[did] = {
                                        "type": "MOVE",
                                        "drone_id": did,
                                        "x": aim_x,
                                        "y": aim_y,
                                        "debug_label": f"reloc_{alt[0]['id']}",
                                    }
                                    continue
                            actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "hold_pwr"}
                            continue

                    safe_choice = self._select_charging_hub(drone, state, planned_chargers, allow_outage_fallback=True)
                    if safe_choice is not None:
                        rtb_hub = safe_choice[0]
                        aim_x, aim_y, _ = self._next_aim_for_goal(
                            drone, float(rtb_hub["x"]), float(rtb_hub["y"]), state, stop_radius=HUB_DOCK_RADIUS
                        )
                        planned_chargers[rtb_hub["id"]] = planned_chargers.get(rtb_hub["id"], 0) + 1
                        actions_by_drone[did] = {
                            "type": "MOVE",
                            "drone_id": did,
                            "x": aim_x,
                            "y": aim_y,
                            "debug_label": f"abort_{rtb_hub['id']}",
                        }
                        continue

            if not at_hub:
                safe_choice = self._select_charging_hub(drone, state, planned_chargers, allow_outage_fallback=True)
                if safe_choice is not None:
                    rtb_hub, rtb_drain, _ = safe_choice
                    rtb_threshold = rtb_drain + self._dynamic_margin(rtb_drain) + 8.0
                    if bat <= rtb_threshold:
                        aim_x, aim_y, _ = self._next_aim_for_goal(
                            drone, float(rtb_hub["x"]), float(rtb_hub["y"]), state, stop_radius=HUB_DOCK_RADIUS
                        )
                        planned_chargers[rtb_hub["id"]] = planned_chargers.get(rtb_hub["id"], 0) + 1
                        actions_by_drone[did] = {
                            "type": "MOVE",
                            "drone_id": did,
                            "x": aim_x,
                            "y": aim_y,
                            "debug_label": f"rtb_{rtb_hub['id']}",
                        }
                        continue

        # Phase B: Recon assignments on free drones
        free_drones = [d for d in state["drones"] if not d["crashed"] and d["id"] not in actions_by_drone]
        recon_assignments = self._plan_recon_assignments(
            state, available, hubs_by_id, free_drones, leg2_cache, rtb_cache
        )
        for did, (rz, req_bat, rx_t, ry_t) in recon_assignments.items():
            drone = drones_by_id[did]
            here = nearest_hub(drone["x"], drone["y"], state["hubs"])
            at_hub = distance(drone["x"], drone["y"], here["x"], here["y"]) <= HUB_DOCK_RADIUS
            if at_hub and float(drone["battery"]) < req_bat:
                if self._hub_powered_at(here, tick + 1, state):
                    planned_chargers[here["id"]] = planned_chargers.get(here["id"], 0) + 1
                    actions_by_drone[did] = {
                        "type": "CHARGE",
                        "drone_id": did,
                        "hub_id": here["id"],
                        "debug_label": f"chg_{rz['id']}",
                    }
            elif float(drone["battery"]) >= req_bat:
                aim_x, aim_y, _ = self._next_aim_for_goal(
                    drone, rx_t, ry_t, state, stop_radius=12.0, time_weight=0.8
                )
                if self._can_survive_move(drone, aim_x, aim_y, state):
                    actions_by_drone[did] = {
                        "type": "MOVE",
                        "drone_id": did,
                        "x": aim_x,
                        "y": aim_y,
                        "debug_label": f"scan_{rz['id']}",
                    }

        # Phase C: Global WSJF + Priority Scheduling across all free drones & orders
        remaining_drones = [d for d in state["drones"] if not d["crashed"] and d["id"] not in actions_by_drone]
        drone_hub_info: dict[str, tuple[dict[str, Any], bool]] = {}
        for d in remaining_drones:
            h = nearest_hub(d["x"], d["y"], state["hubs"])
            drone_hub_info[d["id"]] = (h, distance(d["x"], d["y"], h["x"], h["y"]) <= HUB_DOCK_RADIUS)

        ready_pairs: list[tuple[tuple[float, float, int, int, str, str], str, dict[str, Any], dict[str, Any], bool]] = []
        charge_needed_by_drone: dict[str, list[tuple[float, dict[str, Any], dict[str, Any]]]] = {}

        for d in remaining_drones:
            did = d["id"]
            here, at_hub = drone_hub_info[did]
            bat = float(d["battery"])
            local_extra = just_unloaded_at_hub.get(here["id"], []) if at_hub else []
            drone_pool = available + local_extra

            for o in drone_pool:
                hub = hubs_by_id.get(o["hub_id"]) or self.hubs.get(o["hub_id"])
                if hub is None:
                    continue
                is_local = at_hub and (hub["id"] == here["id"])
                sc = self.order_score(d, o, hub, state, leg2_cache=leg2_cache, rtb_cache=rtb_cache)
                if sc is None:
                    continue
                if is_local:
                    _, req_bat, _, _ = self._estimate_route_battery(
                        d, here, o, state, leg2_cache=leg2_cache, rtb_cache=rtb_cache
                    )
                    if bat < req_bat:
                        charge_needed_by_drone.setdefault(did, []).append((sc, here, o))
                        continue
                rank = (
                    -sc,
                    -PRIORITY_WEIGHT.get(o["priority"], 1.0),
                    int(o["deadline_tick"]),
                    0 if is_local else 1,
                    o["id"],
                    did,
                )
                ready_pairs.append((rank, did, o, hub, is_local))

        ready_pairs.sort(key=lambda item: item[0])
        matched_local: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

        for _, did, o, hub, is_local in ready_pairs:
            if did in actions_by_drone or did in matched_local or o["id"] in claimed:
                continue
            drone = drones_by_id[did]
            if is_local:
                claimed.add(o["id"])
                matched_local[did] = (hub, o)
            else:
                aim_x, aim_y, _ = self._next_aim_for_goal(
                    drone, float(hub["x"]), float(hub["y"]), state, stop_radius=HUB_DOCK_RADIUS
                )
                if self._can_survive_move(drone, aim_x, aim_y, state):
                    claimed.add(o["id"])
                    actions_by_drone[did] = {
                        "type": "MOVE",
                        "drone_id": did,
                        "x": aim_x,
                        "y": aim_y,
                        "debug_label": f"seek_{hub['id']}",
                    }

        # Phase C.5: Non-stealing multi-order batching for matched local RUNNER/HEAVY drones
        for drone in state["drones"]:
            did = drone["id"]
            if did not in matched_local:
                continue
            here, anchor = matched_local[did]
            unclaimed_local = [
                o for o in available if o["id"] not in claimed and o["hub_id"] == here["id"]
            ]
            batch_orders, _ = self._select_load_batch(drone, here, anchor, unclaimed_local, state)
            batch_ids = [o["id"] for o in batch_orders]
            for bid in batch_ids:
                claimed.add(bid)
            lbl = f"batch_{len(batch_ids)}" if len(batch_ids) > 1 else f"load_{anchor['priority'][:4]}"
            actions_by_drone[did] = {
                "type": "LOAD",
                "drone_id": did,
                "hub_id": here["id"],
                "order_ids": batch_ids,
                "debug_label": lbl,
            }

        # Phase D: Charge-for-order, emergency-only relay, WARNING pre-charge, and idle/RTB fallback
        for drone in state["drones"]:
            if drone["crashed"]:
                continue
            did = drone["id"]
            if did in actions_by_drone:
                continue

            dx, dy = float(drone["x"]), float(drone["y"])
            bat = float(drone["battery"])
            max_bat = float(drone["max_battery"])
            here, at_hub = drone_hub_info.get(did, (nearest_hub(dx, dy, state["hubs"]), False))

            if at_hub:
                has_unclaimed_local = any(
                    o["id"] not in claimed and here["id"] == o["hub_id"]
                    for _, _, o in charge_needed_by_drone.get(did, [])
                )
                if has_unclaimed_local:
                    if self._hub_powered_at(here, tick + 1, state):
                        planned_chargers[here["id"]] = planned_chargers.get(here["id"], 0) + 1
                        actions_by_drone[did] = {
                            "type": "CHARGE",
                            "drone_id": did,
                            "hub_id": here["id"],
                            "debug_label": "chg_order",
                        }
                        continue
                    alt = self._select_charging_hub(drone, state, planned_chargers, allow_outage_fallback=False)
                    if alt is not None and alt[0]["id"] != here["id"]:
                        aim_x, aim_y, _ = self._next_aim_for_goal(
                            drone, float(alt[0]["x"]), float(alt[0]["y"]), state, stop_radius=HUB_DOCK_RADIUS
                        )
                        if self._can_survive_move(drone, aim_x, aim_y, state):
                            planned_chargers[alt[0]["id"]] = planned_chargers.get(alt[0]["id"], 0) + 1
                            actions_by_drone[did] = {
                                "type": "MOVE",
                                "drone_id": did,
                                "x": aim_x,
                                "y": aim_y,
                                "debug_label": f"evac_{alt[0]['id']}",
                            }
                            continue

                best_em_relay: tuple[float, dict[str, Any], dict[str, Any], float] | None = None
                for o in available:
                    if o["id"] in claimed or o["hub_id"] != here["id"]:
                        continue
                    res = self._evaluate_emergency_relay(drone, o, here, state)
                    if res is not None and (best_em_relay is None or res[0] > best_em_relay[0]):
                        best_em_relay = (res[0], o, res[1], res[2])
                if best_em_relay is not None and bat >= best_em_relay[3]:
                    _, o_rel, rhub, _ = best_em_relay
                    claimed.add(o_rel["id"])
                    self.relay_cargo_dest[o_rel["id"]] = rhub["id"]
                    actions_by_drone[did] = {
                        "type": "LOAD",
                        "drone_id": did,
                        "hub_id": here["id"],
                        "order_ids": [o_rel["id"]],
                        "debug_label": f"em_rl_{rhub['id']}",
                    }
                    continue

                if bat < max_bat - 1e-3:
                    if self._hub_powered_at(here, tick + 1, state):
                        planned_chargers[here["id"]] = planned_chargers.get(here["id"], 0) + 1
                        lbl = (
                            "warn_chg"
                            if (
                                here.get("power_status") == "WARNING"
                                and here.get("blackout_in") is not None
                                and int(here["blackout_in"]) <= 12
                            )
                            else "top_up"
                        )
                        actions_by_drone[did] = {
                            "type": "CHARGE",
                            "drone_id": did,
                            "hub_id": here["id"],
                            "debug_label": lbl,
                        }
                    else:
                        if bat < 0.75 * max_bat:
                            alt = self._select_charging_hub(drone, state, planned_chargers, allow_outage_fallback=False)
                            if alt is not None and alt[0]["id"] != here["id"]:
                                aim_x, aim_y, _ = self._next_aim_for_goal(
                                    drone, float(alt[0]["x"]), float(alt[0]["y"]), state, stop_radius=HUB_DOCK_RADIUS
                                )
                                if self._can_survive_move(drone, aim_x, aim_y, state):
                                    planned_chargers[alt[0]["id"]] = planned_chargers.get(alt[0]["id"], 0) + 1
                                    actions_by_drone[did] = {
                                        "type": "MOVE",
                                        "drone_id": did,
                                        "x": aim_x,
                                        "y": aim_y,
                                        "debug_label": f"outage_{alt[0]['id']}",
                                    }
                                    continue
                        actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "wait_pwr"}
                else:
                    actions_by_drone[did] = {"type": "IDLE", "drone_id": did, "debug_label": "idle"}
            else:
                safe_choice = self._select_charging_hub(drone, state, planned_chargers, allow_outage_fallback=True)
                rtb_hub = safe_choice[0] if safe_choice is not None else here
                aim_x, aim_y, _ = self._next_aim_for_goal(
                    drone, float(rtb_hub["x"]), float(rtb_hub["y"]), state, stop_radius=HUB_DOCK_RADIUS
                )
                planned_chargers[rtb_hub["id"]] = planned_chargers.get(rtb_hub["id"], 0) + 1
                actions_by_drone[did] = {
                    "type": "MOVE",
                    "drone_id": did,
                    "x": aim_x,
                    "y": aim_y,
                    "debug_label": "idle_rtb",
                }

        return [actions_by_drone[d["id"]] for d in state["drones"] if d["id"] in actions_by_drone]