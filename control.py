"""Decision pipeline (no hardware). Used by controller.py (live) and the dashboard check page.
 
Each zone (config.yaml -> areas) is one side of the barn: 3 quadrants (each with a temperature/humidity sensor)
and 2 fans that run together. For each zone:
  Steps 1-5 run for EACH quadrant with cows, on its own sensor and its own measured air speed:
  1. Ambient temperature/humidity from the quadrant's sensor; for every possible fan speed, the measured air speed
     in that quadrant.
  2. Effective THI = ambient THI - air speed cooling + solar   (heatload.py)
  3. Body temperature model (realcow.py): predicted CBT rise if these conditions held, from effective THI,
     the zone's clustering, share of cows lying and the time of day.
  4. Pick the LOWEST fan speed (not below the goal's minimum) whose predicted rise is under the goal's target
     (100 % if no speed gets there). A zone with no cows: fans off.
  5. Hard safety rules (always win; for an empty zone only those in config.yaml -> empty_zone).
  The zone's fans then run at the speed its HOTTEST occupied quadrant needs, so no group of cows is under-cooled
  (under-cooling costs milk, fertility and welfare; over-cooling only costs fan energy).
"""
from datetime import datetime
 
import numpy as np
 
from heatload import effective_thi
from realcow import local_hour
 
 
def sensor_ids(cfg):
    return sorted(set(cfg["quadrant_sensors"].values()))
 
 
def side_of(cfg, quadrant):
    return next(a["name"] for a in cfg["areas"] if quadrant in a["quadrants"])
 
 
# Which quadrants physically touch each other, for borrowing a down sensor's reading from a NEARBY one.
# Barn grid (fan end at top, far end at bottom): left column Q3/Q2/Q1, right column Q6/Q5/Q4.
#   Q3 Q6
#   Q2 Q5
#   Q1 Q4
# A neighbour across the aisle (e.g. Q1-Q4) counts as close. Override per-barn with cfg["quadrant_neighbours"].
QUADRANT_NEIGHBOURS = {
    "Q1": ["Q2", "Q4"], "Q2": ["Q1", "Q3", "Q5"], "Q3": ["Q2", "Q6"],
    "Q4": ["Q1", "Q5"], "Q5": ["Q2", "Q4", "Q6"], "Q6": ["Q3", "Q5"],
}
 
 
def n_fans(cfg):
    return max(f for a in cfg["areas"] for f in a["fans"])
 
 
def zone_inputs(cfg, manual, camera=None):
    """Per-zone model inputs. manual = dashboard/config values; camera = {zone: {...}} from the camera when it
    is connected (it wins over manual for what it reports). Returns {zone: {clustering, lying, hour, quadrants,
    cows_present, solar_wm2}}. hour = manual clock_hour if set, else the Pi's clock."""
    hour = manual.get("clock_hour")
    hour = local_hour() if hour is None else float(hour)
    out = {}
    for a in cfg["areas"]:
        cam = (camera or {}).get(a["name"], {})
        occupied = cam.get("quadrants", [q for q in a["quadrants"] if q in manual["occupied_quadrants"]])
        out[a["name"]] = {
            "clustering": float(cam.get("clustering", manual["clustering"])),
            "lying": float(cam.get("lying", manual["lying"])),
            "hour": hour,
            "quadrants": occupied or list(a["quadrants"]),       # no cows reported -> whole zone
            "cows_present": bool(occupied),
            "solar_wm2": float(manual["solar_wm2"]),
        }
    return out
 
 
def check_hour(clock_hour):
    """None if fine, else an error message (dashboard clock override)."""
    if clock_hour is not None and not 0 <= clock_hour < 24:
        return "clock hour 0-23.99 (or blank for the real clock)"
    return None
 
 
def resolve_readings(cfg, sensor_values):
    """Give every quadrant a temperature and humidity.
 
    sensor_values = {sensor id: (temp_c, rh)} for the sensors that are answering.
    A quadrant whose sensor is not answering borrows the average of the working sensors in the quadrants
    PHYSICALLY NEXT TO it (any side - a neighbour across the aisle is still close). If NONE of its immediate
    neighbours are working, there is no nearby reading to trust, so the quadrant is reported as "unsafe"
    (the caller fails the fans safe) even though a last-resort whole-barn average is filled in for display.
    Neighbours come from cfg["quadrant_neighbours"] if set, else the built-in 2x3 barn grid below.
    Returns ({quadrant: {...}}, warnings, unsafe_quadrants). If NO sensor answers at all, returns
    (None, warnings, all_quadrants) so the caller fails safe rather than coasting on the last command.
    """
    qs = cfg["quadrant_sensors"]
    nb = cfg.get("quadrant_neighbours", QUADRANT_NEIGHBOURS)
    up = {k: v for k, v in sensor_values.items() if v is not None}
    if not up:
        return None, ["No sensor is answering"], list(qs)
    out, warnings, unsafe = {}, [], []
    for q, sid in qs.items():
        if sid in up:
            out[q] = {"temp_c": float(up[sid][0]), "rh": float(up[sid][1]), "sensor": sid, "borrowed": False}
            continue
        near = sorted({qs[n] for n in nb.get(q, []) if n in qs and qs[n] in up})   # working adjacent sensors
        if near:                                   # at least one neighbour working -> borrow it
            src = near
            warnings.append(f"{q}: sensor {sid} is not answering, using the average of neighbouring sensor(s) "
                            f"{', '.join(map(str, src))}")
        else:                                      # no neighbour working -> nothing close to trust
            src = sorted(up)
            unsafe.append(q)
            warnings.append(f"{q}: sensor {sid} down and no neighbouring sensor working -> zone not trustworthy")
        out[q] = {"temp_c": float(np.mean([up[i][0] for i in src])), "rh": float(np.mean([up[i][1] for i in src])),
                  "sensor": sid, "borrowed": True}
    return out, warnings, unsafe
 
 
def reading_valid(cfg, temp_c, rh):
    lo_t, hi_t = cfg["safety"]["valid_temp_c"]
    lo_h, hi_h = cfg["safety"]["valid_rh_pct"]
    return lo_t <= temp_c <= hi_t and lo_h <= rh <= hi_h
 
 
def candidate_duties(cfg):
    return np.concatenate([[0.0], np.arange(cfg["fans"]["min_duty_pct"], 101, 1.0)])
 
 
PRIORITIES = ("welfare", "energy")
 
 
def clamp_goal(cfg, target_rise_c, min_duty_pct, priority=None):
    """Keep the operator/LLM goal inside the configured limits. priority = what happens once the herd
    reaches the target: "welfare" (fans straight to full) or "energy" (a gentle ramp to full)."""
    lim = cfg["goal"]["limits"]
    t = float(np.clip(target_rise_c, *lim["target_rise_c"]))
    m = float(np.clip(min_duty_pct, *lim["min_duty_pct"]))
    p = str(priority or "").strip().lower()
    if p not in PRIORITIES:
        p = cfg["goal"]["default"].get("priority", "welfare")
    return {"target_rise_c": round(t, 3), "min_duty_pct": round(m, 1), "priority": p}
 
 
def rise_table(model, cfg, amap, temp_c, rh, z, duties=None):
    """Air speed, THI parts and predicted CBT rise for each candidate fan speed in one zone."""
    duties = candidate_duties(cfg) if duties is None else np.asarray(duties, dtype=float)
    v = amap.speed(z["quadrants"], duties)
    parts = effective_thi(temp_c, rh, v, z["clustering"], z["solar_wm2"], cfg)
    rise = model.steady_state_many(parts["thi_eff"], z)
    return {"duty": duties, "air_speed": v, "rise": rise, **parts}
 
 
def proportional_index(cfg, tab, goal=None):
    """Smart-proportional fan pick: map the fans-off predicted rise (the heat demand) to a target air
    speed, then use the measured air-speed curve to find the fan % that delivers it - so a weak-airflow
    zone runs a higher % to reach the same breeze. Returns an index into tab['duty'].
 
    demand(rise at 0 fans) -> frac in [0,1] over [rise_floor_c, rise_full_c] -> target air speed
    (frac * target_air_full_m_s) -> inverse of the measured air-speed map -> fan %. Floor applies.
 
    The operator goal (set by the LLM / dashboard) drives this exactly like it drives the optimizer:
    goal['target_rise_c'] is the rise where fans reach full cooling (rise_full_c) - "cool harder" lowers
    it so the whole ramp shifts down - and goal['min_duty_pct'] raises the fan floor.
 
    idle_off (config control.proportional.idle_off): when there is NO cooling demand (the herd is at or
    below the rise_floor_c line, i.e. not warm), turn the fans fully OFF (0%) instead of idling at the
    running floor. Once any demand appears the fans still start at floor_duty_pct (the dimmer cut-in, so
    they actually spin) and ramp up. An operator-set min_duty_pct overrides idle_off (a requested minimum
    is kept even when cool)."""
    p = cfg.get("control", {}).get("proportional", {})
    r_lo = float(p.get("rise_floor_c", 0.0))
    # the operator goal's target_rise_c is the "full cooling" point; fall back to the static anchor
    r_hi = float(goal["target_rise_c"]) if goal and "target_rise_c" in goal else float(p.get("rise_full_c", 0.20))
    air_full = float(p.get("target_air_full_m_s", 2.0))
    run_floor = float(p.get("floor_duty_pct", cfg["fans"]["min_duty_pct"]))  # lowest RUNNING speed (cut-in)
    operator_min = bool(goal and goal.get("min_duty_pct"))
    if operator_min:                                       # operator can raise the floor, same as the optimizer
        run_floor = max(run_floor, float(goal["min_duty_pct"]))
    # when cool (no demand): fully off if idle_off and the operator hasn't asked for a minimum, else the floor
    idle_duty = 0.0 if (p.get("idle_off", False) and not operator_min) else run_floor
    demand = float(tab["rise"][0])                         # predicted rise with fans off = heat load
    raw = 0.0 if r_hi <= r_lo else (demand - r_lo) / (r_hi - r_lo)
    frac = min(max(raw, 0.0), 1.0)
    target_air = frac * air_full                           # heat demand -> target air speed (absolute)
    duty = float(np.interp(target_air, tab["air_speed"], tab["duty"]))   # measured map: air speed -> fan %
    if raw >= 1.0:                                         # herd at/above target: go past target_air_full_m_s
        top = float(np.max(tab["duty"]))
        priority = (goal or {}).get("priority", cfg["goal"]["default"].get("priority", "welfare"))
        if priority == "energy":                           # energy: ramp the rest of the way, reaching full at
            g = cfg["goal"]                                # the heat-stress onset (38.8 - 38.6 = 0.20 C), or
            onset = float(g.get("stress_threshold_c", 38.8)) - float(g.get("baseline_c", 38.6))
            full_at = max(onset, r_hi + 0.05)              # 0.05 C past the target if the target is past onset
            x = min(max((demand - r_hi) / (full_at - r_hi), 0.0), 1.0)
            duty = duty + x * (top - duty)
        else:                                              # welfare (default): all available cooling at once
            duty = top
    duty = idle_duty if frac <= 0.0 else max(duty, run_floor)
    return int(np.argmin(np.abs(tab["duty"] - duty)))
 
 
def decide_area(model, cfg, amap, area, temp_c, rh, z, goal):
    tab = rise_table(model, cfg, amap, temp_c, rh, z)
    thi = float(tab["thi_ambient"][0])
    overrides, last = [], len(tab["duty"]) - 1
 
    # The fan pick is the MODEL's alone: optimizer (lowest fan whose predicted rise is under target) OR
    # proportional (fan set in proportion to the predicted rise). There is no THI-thermostat backstop here -
    # the controller is model-only. (Hardware fail-safes - no data, input fault, no trustworthy sensor - are
    # applied separately in controller.apply_safeguards and always stay on.)
    if cfg.get("control", {}).get("mode", "optimizer") == "proportional":
        ml_i = proportional_index(cfg, tab, goal)
    else:
        allowed = tab["duty"] >= goal["min_duty_pct"] - 1e-9
        ok = allowed & (tab["rise"] <= goal["target_rise_c"])
        ml_i = int(np.argmax(ok)) if ok.any() else last
    if not z["cows_present"]:                      # nobody to cool
        ml_i = 0
    i = ml_i
 
    warnings = []
    flag = model.standing_flag(thi, z["lying"]) if z["cows_present"] else None
    if flag:
        warnings.append(f"[{area['name']}] {flag}")
    return {
        "area": area["name"], "fans": area["fans"],
        "quadrants_used": z["quadrants"], "cows_present": z["cows_present"],
        "clustering": round(z["clustering"], 2), "lying": round(z["lying"], 2), "solar_wm2": round(z["solar_wm2"]),
        "hour": round(z["hour"], 2),
        "fan_duty_pct": float(tab["duty"][i]), "ml_duty_pct": float(tab["duty"][ml_i]),
        "air_speed_m_s": round(float(tab["air_speed"][i]), 2),
        "thi_ambient": round(thi, 2),
        "air_speed_effect": round(float(tab["air_speed_effect"][i]), 2),
        "solar_effect": round(float(tab["solar_effect"][i]), 2),
        "clustering_effect": round(float(tab["clustering_effect"][i]), 2),
        "thi_eff": round(float(tab["thi_eff"][i]), 2),
        "rise_c": round(float(tab["rise"][i]), 3),
        "rise_fan_off_c": round(float(tab["rise"][0]), 3),
        "rise_fan_max_c": round(float(tab["rise"][-1]), 3),
        "target_rise_c": goal["target_rise_c"], "min_duty_pct": goal["min_duty_pct"],
        "target_reached": bool(tab["rise"][i] <= goal["target_rise_c"]) or not z["cows_present"],
        "standing_flag": flag,
        "air_speed_measured": all(amap.measured[q] for q in z["quadrants"]),
        "overrides": overrides, "warnings": warnings,
    }
 
 
def decide(model, cfg, amap, goal, readings, inputs, stale=False, warnings=None):
    """readings = output of resolve_readings (one per quadrant); inputs = output of zone_inputs.
    goal = {"target_rise_c", "min_duty_pct", ...}. stale=True -> no sensor answering: failsafe.
    A fan listed in several zones runs at the highest speed any of them needs."""
    nf = n_fans(cfg)
    rec = {"timestamp": datetime.now().isoformat(timespec="seconds"), "goal": dict(goal),
           "calibrated": amap.all_measured, "overrides": [], "warnings": list(warnings or [])}
 
    if stale or not model.ready:          # no sensor data at all (or no model) -> the model cannot run; this
        why = (f"No valid sensor readings for {cfg['safety']['stale_data_s']} s" if stale   # guard stays on
               else "No body temperature model (run train_realcow.py)")
        # The failsafe protects cows. If the camera says the barn is empty there is nothing to cool,
        # so leave the fans off instead of blasting 100%. When occupancy is unknown (no camera -> the
        # manual inputs default to all quadrants occupied) it stays conservative and runs 100%.
        cows = any((inputs.get(a["name"]) or {}).get("cows_present") for a in cfg["areas"])
        rec.update(areas=[], rise_c=None, thi_eff=None,
                   fan_duty_pct=[100.0 if cows else 0.0] * nf,
                   safety_status="Safe with Override" if cows else "Safe (no cows)")
        rec["overrides"].append(f"{why} -> fans 100% (failsafe)" if cows
                                else f"{why}, but no cows detected -> fans off")
        return rec
 
    results = []
    for a in cfg["areas"]:
        z = inputs[a["name"]]
        best = None
        for q in z["quadrants"]:                   # each quadrant with cows on its own; the hottest sets the fans
            rd = readings[q]
            r = decide_area(model, cfg, amap, a, rd["temp_c"], rd["rh"], dict(z, quadrants=[q]), goal)
            r.update(temp_c=round(rd["temp_c"], 2), rh=round(rd["rh"], 1), sensor=rd["sensor"],
                     sensor_borrowed=rd["borrowed"], hottest_quadrant=q)
            if best is None or (r["fan_duty_pct"], r["rise_fan_off_c"]) > (best["fan_duty_pct"], best["rise_fan_off_c"]):
                best = r
        best.update(quadrants_used=z["quadrants"],
                    air_speed_measured=all(amap.measured[q] for q in z["quadrants"]))
        results.append(best)
 
    duties = [0.0] * nf
    for r in results:
        for f in r["fans"]:
            duties[f - 1] = max(duties[f - 1], r["fan_duty_pct"])
        rec["overrides"] += [f"[{r['area']}] {o}" for o in r["overrides"]]
        rec["warnings"] += r["warnings"]
    worst = max(results, key=lambda r: (r["cows_present"], r["rise_c"], r["thi_eff"]))
    rec.update(worst_area=worst["area"], areas=results, fan_duty_pct=duties,
               rise_c=worst["rise_c"], thi_eff=worst["thi_eff"], thi=worst["thi_ambient"],
               safety_status="Safe with Override" if rec["overrides"] else "Safe")
    return rec
 
 
def fan_curve(model, cfg, amap, temp_c, rh, z, duties=(0, 7, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)):
    """Small table for the check page: what each fan speed would do in one zone."""
    lo = float(cfg["fans"]["min_duty_pct"])
    duties = sorted(set([0.0, lo] + [float(d) for d in duties if d == 0 or d >= lo]))
    tab = rise_table(model, cfg, amap, temp_c, rh, z, duties)
    return [{"fan_pct": float(d), "air_speed_m_s": round(float(v), 2), "thi_eff": round(float(t), 1),
             "rise_c": round(float(r), 3)}
            for d, v, t, r in zip(tab["duty"], tab["air_speed"], tab["thi_eff"], tab["rise"])]
 
 
