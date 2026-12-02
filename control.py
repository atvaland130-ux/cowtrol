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
