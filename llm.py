"""LM Studio client (OpenAI-compatible API) for the operator goal and grounded explanations.
 
The LLM never sets fan speed directly. It reads the operator's free text (anything: "milk prices are high",
"power bill is too big this month", "vet visit tomorrow, keep them comfy") and turns it into two numbers the
controller uses: the target for predicted body temperature rise and a minimum fan speed. Both are clamped to the
limits in config.yaml -> goal -> limits, and the hard safety rules still apply afterwards."""
import json
import os
import re
 
import requests
 
from control import clamp_goal
 
 
class LLM:
    def __init__(self, cfg):
        lc = cfg["llm"]
        self.provider = lc.get("provider", "ollama").lower()   # ollama (local, OpenAI-compatible) | anthropic (Claude API)
        self.host = lc["host"].rstrip("/")
        self.model = lc["model"]
        self.timeout = lc["timeout_s"]
        # Claude API key is read from an environment variable (NOT config.yaml, so it never lands in git).
        self._key_env = lc.get("api_key_env", "ANTHROPIC_API_KEY")
        self.api_key = os.environ.get(self._key_env, "").strip()
        self._client = None
 
    def _anthropic(self):
        """Lazily build the official Anthropic client (so the import/key are only needed when provider=anthropic)."""
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(f"Claude API selected but ${self._key_env} is not set in the environment.")
            try:
                import anthropic
            except ImportError as e:
                raise RuntimeError("Claude API selected but the 'anthropic' package is not installed "
                                   "(run: pip install anthropic).") from e
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client
 
    def _chat_anthropic(self, messages):
        """Call the Claude Messages API. Converts the OpenAI-style message list (system/user/assistant) into
        Anthropic's top-level `system` + user/assistant `messages`."""
        client = self._anthropic()
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] in ("user", "assistant")]
        kwargs = {"model": self.model, "max_tokens": 1024, "messages": convo}
        if system:
            kwargs["system"] = system
        resp = client.messages.create(**kwargs)
        return "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
 
    def _chat(self, messages, temperature=0.2, schema=None):
        if self.provider == "anthropic":
            return self._chat_anthropic(messages)       # Claude follows the JSON instruction in the prompt; parsed by the caller
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "out", "strict": True, "schema": schema}}
        r = requests.post(f"{self.host}/v1/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
 
    def online(self):
        if self.provider == "anthropic":
            return bool(self.api_key)                   # key present = ready (no paid call just to light the dot)
        try:
            requests.get(f"{self.host}/v1/models", timeout=3).raise_for_status()
            return True
        except requests.RequestException:
            return False
 
    def set_goal(self, text, cfg, current, last_decision=None):
        """Free text -> {"target_rise_c", "min_duty_pct", "priority", "reason", "clamped"}. Raises ValueError on bad output."""
        lim, dft = cfg["goal"]["limits"], cfg["goal"]["default"]
        schema = {"type": "object", "additionalProperties": False,
                  "required": ["target_rise_c", "min_duty_pct", "priority", "reason"],
                  "properties": {"target_rise_c": {"type": "number"}, "min_duty_pct": {"type": "number"},
                                 "priority": {"type": "string", "enum": ["welfare", "energy"]},
                                 "reason": {"type": "string"}}}
        now = ""
        if last_decision and last_decision.get("areas"):
            now = "Right now, per zone: " + "; ".join(
                f"{a['area']}: ambient THI {a['thi_ambient']}, predicted rise {a['rise_fan_off_c']} C with fans off, "
                f"{a['rise_fan_max_c']} C with fans at 100%, {a['lying']:.0%} of cows lying, hour {a['hour']}"
                for a in last_decision["areas"]) + "."
        system = f"""You set the cooling goal for an automated dairy barn fan controller from the operator's message.
The controller predicts each cow's body temperature rise above her normal (deg C) with a model trained on real
cows, and runs the fans at the LOWEST speed that keeps that rise under target_rise_c, never below min_duty_pct.
 
Choose:
- target_rise_c, between {lim['target_rise_c'][0]} and {lim['target_rise_c'][1]}. Lower = more cooling.
  Default {dft['target_rise_c']} (a resting cow at THI 68, where heat stress begins).
  Around 0.05-0.1: protect milk yield, welfare, sick/fresh/high-value cows, or cooling matters more than cost.
  Around 0.25-0.4: save energy or money when cows can tolerate it.
- min_duty_pct, between {lim['min_duty_pct'][0]} and {lim['min_duty_pct'][1]}. Normally 0. Raise it only if the
  operator asks for a guaranteed airflow (e.g. "keep the fans on", flies, odour, visitors).
- priority, "welfare" or "energy": what the fans do once cows reach the target. "welfare" (default) = fans go
  straight to full speed. "energy" = fans ramp up more gently past the target, saving power but allowing a
  little more heat stress. Pick "energy" only when the operator stresses cost/power; otherwise "welfare".
Background: heat stress lowers milk yield and fertility; cooling costs electricity. Weigh the operator's
situation (prices, costs, herd condition, weather plans) and pick numbers that serve it, even if not "optimal".
The current goal is target_rise_c {current['target_rise_c']}, min_duty_pct {current['min_duty_pct']}, priority {current.get('priority', dft.get('priority', 'welfare'))}. Change only
what the message calls for. {now}
Reply with JSON only: {{"target_rise_c": ..., "min_duty_pct": ..., "priority": "welfare" or "energy", "reason": "<one short sentence>"}}"""
        raw = self._chat([{"role": "system", "content": system}, {"role": "user", "content": text}],
                         temperature=0, schema=schema)
        m = re.search(r"\{.*\}", raw, re.S)
        out = json.loads(m.group(0) if m else raw)
        try:
            t, d = float(out["target_rise_c"]), float(out["min_duty_pct"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"LLM returned an invalid goal: {out!r}")
        pr = out.get("priority") or current.get("priority")
        goal = clamp_goal(cfg, t, d, pr)                      # structured-action check: limits always hold
        goal["clamped"] = (goal["target_rise_c"], goal["min_duty_pct"]) != (round(t, 3), round(d, 1))
        goal["reason"] = str(out.get("reason", ""))[:300]
        return goal
 
    def explain(self, question, decisions, retrieved, cfg, history=()):
        docs = "\n\n".join(f"[{d['id']}] ({d['source']}) {d['text']}" for d in retrieved) or "(none found)"
        hl, sf = cfg["heat_load"], cfg["safety"]
        # Plain-language snapshot of the latest decision, so even a small model answers "current" questions
        # from fact instead of guessing from the JSON log.
        cur = decisions[-1] if decisions else None
        if cur:
            duties = cur.get("fan_duty_pct") or []
            # per-zone fan state in plain language, so the model answers left/right questions from fact
            zlines = []
            for a in cfg["areas"]:
                zd = [duties[i - 1] for i in a["fans"] if 0 < i <= len(duties)]
                on = "ON" if any(x > 0 for x in zd) else "OFF"
                zlines.append(f"- {a['name']} zone (quadrants {', '.join(a['quadrants'])}): "
                              f"fans {on} at {', '.join(str(round(x)) for x in zd) or '0'} %")
            now = (f"CURRENT STATE (most recent decision, {cur.get('timestamp','')}):\n"
                   + "\n".join(zlines) + "\n"
                   f"- safety status: {cur.get('safety_status','?')}; overrides: {cur.get('overrides') or 'none'}\n"
                   f"- target rise: {cur.get('goal',{}).get('target_rise_c','?')} C\n"
                   "Use these exact per-zone numbers for any question about which fans are on or the current state.")
        else:
            now = "CURRENT STATE: no decisions yet."
        system = f"""You explain an automated dairy barn fan controller to its operator.
Rules: use ONLY the decision log and guideline excerpts below. Cite guidelines as [G#]. Quote numbers exactly
as they appear in the log. If the answer isn't in the data, say so. Be concise (under 150 words).
 
How decisions are made, for each zone (one side of the barn: 3 quadrants, 2 fans that run together):
1. Each quadrant with cows is checked on its own: its sensor gives ambient THI (NRC 1971). A sensor that is not
   answering borrows the average of the working sensors ("sensor_borrowed": true). The zone's fans run at the speed
   its hottest quadrant needs; the numbers shown are for that quadrant ("hottest_quadrant").
2. Effective THI = ambient THI + air_speed_effect + solar_effect.
   - air_speed_effect (negative = cooling): ETIC air speed term (coefficient {hl['air_speed']['coef']}). Air speed
     is the measured air speed in the zone's hottest quadrant with cows ("hottest_quadrant"; the fans run at the speed that quadrant needs) at that fan %.
   - solar_effect: {hl['solar']['thi_per_wm2']} THI per W/m2 of solar radiation (Mader et al. 2006); solar is
     entered by the operator.
3. A model trained on real cows (MmCows: 10 cows, 14 days, measured body temperature) predicts the body
   temperature rise above the cow's normal ("rise_c", deg C) if these conditions held, from effective THI,
   "clustering" (other cows within {cfg['clustering']['neighbor_radius_m']} m), "lying" (share of cows lying;
   in the data lying cows ran 0.1-0.2 C hotter at the same THI because lying traps heat) and "hour" (local time
   of day: body temperature has a daily rhythm, highest in the evening). It predicts the zone's AVERAGE cow.
4. The fans run at the LOWEST speed, not below the goal's min_duty_pct, that keeps rise_c under target_rise_c.
   The goal comes from the operator's message via the LLM ("goal" in the log, with its reason).
   Proportional mode: fans ramp up with the predicted rise; once it reaches the target, goal "priority"
   "welfare" sends fans straight to full, "energy" ramps them to full more gently.
   "ml_duty_pct" is that choice; "rise_fan_off_c" / "rise_fan_max_c" show the rise with fans off and at 100%.
   If no speed reaches the target ("target_reached": false) the fans run at 100%.
   There is NO THI thermostat: the controller is model-only, so do not say fans turn on at any THI threshold.
5. Only HARDWARE fail-safes can override the model ("fan_duty_pct" is the final value): no valid sensor readings
   for {sf['stale_data_s']} s -> 100%, or an input fault (a sensor with no trustworthy neighbour, a blocked
   camera) -> 100%. These protect against broken equipment, not heat. Overrides are listed in "overrides".
"standing_flag": fewer cows lying than real cows did at that THI, a sign of heat stress.
"air_speed_measured": false means the air speed table for those quadrants is still a placeholder.
 
{now}
 
GUIDELINE EXCERPTS
{docs}
 
RECENT DECISIONS (oldest first)
{json.dumps(decisions, indent=1)}"""
        msgs = [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]
        return self._chat(msgs, temperature=0.3)
 
 
