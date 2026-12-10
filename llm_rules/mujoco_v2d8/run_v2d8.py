"""LLM rule extraction (strict-Medium physics-program pipeline, llm_lab5) for the MuJoCo 1v2 D8 CPS gate.

Same pipeline as llm_lab5.py (copied here unchanged); this driver only swaps in the
domain description of the new task:
  * domain 'v2d8' = MuJoCo 1v2 car pursuit-evasion, tier D8, scenario split 'mid' (the split the CPS gate was trained on)
  * teacher = selected CPS gate (cps_selected.json['cps_D8']); 0 = M1 ("pure"), 1 = M2 ("residual")
  * rule features = the newest 67-d meta frame of the gate observation (names from the server backend)
  * evaluation backend = server_eval5 plus the study backend in old/, run inside the MuJoCo environment
The original test split is never touched here; final_test_v2d8.py evaluates the frozen rule afterwards.

python run_v2d8.py --run-id V2D8_claude --model claude --rounds 4
"""
from __future__ import annotations
import argparse
import json
import sys
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llm_loop as M          # noqa: E402
import llm_lab as LB          # noqa: E402
import llm_lab5 as L5         # noqa: E402

D = 'v2d8'
REMOTE = os.environ.get('LLM_RULE_REMOTE_ROOT', 'llm_rules_v2d8')
NAMES = [
    *[f'{o}_{f}' for o in ('goal', 'p1', 'p2') for f in
      ('range_scaled', 'range_rate_scaled', 'bearing_sin', 'bearing_cos', 'bearing_rate_scaled', 'track_conf', 'track_age')],
    'ego_vx_scaled', 'ego_vy_scaled', 'ego_wz_scaled', 'prev_cmd_vx_scaled', 'prev_cmd_vy_scaled', 'prev_cmd_wz_scaled',
    'camera_health', 'radar_health',
    'goal_dist_div10', 'clearance_div1p5', 'blocker_present', 'dmin_div5', 'pose_x_norm', 'pose_y_norm',
    'pose_sin_yaw', 'pose_cos_yaw', 'm1_prim_is_lure', 'm1_prim_elapsed', 'm2_base_phase_lure', 'm2_base_phase_dodge',
    'm2_base_time', 'm2_base_exhausted', 'active_expert', 'active_hold', 'episode_time',
    'm1_req_lure', 'm1_req_sprint', 'm1_req_side', 'm1_req_bias', 'm1_req_speed',
    'm2_req_keep_base', 'm2_req_sprint', 'm2_req_lure', 'm2_req_dodge', 'm2_req_side', 'm2_req_bias', 'm2_req_speed',
    'm1_cmd_vx', 'm1_cmd_vy', 'm1_cmd_wz', 'm2_cmd_vx', 'm2_cmd_vy', 'm2_cmd_wz', 'cmd_diff_vx', 'cmd_diff_vy', 'cmd_diff_wz']
assert len(NAMES) == 67

FIELD_NOTES = """Features = the newest frame of the selector's observation (67 values, float32). Units: metres, seconds.
Tracked objects k in {goal, p1, p2} (p1/p2 = the two interceptors), from noisy fused sensors in the EVADER BODY FRAME:
  k_range_scaled = range/4.8 m (clipped 0..2; 1.0 if the track is missing); k_range_rate_scaled = (d range/dt)/0.3 m/s
  (NEGATIVE = closing); k_bearing_sin/cos = sin/cos of the bearing (cos=1: straight ahead along the car's x axis);
  k_bearing_rate_scaled = bearing rate/2 rad/s; k_track_conf in 0..1; k_track_age = age/1 s (>=0.99 or conf<=0.1 = unusable).
Ego: ego_vx/vy_scaled = measured body velocity/0.35 m/s, ego_wz_scaled = yaw rate/0.35 rad/s; prev_cmd_* = last command, same
  scaling; camera_health, radar_health in 0..1.
Summary geometry (computed from the tracks, as the experts see it): goal_dist_div10 = goal distance (m)/10;
  dmin_div5 = nearest interceptor range (m)/5 (1.0 if none); blocker_present = 1 if an interceptor lies ahead between the
  evader and the goal (0.4 m < along-track < goal distance+0.6 m and |lateral offset from the evader->goal line| < 0.64 m);
  clearance_div1p5 = smallest |lateral offset| of a blocker / 1.5 (0.428 when there is no blocker).
Pose estimate: pose_x_norm, pose_y_norm = position/2.1 m (field is |x|,|y| <= 2.1 m; |value| near 1 = next to a wall);
  pose_sin_yaw, pose_cos_yaw = heading.
Expert internal state: m1_prim_is_lure = M1's committed primitive is lure (else sprint); m1_prim_elapsed = steps since M1's
  last primitive change/600; m2_base_phase_lure / m2_base_phase_dodge = phase of M2's scripted base behaviour;
  m2_base_time = base timer/600; m2_base_exhausted = 1 after the base lure budget is spent or a wall clamp fired.
Selector state: active_expert = expert currently driving (0 = M1, 1 = M2); active_hold = min(steps of 25 held, 40)/40;
  episode_time = physics step/3000.
Next requests of BOTH experts (what each would do if it drives now): m1_req_lure/m1_req_sprint (one-hot), m1_req_side (-1/+1),
  m1_req_bias (/0.45), m1_req_speed (/1.0); m2_req_keep_base/sprint/lure/dodge (one-hot), m2_req_side, m2_req_bias,
  m2_req_speed. Resulting low-level body-frame commands for the first step: m1_cmd_vx = vx/0.075 m/s, m1_cmd_vy =
  vy/0.048 m/s, m1_cmd_wz (yaw, 0 here); same for m2_cmd_*; cmd_diff_* = m1_cmd_* - m2_cmd_*."""

CAR_PHYS = """
EXACT SIMULATOR FACTS (MuJoCo port of the physical car arena; SI units)
- Square brick field 4.2 m x 4.2 m centred at the origin: leaving |x|>2.1 or |y|>2.1 is out of bounds (FAILURE). A wall
  clamp pushes the evader back when its position estimate is within ~0.24 m of a wall. Goal at (1.8, 1.8), radius 0.3 m.
- Evader: mecanum car 0.40 x 0.25 m, body-frame speed limits vx 0.075 m/s, vy 0.048 m/s (strafing is slower than driving
  forward). Commands are body-frame velocities. Physics step 0.05 s; episode limit 3000 steps (150 s) = timeout FAILURE.
- Two interceptor cars, speed 0.0506 m/s (0.675 x the evader's forward limit), sensor-based proportional navigation
  (turn-rate commands, PN). Capture (FAILURE) on body contact or within 0.3 m.
- Scenes (this tier, 'mid' split): evader heading offset from the goal direction |h| <= 55 deg; each interceptor starts
  1.0-3.1 m away at a bearing 0-41.9 deg from the evader->goal line, the two on OPPOSITE sides (a gate), >= 0.6 m apart.
  The final test uses a somewhat wider spread (more head-on and closer starts).
- Observations come from noisy fused radar/camera tracks (~12.5 Hz), so ranges and bearings are estimates with lag.
- Expert 0 = M1 ("pure"): every 25 steps picks lure (sideways/backwards to draw an interceptor off the goal line) or sprint
  (toward the goal, bias +-0.45 rad around blockers), with a speed fraction 0.55/0.8/1.0; it ALWAYS dodges (away from the
  nearest interceptor plus a tangential component toward the goal side) when the nearest interceptor is closer than
  0.61 m. A primitive change is held for at least 50 steps.
- Expert 1 = M2 ("residual"): every 25 steps picks keep_base (a scripted base: lure around blockers on the side with
  more wall room, then sprint), sprint, lure or dodge. It does NOT have M1's automatic dodge reflex unless it picks dodge.
- Selector mechanics (enforced by the environment, identical for CPS-NN and for your rule): one selector decision every
  2 x 25 = 50 steps (2.5 s). The episode starts with M1 driving. A request to change expert is ignored on the very first
  decision (minimum dwell), and AT MOST 2 SWITCHES are allowed per episode; later change requests are ignored. So your
  rule effectively decides WHEN to hand over to M2 and whether/when to hand back to M1. active_expert tells you who drives.
- CPS-NN saw the last 3 frames; your rule sees only the newest frame."""

SYSTEM_V2D8 = """You are extracting an interpretable expert-selection rule for a simulated 1-vs-2 pursuit-evasion game with
small ground robots (MuJoCo).

Setting
- An evader car must reach a goal while two interceptor cars try to capture it. Two frozen low-level experts:
  0 = M1 ("pure"), 1 = M2 ("residual"). A frozen neural selector, CPS-NN, picks one every 50 physics steps (2.5 s).
  Your rule replaces CPS-NN. The goal is closed-loop success close to (or above) CPS-NN.
- PROTOCOL: all development data, selection and confirmation use the 'mid' scene split of this tier (the scenes CPS-NN
  was trained on). The frozen rule is finally evaluated on unseen, wider test scenes, so prefer physically grounded,
  robust logic over brittle fits.
- CPS-NN labels (with confidence |p1-p0|) are evidence of what a strong selector does; agreement is a diagnostic,
  not the objective. Many labels have no effect (the environment ignores change requests on the first decision and after
  2 switches), and many states have low confidence.
- CRITICAL states (when available): from a separate diagnostic set, episodes the rule failed but CPS-NN succeeded were
  replayed changing ONE decision to CPS-NN's choice; if that alone rescued the episode the state is critical.

What you do
- Investigate with the tools; you write structure, features, physics programs AND thresholds. No program fits anything.
- Then call submit_candidates with 1-3 complete, meaningfully different candidates.

Policy formats
- Tree: {"kind":"tree","root":NODE}, NODE = {"leaf":0|1} or
  {"feature":F,"op":"<="|"<"|">"|">=","threshold":T,"then":NODE,"else":NODE}  ("then" when the comparison is true).
- Ordered table: {"kind":"table","default":0|1,"rules":[{"conditions":[[F,OP,T],...],"expert":0|1,"why":"..."}]},
  first matching row wins, 1-4 AND-conditions per row.
Limits: tree <= 31 split nodes and depth <= 10; table <= 24 rows and <= 60 conditions.

How candidates are judged
- Dev set: 150 fixed 'mid' cases paired with CPS-NN (CPS-NN: {teacher_dev}/150). Score S = successes.
- The best new candidate replaces the incumbent only if S is higher AND the total over dev + a separate 150-case
  confirmation set is also higher.
Report only what tools returned; do not invent numbers."""

FEATURE_NOTE_V2D8 = """
Custom physical features
- With define_feature / define_program you can create new features (e.g. predicted closest approach to each interceptor
  under each expert's command over the next 2.5 s, time-to-contact vs time-to-goal, pincer/gate geometry of the two
  interceptors, wall room in the commanded direction, how far each command moves the evader off the interceptors' lines).
  Good physical features let a SMALL tree express what CPS-NN does. Defined features are shared with other workers on this
  domain and listed in the task state; reuse them by name."""

FOCUS_V2D8 = [
    'PHYSICS ARBITER (closest approach): with define_program, predict for EACH expert command (m1_cmd_*, m2_cmd_*) the '
    'closest approach to each interceptor and the goal progress over the next 2.5 s using the exact kinematics; turn it '
    'into a score; build a small tree around it.',
    'PHYSICS ARBITER (timing / switch budget): only two switches are allowed, so reason about WHEN handing over to M2 '
    '(and back) pays off: time-to-contact vs time-to-goal, blocker / gate geometry, wall room, M2 base phase.',
    'PHYSICS + DATA: find with the statistics tools which geometric combinations make CPS-NN prefer each expert, then encode '
    'that combination as a physically meaningful define_program and build a compact tree.',
    'REPAIR: start from the incumbent (or best rule so far), use critical states / failure snippets to detect what it gets '
    'wrong, and add overriding branches (physics programs allowed).',
]


def patch():
    M.FEATURES[D] = list(NAMES)
    M.DERIVED_DOC = {}                       # no Gym derived features in this domain
    LB.LIB.setdefault(D, {})
    M.REMOTE = REMOTE
    M.RPY = (f'LLM_RULE_OLD_ROOT={REMOTE}/old LLM_RULE_DOMAINS={D} PYTHONDONTWRITEBYTECODE=1 nice -n 5 '
             + os.environ.get('LLM_RULE_REMOTE_PYTHON', 'python') + ' -B')
    M.field_notes = lambda d: FIELD_NOTES
    L5.phys_text = lambda d: CAR_PHYS
    L5.SYSTEM_M = SYSTEM_V2D8
    L5.FOCUS = FOCUS_V2D8
    LB.FEATURE_NOTE = FEATURE_NOTE_V2D8


def prepare_run(lab_cls, a):
    """Copy the v2d8 reference packs into the run (Lab's own copier only knows 3d/aero file names)."""
    run = HERE / 'llm_runs' / a.run_id; (run / 'packs').mkdir(parents=True, exist_ok=True)
    if (run / 'packs' / 'reference.json').exists():
        return
    stub = lab_cls.__new__(lab_cls); stub.a = a
    stub.ssh = ['ssh', '-i', os.environ.get('LLM_RULE_SSH_KEY', ''), '-p', str(a.port), '-o', 'BatchMode=yes', os.environ.get('LLM_RULE_SSH_HOST', '')]
    stub.scp = ['scp', '-q', '-i', os.environ.get('LLM_RULE_SSH_KEY', ''), '-P', str(a.port)]
    src = f'{REMOTE}/llm_runs/medium_protocol/packs'
    stub.remote(f'mkdir -p {REMOTE}/llm_runs/{a.run_id} && cp -rn {src} {REMOTE}/llm_runs/{a.run_id}/')
    stub.get(f'{src}/v2d8_dev_teacher.npz', run / 'packs' / 'v2d8_dev_teacher.npz')
    if not (HERE / 'packs' / 'v2d8_teacher_train.npz').exists():
        stub.get(f'{src}/v2d8_teacher_train.npz', HERE / 'packs' / 'v2d8_teacher_train.npz')
    stub.get(f'{src}/reference.json', run / 'packs' / 'reference.json')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-id', required=True)
    ap.add_argument('--model', default='claude', choices=list(L5.MODELS)); ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--ablate', default=None, choices=[None] + list(L5.ABLATIONS)); ap.add_argument('--port', type=int, default=17880)
    ap.add_argument('--workers', type=int, default=40); ap.add_argument('--top', type=int, default=3)
    a = ap.parse_args(); a.domains = D
    patch(); M.LIMITS.update(L5.LIMITS)
    prepare_run(L5.Lab, a)
    L5.Lab(a).main()


if __name__ == '__main__':
    main()
