# Claude Fable 5: aero frozen rule

Rule ID: `M5_fable_5__aero`

Selected candidate: `aero_r0_k6`

Current paper SDRL-Rule: **false**

Policy SHA-256: `7ba0cfca8d20c423ed575f5efd95e5ac2d24dc6351da0681e7ea3be72f343781`

Original frozen-file SHA-256: `4166bcf94a243080c8a2d5c64f85a11613d4c6360f6f6622bef889f9fcc9b6d0`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

```mermaid
flowchart TD
    n0{"delta_u0 &gt; 0.41"}
    n1{"pn_residual_norm &gt; 0.4"}
    n2{"p1_los_rate_z_scaled &gt; -0.07"}
    n3["Pure (0)"]
    n4["Residual (1)"]
    n2 -->|True| n3
    n2 -->|False| n4
    n5["Residual (1)"]
    n1 -->|True| n2
    n1 -->|False| n5
    n6{"threat_goal_ratio &gt; 5.4"}
    n7["Residual (1)"]
    n8{"pure_u1 &lt;= -0.49"}
    n9{"delta_u1 &gt; 0.53"}
    n10["Residual (1)"]
    n11["Pure (0)"]
    n9 -->|True| n10
    n9 -->|False| n11
    n12["Pure (0)"]
    n8 -->|True| n9
    n8 -->|False| n12
    n6 -->|True| n7
    n6 -->|False| n8
    n0 -->|True| n1
    n0 -->|False| n6
```

```python
if delta_u0 > 0.41:
    if pn_residual_norm > 0.4:
        if p1_los_rate_z_scaled > -0.07:
            return 0  # Pure (0)
        else:
            return 1  # Residual (1)
    else:
        return 1  # Residual (1)
else:
    if threat_goal_ratio > 5.4:
        return 1  # Residual (1)
    else:
        if pure_u1 <= -0.49:
            if delta_u1 > 0.53:
                return 1  # Residual (1)
            else:
                return 0  # Pure (0)
        else:
            return 0  # Pure (0)
```

## Structure counts

```json
{
  "kind": "tree",
  "splits": 6,
  "leaves": 7,
  "depth": 4,
  "decision_features": 6
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `threat_goal_ratio`

```python
d1 = 10000*p1_distance_scaled
d2 = 10000*p2_distance_scaled
c1 = maximum(-400*p1_radial_velocity_scaled, 1.0)
c2 = maximum(-400*p2_radial_velocity_scaled, 1.0)
tp = minimum(d1/c1, d2/c2)
dg = 10000*goal_distance_scaled
cg = maximum(-400*goal_radial_velocity_scaled, 1.0)
tg = dg/cg
ratio = minimum(tp,120)/maximum(tg,0.1)
return ratio
```

## Sources

- [Exact individual JSON](../../rules/M5_fable_5__aero.json)
- [Original frozen file](../../frozen/M5_fable_5/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
