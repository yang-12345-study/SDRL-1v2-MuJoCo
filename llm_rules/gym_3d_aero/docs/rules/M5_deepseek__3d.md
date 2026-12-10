# DeepSeek-v4.1-flash: 3d frozen rule

Rule ID: `M5_deepseek__3d`

Selected candidate: `3d_r0_k8`

Current paper SDRL-Rule: **false**

Policy SHA-256: `98cc4531798245e20c23c598dd4451209623493b7dedc9d94b235830a4f33e1f`

Original frozen-file SHA-256: `c0ac7f359c5e9d677869b2147969d9ddc15b4c1781bd91081cbcbbd77e1ae0be`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

```mermaid
flowchart TD
    n0{"pn_adv &lt;= -50"}
    n1["Pure (0)"]
    n2{"pure_norm &gt;= 1.2"}
    n3["Residual (1)"]
    n4{"min_pursuer_distance &gt;= 0.27"}
    n5["Residual (1)"]
    n6{"cmd_gap &lt;= 0.0"}
    n7["Pure (0)"]
    n8["Residual (1)"]
    n6 -->|True| n7
    n6 -->|False| n8
    n4 -->|True| n5
    n4 -->|False| n6
    n2 -->|True| n3
    n2 -->|False| n4
    n0 -->|True| n1
    n0 -->|False| n2
```

```python
if pn_adv <= -50:
    return 0  # Pure (0)
else:
    if pure_norm >= 1.2:
        return 1  # Residual (1)
    else:
        if min_pursuer_distance >= 0.27:
            return 1  # Residual (1)
        else:
            if cmd_gap <= 0.0:
                return 0  # Pure (0)
            else:
                return 1  # Residual (1)
```

## Structure counts

```json
{
  "kind": "tree",
  "splits": 4,
  "leaves": 5,
  "depth": 4,
  "decision_features": 4
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `cmd_gap`

```python
return pure_norm - pn_residual_norm
```

### `pn_adv`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
e0x = -sin(th)*cos(ps)
e0y = cos(th)
e0z = sin(th)*sin(ps)
e1x = sin(ps)
e1z = cos(ps)
px = 100*pure_u0*e0x+100*pure_u1*e1x
py = 100*pure_u0*e0y
pz = 100*pure_u0*e0z+100*pure_u1*e1z
nx = 100*pn_residual_u0*e0x+100*pn_residual_u1*e1x
ny = 100*pn_residual_u0*e0y
nz = 100*pn_residual_u0*e0z+100*pn_residual_u1*e1z
r1x = 10000*p1_distance_scaled*p1_los_x
r1y = 10000*p1_distance_scaled*p1_los_y
r1z = 10000*p1_distance_scaled*p1_los_z
v1x = 400*p1_radial_velocity_scaled*p1_los_x+1000*p1_distance_scaled*p1_los_rate_x_scaled
v1y = 400*p1_radial_velocity_scaled*p1_los_y+1000*p1_distance_scaled*p1_los_rate_y_scaled
v1z = 400*p1_radial_velocity_scaled*p1_los_z+1000*p1_distance_scaled*p1_los_rate_z_scaled
r2x = 10000*p2_distance_scaled*p2_los_x
r2y = 10000*p2_distance_scaled*p2_los_y
r2z = 10000*p2_distance_scaled*p2_los_z
v2x = 400*p2_radial_velocity_scaled*p2_los_x+1000*p2_distance_scaled*p2_los_rate_x_scaled
v2y = 400*p2_radial_velocity_scaled*p2_los_y+1000*p2_distance_scaled*p2_los_rate_y_scaled
v2z = 400*p2_radial_velocity_scaled*p2_los_z+1000*p2_distance_scaled*p2_los_rate_z_scaled
mp = minimum(minimum(sqrt((r1x+v1x-0.5*px)**2+(r1y+v1y-0.5*py)**2+(r1z+v1z-0.5*pz)**2),sqrt((r1x+2*v1x-2*px)**2+(r1y+2*v1y-2*py)**2+(r1z+2*v1z-2*pz)**2)),minimum(sqrt((r1x+3*v1x-4.5*px)**2+(r1y+3*v1y-4.5*py)**2+(r1z+3*v1z-4.5*pz)**2),minimum(sqrt((r2x+v2x-0.5*px)**2+(r2y+v2y-0.5*py)**2+(r2z+v2z-0.5*pz)**2),sqrt((r2x+2*v2x-2*px)**2+(r2y+2*v2y-2*py)**2+(r2z+2*v2z-2*pz)**2))))
mp2 = minimum(mp,sqrt((r2x+3*v2x-4.5*px)**2+(r2y+3*v2y-4.5*py)**2+(r2z+3*v2z-4.5*pz)**2))
mn = minimum(minimum(sqrt((r1x+v1x-0.5*nx)**2+(r1y+v1y-0.5*ny)**2+(r1z+v1z-0.5*nz)**2),sqrt((r1x+2*v1x-2*nx)**2+(r1y+2*v1y-2*ny)**2+(r1z+2*v1z-2*nz)**2)),minimum(sqrt((r1x+3*v1x-4.5*nx)**2+(r1y+3*v1y-4.5*ny)**2+(r1z+3*v1z-4.5*nz)**2),minimum(sqrt((r2x+v2x-0.5*nx)**2+(r2y+v2y-0.5*ny)**2+(r2z+v2z-0.5*nz)**2),sqrt((r2x+2*v2x-2*nx)**2+(r2y+2*v2y-2*ny)**2+(r2z+2*v2z-2*nz)**2))))
mn2 = minimum(mn,sqrt((r2x+3*v2x-4.5*nx)**2+(r2y+3*v2y-4.5*ny)**2+(r2z+3*v2z-4.5*nz)**2))
out = mn2-mp2
return out
```

## Sources

- [Exact individual JSON](../../rules/M5_deepseek__3d.json)
- [Original frozen file](../../frozen/M5_deepseek/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
