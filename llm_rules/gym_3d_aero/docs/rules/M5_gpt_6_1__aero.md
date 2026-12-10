# GPT-6.1: aero frozen rule

Rule ID: `M5_gpt_6_1__aero`

Selected candidate: `aero_r0_k10`

Current paper SDRL-Rule: **false**

Policy SHA-256: `9e44eb8be8964d4b7e783dbefb7b7ef40e9fc94fb1d578fba2cac7da2fdd40ed`

Original frozen-file SHA-256: `7cd4bca4d2728206862849421379ace91621432e57f37b20c93838b2a00c60cb`

## Decision structure

Action 0 selects Pure; action 1 selects Residual. The snippets below transcribe the frozen conditions without changing thresholds. Feature names refer to the formula programs below or the base input schema.

Conditions are checked in the listed order. The first matching row wins; otherwise the default action is used.

```python
if (ppo_floor_4s_m < 200) and (pn_floor_4s_m > 400):
    return 1  # Residual (1)
elif (pn_floor_4s_m < 200) and (ppo_floor_4s_m > 400):
    return 0  # Pure (0)
elif (p1_evasion_gain_m < -25) and (p2_evasion_gain_m < -25) and (pn_residual_norm < 0.3) and (threat_tgo_s < 10):
    return 1  # Residual (1)
elif (max_pursuer_closing > 0.65) and (delta_u0 <= 0.7):
    return 0  # Pure (0)
elif (p1_evasion_gain_m > 40) and (p2_evasion_gain_m >= -10) and (linear_miss_m < 200) and (delta_u0 <= 0.7):
    return 0  # Pure (0)
elif (p2_evasion_gain_m > 40) and (p1_evasion_gain_m >= -10) and (linear_miss_m < 200) and (delta_u0 <= 0.7):
    return 0  # Pure (0)
elif (goal_tracking_advantage < 0) and (goal_time_to_go >= 0.8) and (max_pursuer_closing <= 0) and (pure_norm < 0.6):
    return 0  # Pure (0)
else:
    return 1  # Residual (1)
```

## Structure counts

```json
{
  "kind": "table",
  "rules": 7,
  "conditions": 22,
  "decision_features": 12
}
```

`decision_features` counts distinct features used in split/row conditions. It does not count all temporary variables, all defined programs, or raw-input dependencies.

## Complete custom feature definitions

Programs execute assignments in order and return the last assignment. A formula string returns its expression value. Definitions are preserved even if a frozen policy does not reference all of them. The runtime, rather than Python built-in eval, defines numeric behavior.

### `goal_tracking_advantage`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
cg = maximum(-400*goal_radial_velocity_scaled,0)
ay = clip((3*cg*0.1*(-sin(th)*cos(ps)*goal_los_rate_x_scaled-sin(th)*sin(ps)*goal_los_rate_y_scaled+cos(th)*goal_los_rate_z_scaled)+9.81*cos(th))/100,-available_accel0_scaled,available_accel0_scaled)
az = clip(3*cg*0.1*(sin(ps)*goal_los_rate_x_scaled-cos(ps)*goal_los_rate_y_scaled)/100,-available_accel1_scaled,available_accel1_scaled)
err0 = (clip(pure_u0,-available_accel0_scaled,available_accel0_scaled)-ay)**2+(clip(pure_u1,-available_accel1_scaled,available_accel1_scaled)-az)**2
err1 = (clip(pn_residual_u0,-available_accel0_scaled,available_accel0_scaled)-ay)**2+(clip(pn_residual_u1,-available_accel1_scaled,available_accel1_scaled)-az)**2
adv = err0-err1
return adv
```

### `linear_miss_m`

```python
s1 = (400*p1_radial_velocity_scaled)**2+(1000*p1_distance_scaled*p1_los_rate_norm)**2
s2 = (400*p2_radial_velocity_scaled)**2+(1000*p2_distance_scaled*p2_los_rate_norm)**2
t1 = clip(-4000000*p1_distance_scaled*p1_radial_velocity_scaled/maximum(s1,1),0,30)
t2 = clip(-4000000*p2_distance_scaled*p2_radial_velocity_scaled/maximum(s2,1),0,30)
m1 = sqrt(maximum((10000*p1_distance_scaled)**2+8000000*p1_distance_scaled*p1_radial_velocity_scaled*t1+s1*t1**2,0))
m2 = sqrt(maximum((10000*p2_distance_scaled)**2+8000000*p2_distance_scaled*p2_radial_velocity_scaled*t2+s2*t2**2,0))
miss = minimum(m1,m2)
return miss
```

### `p1_evasion_gain_m`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
vx = 400*p1_radial_velocity_scaled*p1_los_x+1000*p1_distance_scaled*p1_los_rate_x_scaled
vy = 400*p1_radial_velocity_scaled*p1_los_y+1000*p1_distance_scaled*p1_los_rate_y_scaled
vz = 400*p1_radial_velocity_scaled*p1_los_z+1000*p1_distance_scaled*p1_los_rate_z_scaled
v2 = maximum(vx**2+vy**2+vz**2,1)
t = clip(-4000000*p1_distance_scaled*p1_radial_velocity_scaled/v2,0,20)
h = minimum(t,2)
lag = 0.2*h-0.04*(1-exp(-h/0.2))
k = 0.5*h**2-lag
mx = 10000*p1_distance_scaled*p1_los_x+vx*t
my = 10000*p1_distance_scaled*p1_los_y+vy*t
mz = 10000*p1_distance_scaled*p1_los_z+vz*t
c0 = 100*clip(pure_u0,-available_accel0_scaled,available_accel0_scaled)
c1 = 100*clip(pure_u1,-available_accel1_scaled,available_accel1_scaled)
r0 = 100*clip(pn_residual_u0,-available_accel0_scaled,available_accel0_scaled)
r1 = 100*clip(pn_residual_u1,-available_accel1_scaled,available_accel1_scaled)
ax0 = (-sin(th)*cos(ps))*(c0*k+100*accel_channel0_scaled*lag)+sin(ps)*(c1*k+100*accel_channel1_scaled*lag)
ay0 = (-sin(th)*sin(ps))*(c0*k+100*accel_channel0_scaled*lag)-cos(ps)*(c1*k+100*accel_channel1_scaled*lag)
az0 = cos(th)*(c0*k+100*accel_channel0_scaled*lag)-0.5*9.81*h**2
ax1 = (-sin(th)*cos(ps))*(r0*k+100*accel_channel0_scaled*lag)+sin(ps)*(r1*k+100*accel_channel1_scaled*lag)
ay1 = (-sin(th)*sin(ps))*(r0*k+100*accel_channel0_scaled*lag)-cos(ps)*(r1*k+100*accel_channel1_scaled*lag)
az1 = cos(th)*(r0*k+100*accel_channel0_scaled*lag)-0.5*9.81*h**2
dot0 = (ax0*vx+ay0*vy+az0*vz)/v2
dot1 = (ax1*vx+ay1*vy+az1*vz)/v2
m0 = sqrt((mx-ax0+dot0*vx)**2+(my-ay0+dot0*vy)**2+(mz-az0+dot0*vz)**2)
m1 = sqrt((mx-ax1+dot1*vx)**2+(my-ay1+dot1*vy)**2+(mz-az1+dot1*vz)**2)
gain = where(p1_radial_velocity_scaled<0,m0-m1,0)
return gain
```

### `p2_evasion_gain_m`

```python
th = theta_over_pi*pi
ps = psi_over_pi*pi
vx = 400*p2_radial_velocity_scaled*p2_los_x+1000*p2_distance_scaled*p2_los_rate_x_scaled
vy = 400*p2_radial_velocity_scaled*p2_los_y+1000*p2_distance_scaled*p2_los_rate_y_scaled
vz = 400*p2_radial_velocity_scaled*p2_los_z+1000*p2_distance_scaled*p2_los_rate_z_scaled
v2 = maximum(vx**2+vy**2+vz**2,1)
t = clip(-4000000*p2_distance_scaled*p2_radial_velocity_scaled/v2,0,20)
h = minimum(t,2)
lag = 0.2*h-0.04*(1-exp(-h/0.2))
k = 0.5*h**2-lag
mx = 10000*p2_distance_scaled*p2_los_x+vx*t
my = 10000*p2_distance_scaled*p2_los_y+vy*t
mz = 10000*p2_distance_scaled*p2_los_z+vz*t
c0 = 100*clip(pure_u0,-available_accel0_scaled,available_accel0_scaled)
c1 = 100*clip(pure_u1,-available_accel1_scaled,available_accel1_scaled)
r0 = 100*clip(pn_residual_u0,-available_accel0_scaled,available_accel0_scaled)
r1 = 100*clip(pn_residual_u1,-available_accel1_scaled,available_accel1_scaled)
ax0 = (-sin(th)*cos(ps))*(c0*k+100*accel_channel0_scaled*lag)+sin(ps)*(c1*k+100*accel_channel1_scaled*lag)
ay0 = (-sin(th)*sin(ps))*(c0*k+100*accel_channel0_scaled*lag)-cos(ps)*(c1*k+100*accel_channel1_scaled*lag)
az0 = cos(th)*(c0*k+100*accel_channel0_scaled*lag)-0.5*9.81*h**2
ax1 = (-sin(th)*cos(ps))*(r0*k+100*accel_channel0_scaled*lag)+sin(ps)*(r1*k+100*accel_channel1_scaled*lag)
ay1 = (-sin(th)*sin(ps))*(r0*k+100*accel_channel0_scaled*lag)-cos(ps)*(r1*k+100*accel_channel1_scaled*lag)
az1 = cos(th)*(r0*k+100*accel_channel0_scaled*lag)-0.5*9.81*h**2
dot0 = (ax0*vx+ay0*vy+az0*vz)/v2
dot1 = (ax1*vx+ay1*vy+az1*vz)/v2
m0 = sqrt((mx-ax0+dot0*vx)**2+(my-ay0+dot0*vy)**2+(mz-az0+dot0*vz)**2)
m1 = sqrt((mx-ax1+dot1*vx)**2+(my-ay1+dot1*vy)**2+(mz-az1+dot1*vz)**2)
gain = where(p2_radial_velocity_scaled<0,m0-m1,0)
return gain
```

### `pn_floor_4s_m`

```python
th = theta_over_pi*pi
v = 200*speed_scaled
h0 = 2500+10000*altitude_error_scaled
ay = 100*(clip(pn_residual_u0,-available_accel0_scaled,available_accel0_scaled)*0.95+accel_channel0_scaled*0.05)
q = (ay-9.81*cos(th))/maximum(v,1)
qe = where(abs(q)<0.00001,0.00001,q)
dh4 = where(abs(q)<0.00001,4*v*sin(th),v*(cos(th)-cos(th+4*q))/qe)
tc = clip(-th/qe,0,4)
dhc = where(abs(q)<0.00001,tc*v*sin(th),v*(cos(th)-cos(th+tc*q))/qe)
floor = h0+minimum(0,minimum(dh4,dhc))
return floor
```

### `ppo_floor_4s_m`

```python
th = theta_over_pi*pi
v = 200*speed_scaled
h0 = 2500+10000*altitude_error_scaled
ay = 100*(clip(pure_u0,-available_accel0_scaled,available_accel0_scaled)*0.95+accel_channel0_scaled*0.05)
q = (ay-9.81*cos(th))/maximum(v,1)
qe = where(abs(q)<0.00001,0.00001,q)
dh4 = where(abs(q)<0.00001,4*v*sin(th),v*(cos(th)-cos(th+4*q))/qe)
tc = clip(-th/qe,0,4)
dhc = where(abs(q)<0.00001,tc*v*sin(th),v*(cos(th)-cos(th+tc*q))/qe)
floor = h0+minimum(0,minimum(dh4,dhc))
return floor
```

### `threat_tgo_s`

```python
return 25*minimum(p1_time_to_go,p2_time_to_go)
```

## Sources

- [Exact individual JSON](../../rules/M5_gpt_6_1__aero.json)
- [Original frozen file](../../frozen/M5_gpt_6_1/frozen.json)
- [Input schema and numeric behavior](../input_schema.md)
- [Python reference runtime](../../runtime/rule_runtime.py)
