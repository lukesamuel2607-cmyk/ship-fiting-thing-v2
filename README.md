# Vector Fault v2

[click link play](https://lukesamuel2607-cmyk.github.io/ship-fiting-thing-v2/)

Browser controls: **B** for free fire and **D** for a duel. Click the game once to start.

Vector Fault v2 is a 3D spacecraft combat game with manual thrusters and detachable parts. Sixteen independent jets control translation, pitch, yaw, and roll. If a booster comes off, its four switches go dead and the remaining jets act around a different center of mass.

![Chase view tracking a detached booster in free fire](flight.png)

## Run locally

Install Python 3.12, then run these commands from the project directory in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe game.py
```

On macOS and Linux, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` in place of the Windows executable path.

## Fly

Start with **F2** for free fire. Hold **Space** for one second to break off the target’s starboard booster. Press **C** to inspect the breakup from the tactical camera, then press **F1** to duel an autopilot.

| Keys | Action |
| --- | --- |
| `1`–`0`, `-`, `=`, `U`, `I`, `O`, `P` | Toggle individual thrusters |
| `1` and `2` / `3` and `4` | Accelerate forward / backward |
| `5` and `8` / `6` and `7` | Turn right / left |
| `9` and `=` / `0` and `-` | Pitch up / down |
| `I` and `O` / `U` and `P` | Raise / lower the right side |
| `Space` / `X` | Fire / close all thruster valves |
| `C` / `R` | Switch camera / restart the current match |
| `H` / `Esc` | Flight guide / pause |

The paired commands assume an intact ship. Tap the keys once to open their valves, then tap again to close them. Cutting thrust leaves your current motion intact. Switch to the opposing pair briefly to slow a turn. The chase camera rolls with your ship, and the tactical camera stays aligned to the scene.

## Simulation

- A 120 Hz fixed step integrates linear velocity and world-frame angular momentum. A unit quaternion tracks orientation, and a full body-frame inertia tensor maps angular momentum to angular velocity.
- Thruster moments use each jet’s lever arm about the current center of mass. On breakup, each part inherits its local point velocity and angular velocity. The remaining hull recalculates its inertia using the parallel-axis theorem.
- The fictional pulse cannon adds recoil. Pulses inherit muzzle velocity and use swept sphere tests to find impacts on moving modules. Detached parts can intercept shots and collide with ships.
- The opponent uses feedback to request forces and moments and turns those requests into on/off jet pulses using the same thrusters as the player. Lost modules constrain its controls in the same way.

This is a short-range vacuum model with constant propellant mass, spherical contact bounds, and ellipsoidal mass approximations. Orbital gravity and detailed material failure are outside its scope. The ships are drawn from original polygon meshes with a perspective camera, and the sound effects are generated in code.

`physics.py` contains the simulation and rival pilot, `view.py` draws the scene and instrumentation, and `game.py` handles keyboard input, audio, and timing. Run `python -m unittest -v` to check flight, breakup, and combat under the fixed-step model.
