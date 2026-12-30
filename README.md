<div align="center">

# SoftTwinBench

**Benchmarking Soft Robot Controllers with Vision-Identified Physics Twins**

[![CI](https://github.com/JerryPlain/SoftTwinBench/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/SoftTwinBench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#installation)
[![Simulator](https://img.shields.io/badge/sim-SoMo%20%C2%B7%20PyBullet-2a9d8f)](https://pybullet.org)
[![Controllers](https://img.shields.io/badge/control-PID%20%C2%B7%20MPC%20%C2%B7%20MPPI%20%C2%B7%20PPO%20%C2%B7%20SAC-6f42c1)](#controllers)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/trailer.mp4"><img src="docs/assets/trailer.gif" width="100%" alt="SoftTwinBench trailer: the soft gripper, the identification cameras, tip tracking with a pebble strike, a ball rolled on the fingertips and a ball held by friction"></a>

<sub>Offset-free MPC, whose only model is a twin identified from camera images, drives the simulated soft gripper:
the identification cameras, tip tracking through a pebble strike, a ball rolled on the fingertips, a ball held
by friction alone. Every frame is a simulated SoMo / PyBullet state; the objects are unknown to the controller.
<a href="docs/assets/trailer.mp4">Full video (1080p, 50 fps)</a> &middot; rendered by <code>scripts/render_trailer.py</code>.</sub>

**[Interactive demo](https://jerryplain.github.io/SoftTwinBench/)**: pick any two of the eight controllers, replay their
benchmark runs on the simulator, or draw a path and run them live in your browser.

**[Explained video](https://jerryplain.github.io/SoftTwinBench/#video)**: the project and its methods in three minutes, with a voice.

</div>

---

**Why.** A soft finger bends everywhere at once. It has no joint to read, and no data sheet says how stiff it is.
A controller that plans ahead needs a model all the same, and the one sensor that sees the whole finger is a camera.

**The question.** Can a physics twin identified from nothing but camera images steer a soft gripper as well as a twin
fitted to the true motion? And when two of them differ, is it the twin, or the settings of the controller around it?

**The answer.** It can, once the controller corrects for what the twin gets wrong. With the same tuned settings, the
twins from images track at least as closely as the one fitted to the true motion. How the controller is set matters more
than where its twin comes from: it changes the tracking error 1.5 to 2.8 times, the twin 1.04 to 1.6 times.

SoftTwinBench takes the whole way on a simulated three-finger soft gripper: it **simulates** the gripper, **observes**
it with cameras, **identifies** a mass-spring twin per finger and bending axis, and **benchmarks** eight controllers,
on the simulator itself.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Simulate, observe, identify, control"></p>

| | What | How |
|---|---|---|
| **1&nbsp;Simulate** | the SoMo gripper on PyBullet: three identical fingers (10 segments) or three designs (6, 12, 8) | a 1-45 Hz chirp torque on one bending axis at a time; four virtual cameras render every frame |
| **2&nbsp;Observe** | three ways to track the fingers | simulator keypoints (the reference) &middot; colour markers detected in each view and triangulated &middot; CoTracker3 point tracks of the markers, triangulated |
| **3&nbsp;Identify** | one twin per finger, bending axis and way of tracking | a mass-spring chain $M\ddot{y}+D\dot{y}+Ky=Bu$ fitted by Levenberg-Marquardt; it passes if its stiffness ratio is within 15 % of the design (18 of 18 do) |
| **4&nbsp;Control** | eight controllers that see only the measured tips | no model: PID, gain-scheduled and fuzzy PID &middot; the twin as predictor: MPC, offset-free MPC, MPPI &middot; learned on the marker twin: PPO, SAC; all scored back on SoMo at a 0.2 ms physics step |

## Highlights

- **Twins from pixels.** Colour markers or CoTracker3 point tracks, triangulated from the three side cameras,
  identify every finger's twin; all 18 twins recover the design stiffness ratio within 0.3-13 %.
- **Vision twins control as well as the oracle.** Offset-free MPC on the twin from CoTracker3 tracks within 0.84 mm on
  average (homogeneous gripper) and 0.96 mm (heterogeneous). With the weights tuned for any of the three twins, the
  twins from images are never behind the oracle twin.
- **The twin and the weights, taken apart.** Every twin also runs with every other twin's controller weights. Most of what
  looks like a better twin in a benchmark is a better setting.
- **Eight controllers, one protocol.** PID, two gain-scheduled PIDs, nominal and offset-free MPC,
  MPPI, and PPO / SAC policies trained only on the twin; every controller sees only the measured
  tips and every weight is tuned on the simulator with the same protocol.
- **Faithful to the simulator.** The port of the SoMo data generator reproduces the original
  recordings bit for bit; the benchmark plant runs at a 0.2 ms physics step, where fast-switching
  inputs no longer destabilise the integrator.

## Results

### Identification

<p align="center"><img src="docs/assets/parameter_recovery.png" width="100%" alt="Identified against design stiffness ratio"></p>

<sub>Identified stiffness ratio α<sub>minor</sub> / α<sub>major</sub>, normalised by the structure factor
F(n), over the design ratio, for every finger and supervision channel; the grey band is the ±15 % gate.
(a) Three identical fingers. (b) Three finger designs (A: 6 segments, E: 12, D: 8 and heavier).</sub>

<p align="center"><img src="docs/assets/rollout_frf.png" width="100%" alt="Open-loop rollout and frequency response"></p>

<sub>(a) A twin driven open loop by the recorded chirp torque against the simulator, major axis of the
homogeneous gripper's finger 0 (variance accounted for in the legend). (b) Tip frequency response of the
simulator (from the chirp) and of the twins. The linear twins match the motion but are more damped than the
simulator at resonance, and their static gain is off by up to a factor of two on some axes: errors that a
controller has to absorb.</sub>

### Control on the simulator

<p align="center"><img src="docs/assets/hero.gif" width="100%" alt="Offset-free MPC on a vision-identified twin steering the simulated three-finger soft gripper"></p>

<sub>Offset-free MPC, whose only model is a twin identified from camera images, steers the three fingers of the
simulated soft gripper along phase-shifted ellipses. Left: the SoMo / PyBullet plant, reference paths dashed,
tip trails solid. Right: tip displacement against the reference.</sub>

<p align="center"><img src="docs/assets/benchmark_rmse.png" width="100%" alt="Tracking error of every controller on the four tasks"></p>

<sub>Tip RMSE on the SoMo plant for the four tasks; marker shape is the predictor twin, bars span the three
RL seeds.</sub>

| controller | twin | homogeneous: RMSE | steady-state error | heterogeneous: RMSE | steady-state error | ms / step |
|---|---|:---:|:---:|:---:|:---:|:---:|
| PID | - | 2.74 | 0.01 | 3.48 | 0.03 | 0.03 |
| PID, gain-scheduled | - | 2.42 | 0.01 | 2.95 | 0.03 | 0.06 |
| PID, fuzzy schedule | - | 2.38 | 0.01 | 2.92 | 0.03 | 0.10 |
| MPC | oracle | 5.35 | 1.30 | 7.53 | 6.74 | 3.8 |
| MPC | vision, markers | 4.98 | 0.16 | 8.55 | 6.09 | 3.8 |
| MPC | vision, CoTracker3 | 11.54 | 13.09 | 18.05 | 17.19 | 3.7 |
| **MPC, offset-free** | oracle | 3.14 | 0.05 | 1.59 | 0.07 | 3.6 |
| **MPC, offset-free** | vision, markers | 1.87 | **0.00** | 1.38 | 0.05 | 3.7 |
| **MPC, offset-free** | **vision, CoTracker3** | **0.84** | 0.01 | **0.96** | **0.04** | 3.5 |
| MPPI | oracle | 4.84 | 0.07 | 3.67 | 0.14 | 1.7 |
| MPPI | vision, markers | 4.47 | 0.07 | 3.59 | 0.13 | 1.7 |
| MPPI | vision, CoTracker3 | 3.63 | 0.07 | 2.87 | 0.20 | 1.7 |
| PPO (3 seeds) | vision, markers | 3.17 &plusmn; 0.11 | 0.60 | 4.10 &plusmn; 0.63 | 2.28 | 1.3 |
| SAC (3 seeds) | vision, markers | 4.30 &plusmn; 0.42 | 2.85 | 13.34 &plusmn; 2.10 | 3.43 | 1.5 |

<sub>Tip RMSE in mm averaged over the four tasks; steady-state error in mm on the step task. Every twin runs with the
weights tuned for it, so two rows of the same controller differ in the twin <i>and</i> in the weights; the
<a href="#the-twin-or-the-weights">next section</a> takes them apart. Lengths are in SoMo's scaled simulation units (a finger
is 2 000 mm long); the task amplitudes are 12 mm on the soft axis and 4 mm on the stiff one.</sub>

<p align="center"><img src="docs/assets/benchmark_tracking.png" width="100%" alt="Lissajous tracking on the homogeneous gripper"></p>

<sub>The figure-eight task on the homogeneous gripper. (a) Tip path of finger 0. (b) Tip error over time,
mean over the fingers.</sub>

### The twin or the weights?

In the table, the CoTracker3 twin beats the oracle twin almost fourfold on the homogeneous gripper. A twin from images
cannot be better than one fitted to the true motion, so we ran every twin with the controller weights of every other
twin, and all three with the same weights over a wide range (`scripts/swap_weights.py`).

<p align="center"><img src="docs/assets/weights.png" width="100%" alt="Tracking error of offset-free MPC over the observer gain, one line per twin"></p>

<sub>Offset-free MPC on the SoMo plant, mean over the four tasks. Lines: the three twins with equal weights, over the
gain of the disturbance observer. Large markers: each twin with the weights that were tuned for it, as in the table
above. (a) Three identical fingers. (b) Three finger designs.</sub>

| RMSE in mm | homogeneous, weights of: oracle | markers | CoTracker3 | heterogeneous, weights of: oracle | markers | CoTracker3 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| oracle twin | **3.14** | 1.99 | 1.32 | **1.59** | 1.42 | 1.06 |
| markers twin | 2.97 | **1.87** | 1.25 | 1.55 | **1.38** | 1.02 |
| CoTracker3 twin | 2.33 | 1.38 | **0.84** | 1.53 | 1.34 | **0.96** |

<sub>Down a column, only the twin changes; along a row, only the weights. Bold: the rows of the benchmark table. All
runs: <a href="docs/demo/data/weights.json"><code>docs/demo/data/weights.json</code></a>.</sub>

- **Most of the gap was the weights.** They change the error of one and the same twin 1.5 to 2.8 times; the twin changes it
  1.04 to 1.10 times on the three finger designs and 1.3 to 1.6 times on the identical fingers.
- **Why the tuning was not neutral.** It ran on steps, as for every controller here. On a target that stands still, the
  oracle twin hardly needs a fast observer (1.1 mm with the slowest, 1.0 mm with the fastest), but the CoTracker3 twin does
  (2.4 and 0.5 mm). So only that twin was given a fast one, and on moving targets a fast observer helps every twin.
- **What is left has a reason too.** The CoTracker3 twin believes that a torque bends the finger about 30 % less than the
  other two do, on both grippers, so the same controller pushes harder with it. That pays while the observer is fast; with
  a slow one, the same twin is the worst of the three.
- **The room above the benchmark.** With one set of weights for all (input weight 1, observer gain 1), the three twins
  track within 0.7 to 1.2 mm, 2.4 to 5 times closer than PID. At gain 3 the motors begin to tremble on the three designs.

### What this says

- **A twin from images is enough for control, if the controller corrects for offsets.** Nominal MPC inherits
  the twin's gain error as a steady-state error (13-17 mm for the CoTracker3 twin). The offset-free observer removes
  it, and the twins from images then track at least as closely as the oracle twin with the same weights.
- **Compare models under equal settings, and tune on the kind of motion you score.** A benchmark that tunes every model
  separately ranks the tuning as well.
- **Identification error is not control error.** The CoTracker3 twin has the largest stiffness-ratio errors on two finger
  designs and the lowest open-loop fit, and is still not behind in closed loop.
- **Policies trained only on the twin transfer.** PPO stays within about 1 mm of the PID baselines on
  both grippers; SAC transfers to the identical fingers but not as well to the three different designs.
- **Sampling-based MPC (MPPI) needs half the compute of offset-free MPC and does not beat PID clearly:** 3.6-4.8 mm
  against 2.7 mm on the identical fingers, 2.9-3.7 mm against 3.5 mm on the three designs.

## The twin

Each bending axis of a finger is a chain of $n$ point masses (the backbone), clamped at the palm:

$$
M\ddot{y} + D\dot{y} + Ky = B\,u, \qquad M = m I,\quad K = J^\top \mathrm{diag}(\alpha)\,J,\quad D = \gamma K,\quad B = b\,e_1 ,
$$

where $J$ is the discrete curvature operator, $\alpha$ the joint stiffness, $\gamma$ a Rayleigh
damping and $b$ the actuator gain. A finger has two such chains, the soft *major* and the stiff
*minor* axis, sharing $m$ and $\gamma$; a gripper stacks its fingers. Everything a controller
needs, $(A_d, B_d, C_\text{tip})$, follows from an exact zero-order-hold discretisation.

**Identification.** The major axis is fitted on a major-only chirp (Levenberg-Marquardt over
$\alpha, \gamma, b$), then the minor axis on a minor-only chirp with $\gamma$ shared. Absolute
$\alpha$ depends on the discretisation, so a twin is judged on the **anchor-free stiffness ratio**
$\alpha_\text{minor}/\alpha_\text{major}$, which equals the true joint-stiffness ratio times a
structure factor $F(n)$ measured once per segment count. A twin passes when that ratio is within
15 % of the design. Three channels supervise the fit: simulator keypoints (*oracle*), colour markers
detected and triangulated in the three side cameras (*markers*; the fourth looks down and does not see them), and
CoTracker3 point tracks of the same markers (*CoTracker3*).

## Controllers

| Controller | Model | Sees | Notes |
|---|---|---|---|
| **PID** | none | tip | one loop per finger and axis, tuned on the plant |
| **PID-GS** / **PID-fuzzy** | none | tip | gains scheduled on the reference magnitude: nearest knot / Takagi-Sugeno interpolation; bumpless integral |
| **MPC** | twin | tip | condensed QP (OSQP), LQR terminal cost, Kalman observer; its steady-state error exposes the twin's gain error |
| **MPC-OF** | twin | tip | offset-free MPC: an output-disturbance observer removes the gain error |
| **MPPI** | twin | tip | sampling-based MPC (256 rollouts), same cost and observer as MPC-OF |
| **PPO** / **SAC** | twin | tip | policies trained only on the twin (randomised references, &plusmn;25 % gain randomisation), never on the plant |

Every twin-based controller runs once per predictor twin (oracle, markers, CoTracker3), and offset-free MPC also with
the weights of the other twins, so the benchmark measures what a twin is worth for control.

<details>
<summary><b>Benchmark protocol</b></summary>

- **Plant.** The SoMo gripper in PyBullet at a 0.2 ms physics step and a 20 ms control period. The
  recordings the twins are identified on use the generator's 1 ms step; on smooth inputs both agree
  within a few percent of the tip range, but at 1 ms the light 12-segment finger becomes numerically
  unstable under fast-switching torques.
- **Tasks.** A step of (12, 0) mm for 8 s; ellipses at 0.1 Hz (20 s) and 0.4 Hz (10 s); a figure-eight
  at (0.15, 0.30) Hz (20 s). Every finger tracks the same target from rest, each in its own frame.
- **Scores.** Tip RMSE over all control steps; steady-state error as the mean error over the final
  second of the step task. The error at step k is the tip after the k-th input against the reference
  at k.
- **Tuning.** On the plant, with one protocol for all: each axis on its own step, a cost on error and
  error rate, saturated rollouts rejected, coordinate descent. PID gains per finger, axis and schedule
  knot; MPC-OF (input weight, disturbance-observer gain) and MPPI (temperature, noise) once per
  predictor twin. The tuned values are in [`configs/tuned`](configs/tuned).
- **Reinforcement learning.** One policy per distinct finger, trained on that finger's twin only:
  PPO for 10 M steps and SAC for 1 M steps, three seeds each. Observation: reference preview, measured
  tip, its two last increments, a leaky error integral and the previous action. Every episode draws a
  random reference (steps, sines, figure-eights) and scales the twin's input gains by &plusmn;25 %.
</details>

## Installation

```bash
git clone https://github.com/JerryPlain/SoftTwinBench.git && cd SoftTwinBench
python -m venv .venv && source .venv/bin/activate        # Python 3.10 or newer
pip install -e ".[control,rl,dev]"
pytest                                                   # 80 tests, no data needed
```

The CoTracker3 front-end additionally needs PyTorch on a GPU and the
[co-tracker](https://github.com/facebookresearch/co-tracker) package.

## Usage

The identified twins ship in [`twins/`](twins) and the tuned controller weights in
[`configs/tuned/`](configs/tuned), so the benchmark runs directly:

```bash
python scripts/benchmark.py --plant somo --gripper homo --out results/benchmark      # every controller
python scripts/benchmark.py --plant twin --gripper hetero --out results/benchmark    # a twin as the plant
python scripts/plot_benchmark.py results/benchmark --plant somo --gripper homo hetero
python scripts/swap_weights.py --jobs 12 --out results/weights                       # the twin or the weights? 1.5 CPU hours
python scripts/plot_weights.py results/weights/weights.json --benchmark results/benchmark --out figures
```

<details>
<summary><b>Simulate and identify</b></summary>

```bash
python scripts/generate_dataset.py identification --jobs 8         # chirp recordings with frames
python scripts/observe_markers.py --data-root data --obs observations \
    --recordings homo_f0_mt2_major homo_f0_mt2_minor              # colour markers, CPU
python scripts/track_markers_cotracker.py --data-root data --obs observations \
    --recordings homo_f0_mt2_major --fmaps-chunk 64 --amp fp16     # CoTracker3, GPU
python scripts/fit_twins.py --data-root data --obs observations --out out/twins --reference twins
python scripts/plot_identification.py --twins twins --data-root data --obs observations --out figures
```
</details>

<details>
<summary><b>Tune, train and render</b></summary>

```bash
python scripts/tune_pid.py --plant somo --gripper homo --jobs 6 --out configs/tuned
python scripts/tune_mpc.py --plant somo --gripper homo --twin vision_fm \
    --controller MPC-OF --params lam q_d --out configs/tuned
python scripts/tune_mpc.py --plant somo --gripper homo --twin vision_fm \
    --controller MPPI --params temperature sigma --out configs/tuned \
    --config configs/benchmark.yaml configs/tuned/MPC-OF_vision_fm_somo_homo.yaml
python scripts/train_rl.py --gripper homo --algo PPO --seed 0      # policies under runs/rl
EGL_PLATFORM=surfaceless python scripts/render_hero.py \
    --config configs/benchmark.yaml configs/tuned/MPC-OF_vision_classic_somo_homo.yaml
pip install -e ".[render]"                                          # ffmpeg for the trailer
python scripts/render_trailer.py --workers 16                       # CPU; on a GPU node: --renderer gl
python scripts/export_web_demo.py --benchmark results/benchmark --policies runs/rl   # the web demo's data
```

Rendering uses PyBullet's OpenGL renderer through EGL; Mesa's software rasteriser works without a GPU.
</details>

## Repository layout

```
SoftTwinBench/
├── src/softtwinbench/
│   ├── sim/          # SoMo gripper: specs, assembly, excitation, generator, recorder, plant, scene with objects
│   ├── identify/     # cameras, colour markers, CoTracker3, trust checks, twin fitting, evaluation
│   ├── twin/         # the mass-spring chain, finger and gripper twins, JSON I/O
│   ├── control/      # tasks, PID, MPC, MPPI, RL, tuning, metrics, benchmark builder
│   └── viz/          # figure style
├── configs/          # grippers, fingers, datasets, identification, benchmark, tuned weights
├── twins/            # the 18 identified finger twins and 6 gripper twins
├── scripts/          # one entry point per step (see Usage)
├── tests/
└── docs/assets/      # README figures
```

## Citation

If you use SoftTwinBench or build on its ideas, please cite it:

```bibtex
@software{zhou2026softtwinbench,
  author = {Zhou, Shijie},
  title = {{SoftTwinBench}: Benchmarking Soft Robot Controllers with Vision-Identified Physics Twins},
  url = {https://github.com/JerryPlain/SoftTwinBench},
  year = {2026},
}
```

If you cite it, a ⭐ on this repository would be much appreciated. GitHub's **Cite this repository** button
(from [`CITATION.cff`](CITATION.cff)) gives the same reference in other formats.

## License

MIT, see [LICENSE](LICENSE). `src/softtwinbench/sim/somo/` is a trimmed, patched copy of the SoMo
continuum-manipulator framework, which is released into the public domain (Unlicense).
