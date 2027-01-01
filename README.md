<div align="center">

# SoftTwinBench

**Benchmarking Soft Robot Controllers with Vision-Identified Physics Twins**

[![CI](https://github.com/JerryPlain/SoftTwinBench/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/SoftTwinBench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#installation)
[![Simulator](https://img.shields.io/badge/sim-SoMo%20%C2%B7%20PyBullet-2a9d8f)](https://pybullet.org)
[![Controllers](https://img.shields.io/badge/control-PID%20%C2%B7%20MPC%20%C2%B7%20MPPI%20%C2%B7%20PPO%20%C2%B7%20SAC-6f42c1)](#c-controllers)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/trailer.mp4"><img src="docs/assets/trailer.gif" width="100%" alt="The simulated soft gripper: the images of the identification cameras, the fingertips following a path while a pebble hits one finger, a ball rolled on the fingertips, and a ball held by friction"></a>

<sub>Offset-free model predictive control (MPC) moves the simulated gripper. A pebble hits one finger, a ball is rolled on the
fingertips, and another ball is held by friction. The only model of the controller is a twin that was identified from camera
images, and it has no information about these objects. Every frame is a simulated state (SoMo / PyBullet).
<a href="docs/assets/trailer.mp4">Full video (1080p, 50 fps)</a>, rendered by <code>scripts/render_trailer.py</code>.</sub>

**[Interactive demo](https://jerryplain.github.io/SoftTwinBench/)** &nbsp;&middot;&nbsp; **[Explained video](https://jerryplain.github.io/SoftTwinBench/#video)**

<sub>The demo compares any two of the eight controllers, on their benchmark runs or live in the browser on a path that you draw.
The video explains the project and its methods in three minutes.</sub>

</div>

---

Soft robot fingers bend along their whole length. This makes them hard to control, because they have no joints whose position
could be measured, and no data sheet says how stiff they are. A controller that plans ahead nevertheless needs a model that
predicts how a finger will move.

In this project, such a model is made from camera images. We simulate a gripper with three soft fingers, shake the fingers with
their motors, and film them. Then we fit a simple model of masses and springs to the motion in the images. Such a model of one
particular system is called a *physics twin*. Eight controllers, from PID to reinforcement learning, then have to move the
fingertips along given paths, and we measure how far the fingertips are off.

- **A twin from images is good enough for control if the controller corrects for its errors.** A method that does this is
  *offset-free* model predictive control. On a gripper with three identical fingers, its average error is 0.84 mm, while a PID
  controller, which uses no model, has 2.74 mm.
- **The tuning matters more than the source of the twin.** Changing the tuned parameters of the controller changes the error by
  a factor of 1.5 to 2.8. Changing the twin changes it by a factor of 1.04 to 1.6.

All experiments run in simulation, on [SoMo](https://github.com/GrauleM/somo), a simulator for soft robots that is based on
[PyBullet](https://pybullet.org).

## Motivation

A controller without a model can only react to the error that it measures. PID is such a controller, and it is always late when
the target moves. On the gripper with three identical fingers, the delay is 0.2 to 0.4 seconds. A controller with a model can plan
ahead and avoid this delay, but then its plans contain the errors of the model.

For a soft finger, the model has to be found by measuring how the finger moves. Cameras are suited to this because they see the
whole finger. The result still contains errors, because the tracking is not exact and because the model has to be much simpler
than the finger. SoftTwinBench measures how much these errors matter once a controller uses the model.

## Method

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="Pipeline in three parts. a: the motors shake the three fingers with a torque of rising frequency, cameras film the coloured marks, which are found by colour or followed by CoTracker3, and triangulation gives their positions in space. b: a chain of masses and springs is fitted to each of the three motions, which gives the oracle, the markers and the CoTracker3 twin. c: one control step of MPC, offset-free MPC, MPPI, PPO, SAC and the PID controllers, with their formulas and the path of one fingertip."></p>

<sub>The gripper is filmed while its motors shake it (a), a twin is fitted to the motion in the images (b), and eight controllers, five with the twin and three without, move the fingertips (c).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

All curves, camera pictures and numbers come from our runs on the simulated gripper.

- **(a)** The motors shake the fingers with a torque whose frequency rises, and virtual cameras film the coloured marks on them. We follow the marks in two ways, by their colour and with the point tracker CoTracker3, and triangulate them from the three side cameras (drawn closer than they are). The simulator also gives the true motion, which serves as a reference.
- **(b)** A twin is a chain of point masses and springs that receives the same torque *u*. The stiffness &alpha;, the damping &gamma; and the motor gain *b* are fitted until the twin moves like the finger (Levenberg-Marquardt). Each of the three motions gives one twin. The curves show the ninth mass of finger 1 during the first two seconds. Where no two cameras see the marks, the coloured curve has gaps. The fitted stiffness ratio of the two bending axes is compared with the design of the finger, and a twin may be at most 15 % off.
- **(c)** The same step of the fast ellipse for every controller, each in its own run. The small maps show the path of one fingertip, where it should go (dashed), and what the controller uses to choose the torque: the plan of the next 0.4 s (MPC, MPPI), the coming part of the reference (PPO) or only the present error (PID). MPC believes that the fingertip is already on the path, because its twin is not exact. Offset-free MPC (MPC-OF) estimates this difference *d&#770;* and plans from the right place. Motions of the gripper are drawn 25 times larger.

</details>

### (a) Filming the gripper

SoMo builds a soft finger from rigid segments that are connected by springs. Each finger can bend in two directions, a soft one
(the *major axis*) and a stiff one (the *minor axis*). We use two grippers. The *homogeneous* gripper has three identical fingers,
and the *heterogeneous* gripper has three different ones.

The recordings have to show how a finger responds at every speed. The motors therefore apply a *chirp*, a torque that swings back
and forth faster and faster, from 1 to 45 Hz. Three cameras at the sides film small coloured markers on the fingers. We find the
markers either by their colour, separately in every image, or with [CoTracker3](https://github.com/facebookresearch/co-tracker), a
neural network that follows points through a video. The position of a marker in space is the point that lies closest to the lines
of sight from the cameras, which is called *triangulation*.

The simulator also provides the true motion of the fingers, which serves as a reference. Every finger therefore gets three twins:

| Twin | Fitted to | Name in the figures and the demo | Name in the code |
|---|---|---|---|
| **oracle** | the true motion | oracle, true motion | `oracle` |
| **markers** | the markers, found by their colour | vision-classic, classic, colour markers | `vision_classic` |
| **CoTracker3** | the markers, followed by CoTracker3 | vision-FM, FM, CoTracker3, point tracks | `vision_fm` |

### (b) Fitting a twin

A controller that plans ahead evaluates the model many times in every control step, and there are 50 control steps per second. The
model must therefore be simple. We describe each axis of a finger by a chain of point masses, which are connected by springs and
clamped at the palm:

```math
M\ddot{y} + D\dot{y} + Ky = B\,u
```

Here, $y$ contains the sideways displacements of the masses, and $u$ is the torque of the motor. Three properties are unknown: the
stiffness $\alpha$ of the joints, the damping $\gamma$, and the gain $b$ of the motor. The twin receives the same torque as the
finger in the recording, and the Levenberg-Marquardt method adjusts these numbers until both move alike. This is called *system
identification*.

A twin passes our check if the ratio of its two stiffnesses, $\alpha_\text{minor}/\alpha_\text{major}$, is within 15 % of the
design of the finger.

<details>
<summary><b>The matrices, and the order of the fit</b></summary>
<br>

```math
M = m I,\quad K = J^\top \mathrm{diag}(\alpha)\,J,\quad D = \gamma K,\quad B = b\,e_1
```

The discrete curvature operator $J$ gives the bending at every joint, and $\gamma$ is a Rayleigh damping. The major axis is fitted
first. The minor axis then gets its own $\alpha$ and $b$ from a second recording, while the mass $m$ and the damping $\gamma$ are
the same for both axes. We check the ratio of the stiffnesses because the values of $\alpha$ depend on the number of masses, so they
cannot be compared with the simulator directly. The ratio is corrected by a structure factor $F(n)$, which is measured once for each
number of segments. In the example on the [demo page](https://jerryplain.github.io/SoftTwinBench/#how), a finger swings by up to
300 mm, and the fit reduces the difference between the twin and the images from 86 to 12 mm.

</details>

### (c) Controllers

PID reacts only to errors that are already there. *Model predictive control* (MPC) uses the twin to look ahead. In every control
step, it computes the torques for the next 0.4 seconds that keep the fingertip closest to its path with little extra torque. It
applies the first of them, measures the fingertip again, and makes a new plan.

These plans contain the errors of the twin. In the step task, for example, the fingertips have to move 12 mm to the side and stay
there. The CoTracker3 twin expects a torque to bend the finger less than it really does, so MPC pushes too hard, and the
fingertips come to rest 13.09 mm away from the target.

*Offset-free MPC* corrects this with a *disturbance observer*, a Kalman filter that compares the measured position of the fingertip
with the position that the twin expects. The observer stores the difference, and the next plan takes it into account. In the
example, the remaining error is 0.01 mm, although the twin is still the same.

Offset-free MPC has two parameters that have to be tuned, called *weights* here. The *input weight* sets how much a large torque
counts compared with an error of the fingertip, and the *observer gain* sets how fast the stored difference follows the
measurement.

| Controller | Model | How it works |
|---|---|---|
| **PID** | none | one control loop for each finger and axis, which computes the torque from the error, its integral and its derivative |
| **PID-GS**, **PID-fuzzy** | none | PID with three sets of gains for small, medium and large targets; PID-GS uses the nearest set (gain scheduling), PID-fuzzy interpolates between the sets (Takagi-Sugeno); bumpless integral |
| **MPC** | twin | a quadratic program (solved by OSQP) with an LQR terminal cost, and a Kalman observer |
| **MPC-OF** | twin | offset-free MPC, which adds the disturbance observer to MPC |
| **MPPI** | twin | model predictive path integral control, a sampling-based MPC that averages 256 random variations of the plan by their cost; same cost and observer as MPC-OF |
| **PPO**, **SAC** | twin, in training | policies trained by reinforcement learning (proximal policy optimisation, soft actor-critic) on the markers twin only, with random paths and motor gains (&plusmn;25 %), and never on the simulator |

All controllers receive only the measured positions of the fingertips, and all weights are tuned on the simulator with the same
protocol. MPC, MPC-OF and MPPI run once with each of the three twins. The four tasks are the step, a slow and a fast ellipse, and
a figure-eight.

<details>
<summary><b>Benchmark protocol</b></summary>

| | |
|---|---|
| Simulator | SoMo gripper in PyBullet with a physics step of 0.2 ms and a control period of 20 ms. The recordings for the identification use the 1 ms step of the SoMo data generator; our port of this generator reproduces the original recordings bit for bit. On smooth inputs, both step sizes agree within a few percent of the tip range. At 1 ms, the light 12-segment finger becomes numerically unstable under fast-switching torques. |
| Twins in the controllers | An exact zero-order-hold discretisation of the chain gives the matrices $(A_d, B_d, C_\text{tip})$ that MPC, MPC-OF and MPPI need. |
| Tasks | A step of (12, 0) mm for 8 s; ellipses at 0.1 Hz (20 s) and 0.4 Hz (10 s); a figure-eight at (0.15, 0.30) Hz (20 s). Every finger starts from rest and follows the same target in its own frame. |
| Scores | Tip RMSE over all control steps; steady-state error as the mean error over the final second of the step task. The error at step k is the tip after the k-th input against the reference at k. |
| Tuning | Each axis on its own step, with a cost on the error and the error rate, saturated rollouts rejected, and coordinate descent. PID gains per finger, axis and schedule knot; MPC-OF (input weight, observer gain) and MPPI (temperature, noise) once per twin. The tuned values are in [`configs/tuned`](configs/tuned). |
| Reinforcement learning | One policy for each distinct finger, trained only on the twin of that finger for 10 M steps (PPO) or 1 M steps (SAC), with three seeds each. Observation: preview of the reference, measured tip, its two last increments, a leaky error integral and the previous action. Every episode draws a random reference (steps, sines, figure-eights) and scales the input gains of the twin by &plusmn;25 %. |

</details>

## Results

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Results in six parts. a: the stiffness ratio of all 18 twins is within 15 per cent of the design. b: errors of the fingertips for eight controllers and three twins on two grippers; offset-free MPC has the lowest. c: path of one fingertip on a figure-eight. d: MPC rests 13.1 mm away from the target, offset-free MPC 0.01 mm. e: errors when every twin is used with the weights tuned for each twin. f: errors of the three twins with equal weights."></p>

<sub>The identified twins (a), the eight controllers (b to d), and the effect of the twin and of the weights (e, f).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** Stiffness ratio of the two bending axes of each identified finger, compared with its design. All 18 twins lie within the limit of 15 % (grey).
- **(b)** Error of the fingertips, averaged over four tasks (step, slow ellipse, fast ellipse, figure-eight). White dots are controllers without a twin, and for PPO and SAC every dot is one training run.
- **(c)** Path of one fingertip in the figure-eight task on the homogeneous gripper, with the error of all three fingers. The dashed line is the reference. MPC, MPC-OF and MPPI use the CoTracker3 twin.
- **(d)** The step task on the homogeneous gripper, mean of the three fingers. The CoTracker3 twin is not exact, so MPC comes to rest 13.1 mm away from the target. The disturbance observer of MPC-OF removes this error.
- **(e)** Every twin with the weights that were tuned for each of the twins; bold numbers are the twins with their own weights. Other weights change the error more than another twin does.
- **(f)** With equal weights, the three twins are close to each other, and all of them improve when the observer is faster.

</details>

### Identification

All 18 twins, three for each of the six fingers, pass the check. Their stiffness ratios differ from the design by 0.3 to 13 %.

The twins follow the motion of the simulator, but as linear models they are not exact. They are more damped at resonance, and on
some axes their static gain, which is the bending under a constant torque, is off by up to a factor of two. The controller has to
compensate for these errors.

<details>
<summary><b>How closely the twins follow the simulator</b></summary>
<br>

<p align="center"><img src="docs/assets/rollout_frf.png" width="100%" alt="Left: tip deflection over time of the simulator and of three twins that receive the same chirp torque. Right: frequency response of the simulator and of the twins."></p>

<sub>(a) The twins, driven by the recorded chirp torque without any correction (open loop), and the simulator (<i>plant</i>), on
the major axis of finger 0 of the homogeneous gripper. VAF is the variance accounted for. (b) Frequency response of the tip.</sub>

</details>

### Control on the simulator

<p align="center"><img src="docs/assets/hero.gif" width="100%" alt="The three-finger gripper in the simulator, with its fingertips moving along ellipses, and next to it the displacement of the fingertips over time, close to the reference"></p>

<sub>Offset-free MPC with a twin from camera images moves the three fingers along ellipses that are shifted in phase. The dashed
lines show the reference and the solid lines the fingertips.</sub>

The error is the distance between a fingertip and its target. The table gives its root mean square (RMSE), averaged over the four
tasks, and the steady-state error that remains at the end of the step task.

| controller | twin | homogeneous: RMSE | steady-state error | heterogeneous: RMSE | steady-state error | ms / step |
|---|---|:---:|:---:|:---:|:---:|:---:|
| PID | - | 2.74 | 0.01 | 3.48 | 0.03 | 0.03 |
| PID-GS | - | 2.42 | 0.01 | 2.95 | 0.03 | 0.06 |
| PID-fuzzy | - | 2.38 | 0.01 | 2.92 | 0.03 | 0.10 |
| MPC | oracle | 5.35 | 1.30 | 7.53 | 6.74 | 3.8 |
| MPC | markers | 4.98 | 0.16 | 8.55 | 6.09 | 3.8 |
| MPC | CoTracker3 | 11.54 | 13.09 | 18.05 | 17.19 | 3.7 |
| **MPC-OF** | oracle | 3.14 | 0.05 | 1.59 | 0.07 | 3.6 |
| **MPC-OF** | markers | 1.87 | **0.00** | 1.38 | 0.05 | 3.7 |
| **MPC-OF** | **CoTracker3** | **0.84** | 0.01 | **0.96** | **0.04** | 3.5 |
| MPPI | oracle | 4.84 | 0.07 | 3.67 | 0.14 | 1.7 |
| MPPI | markers | 4.47 | 0.07 | 3.59 | 0.13 | 1.7 |
| MPPI | CoTracker3 | 3.63 | 0.07 | 2.87 | 0.20 | 1.7 |
| PPO (3 seeds) | markers | 3.17 &plusmn; 0.11 | 0.60 | 4.10 &plusmn; 0.63 | 2.28 | 1.3 |
| SAC (3 seeds) | markers | 4.30 &plusmn; 0.42 | 2.85 | 13.34 &plusmn; 2.10 | 3.43 | 1.5 |

<sub>All errors in mm. Every twin runs with the weights that were tuned for it, so two rows of the same controller differ in the
twin <i>and</i> in the weights. The <a href="#effect-of-the-twin-and-of-the-weights">next section</a> separates the two. Lengths
are in the scaled units of SoMo, in which a finger is 2,000 mm long. The targets have an amplitude of 12 mm on the major axis and
4 mm on the minor axis.</sub>

- **MPC and offset-free MPC.** Without a correction, MPC turns the errors of the twin into a steady-state error, which is 13 to
  17 mm for the CoTracker3 twin. The disturbance observer removes this error, and the same twin then gives the lowest average
  errors in the table.
- **MPPI** needs half the computing time of offset-free MPC, but it is not clearly better than PID.
- **Reinforcement learning.** The policies work on the simulator, although they were trained only on a twin. PPO stays within
  about 1 mm of the PID controllers on both grippers. SAC works less well on the heterogeneous gripper.

<details>
<summary><b>Results for each task</b></summary>
<br>

<p align="center"><img src="docs/assets/benchmark_rmse.png" width="100%" alt="Tip error of every controller on each of the four tasks, for the homogeneous and the heterogeneous gripper"></p>

<sub>The results for each task. The shape of a marker shows the twin, and the bars span the three seeds of PPO and SAC.</sub>

</details>

### Effect of the twin and of the weights

On the homogeneous gripper, offset-free MPC has an error of 3.14 mm with the oracle twin and 0.84 mm with the CoTracker3 twin.
This needs an explanation, because a twin from images cannot be a better model than one that was fitted to the true motion. The
two runs also differ in the weights, which were tuned for each twin separately. To separate the two effects, we ran every twin
with the weights of every other twin (`scripts/swap_weights.py`).

<table>
<tr><th rowspan="2">RMSE in mm</th><th colspan="3">homogeneous gripper, weights tuned for</th><th colspan="3">heterogeneous gripper, weights tuned for</th></tr>
<tr><th>oracle</th><th>markers</th><th>CoTracker3</th><th>oracle</th><th>markers</th><th>CoTracker3</th></tr>
<tr><td>oracle twin</td><td align="center"><b>3.14</b></td><td align="center">1.99</td><td align="center">1.32</td><td align="center"><b>1.59</b></td><td align="center">1.42</td><td align="center">1.06</td></tr>
<tr><td>markers twin</td><td align="center">2.97</td><td align="center"><b>1.87</b></td><td align="center">1.25</td><td align="center">1.55</td><td align="center"><b>1.38</b></td><td align="center">1.02</td></tr>
<tr><td>CoTracker3 twin</td><td align="center">2.33</td><td align="center">1.38</td><td align="center"><b>0.84</b></td><td align="center">1.53</td><td align="center">1.34</td><td align="center"><b>0.96</b></td></tr>
</table>

<sub>Only the weights change along a row, and only the twin changes down a column. Bold: each twin with its own weights, as in the
table of all controllers. All runs are in
<a href="docs/demo/data/weights.json"><code>docs/demo/data/weights.json</code></a>.</sub>

Most of the difference comes from the weights. With the weights of the CoTracker3 twin, the error of the oracle twin falls from
3.14 to 1.32 mm. Only the rest, from 1.32 to 0.84 mm, is due to the twin itself. In every column, the twins from images are at
least as good as the oracle twin.

The tuned weights differ because the tuning used steps, as for all controllers here, and during a step the target does not move.
The oracle twin hardly needs a fast observer for this, so the tuning chose a slow one. The CoTracker3 twin does need it. When the
target moves, a fast observer helps every twin, and with one common set of weights all three reach errors of 0.7 to 1.2 mm.

<details>
<summary><b>More on the weights</b></summary>
<br>

On the homogeneous gripper, the step error of the oracle twin is 1.1 mm with the slowest observer and 1.0 mm with the fastest. With
the CoTracker3 twin, it falls from 2.4 to 0.5 mm, so the tuning chose a fast observer only for this twin.

The remaining difference between the twins has another cause. The CoTracker3 twin expects a torque to bend the finger about 30 %
less than the other two twins do, on both grippers, so the same controller pushes harder with it. This helps as long as the
observer is fast. With a slow observer, the CoTracker3 twin is the worst of the three.

The common set of weights is an input weight of 1 and an observer gain of 1. The error of PID is 2.4 to 5 times as large. At an
observer gain of 3, the motors begin to tremble on the heterogeneous gripper.

</details>

### Conclusions for other benchmarks

- If a benchmark tunes its controller separately for each model, it also ranks the tuning. Models should therefore be compared
  with equal weights, and these weights should be tuned on the kind of motion on which the controller is scored.
- A larger identification error does not have to mean worse control. The CoTracker3 twin has the largest errors of the stiffness
  ratio on two of the finger designs and fits the recorded motion least well, but with the tuned weights it is not behind the
  other twins.

## Limitations

All results come from simulation, including the camera images, and there are no experiments on a real gripper. The cameras are
only used to identify the twins, and while a controller runs, the simulator provides the positions of the fingertips. The effect
of the weights was measured only for offset-free MPC, so for MPC and MPPI the table of all controllers still shows the effect of
the twin and of the weights together.

## Getting started

### Installation

```bash
git clone https://github.com/JerryPlain/SoftTwinBench.git && cd SoftTwinBench
python -m venv .venv && source .venv/bin/activate        # Python 3.10 or newer
pip install -e ".[control,rl,dev]"
pytest                                                   # 80 tests, no data needed
```

Tracking with CoTracker3 also requires PyTorch on a GPU and the [co-tracker](https://github.com/facebookresearch/co-tracker)
package.

### Usage

The identified twins are included in [`twins/`](twins) and the tuned weights in [`configs/tuned/`](configs/tuned), so the
benchmark can be run directly:

```bash
python scripts/benchmark.py --plant somo --gripper homo --out results/benchmark      # every controller
python scripts/benchmark.py --plant twin --gripper hetero --out results/benchmark    # a twin instead of the simulator
python scripts/plot_benchmark.py results/benchmark --plant somo --gripper homo hetero
python scripts/swap_weights.py --jobs 12 --out results/weights                       # every twin with all weights, 1.5 CPU hours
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

Rendering uses PyBullet's OpenGL renderer through EGL. It also works without a GPU, with Mesa's software rasteriser. </details>

The two large figures on this page are typeset by `scripts/paper_figures/draw.py`, which needs lualatex.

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
