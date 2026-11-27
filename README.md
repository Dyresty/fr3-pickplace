# FR3 pick and place: imitation learning in MuJoCo

A Franka Research 3 arm with the Franka hand picks a cube from a random position on a table and
places it on a random goal square. Everything is written from scratch: the scene, the
inverse-kinematics controller, a scripted expert, the demo collection, and two policies in PyTorch
(behaviour cloning with action chunking, and a diffusion policy). The point of the project is to
see which design choices decide whether imitation learning works on a manipulation task.

Rollout videos are in `media/` (`bc_h8_success.mp4`, `bc_h8_failure_seed4.mp4`).

## Setup

```
pip install -r requirements.txt
./scripts/fetch_model.sh        # downloads the FR3 and hand models (mujoco_menagerie, Apache 2.0)
```

Rendering headless needs `MUJOCO_GL=egl` (GPU machine) or `osmesa`.

## Pipeline

```
python -m fr3_pickplace.collect --episodes 1000 --out data/demos.npz
python -m fr3_pickplace.train --policy bc --horizon 8 --epochs 300 --out runs/bc_h8.pt
python -m fr3_pickplace.train --policy diffusion --horizon 8 --epochs 300 --out runs/dp_h8.pt
python -m fr3_pickplace.evaluate --ckpt runs/bc_h8.pt --episodes 100 --exec 4 --out results/bc_h8.json
python -m fr3_pickplace.record --ckpt runs/bc_h8.pt --seed 4 --out media/rollout.mp4
```

`scripts/run_all.sh` and `scripts/eval_all.sh` run the full 3-seed training and evaluation (bash, they call the Windows venv python at `.venv/Scripts/python.exe`).

## How it works

- **Environment** (`env.py`, `scene.py`): FR3 and hand from mujoco_menagerie, table, a 4 cm cube
  and a goal marker. The action is a 4-D end-effector command: x, y, z delta (max 2 cm per step,
  50 Hz) and a gripper open/close. A damped least-squares IK step turns it into joint targets and
  keeps the gripper pointing straight down.
- **Expert** (`expert.py`): a state machine (hover, descend, grasp, lift, carry, lower, release,
  retreat) using the true cube and goal positions. It succeeds on all 250 seeds I tested (0 to 249) without noise.
- **Demos** (`collect.py`): 1000 episodes with seeds 1000 to 1999, Gaussian noise added to the executed
  action while the stored label stays the clean expert action. Failed episodes are dropped, which
  left 981 demos and 163,410 frames.
- **Policies** (`policies.py`): both see the 17-D state (joint angles, gripper width, fingertip
  position, cube position, goal position) and predict a chunk of H future actions.
  The diffusion policy is a DDPM with a cosine schedule, trained with noise prediction, sampled
  with 10 DDIM steps.

## Results

Evaluation uses seeds 0 to 99 (not in the training demos), 3 training seeds per row, so 300 episodes
per row. Models were trained for 300 epochs on 981 demos (163,410 frames) on an NVIDIA GPU.
"Mean" is the mean of the three per-seed success counts out of 100 (range in brackets); the 95% interval
is a Wilson interval on the 300 pooled episodes, which treats episodes as independent and ignores
training-seed variance, so it is somewhat optimistic.

| Policy | Chunk H | Executed per chunk | Success per seed | Mean (range) | Pooled 95% CI |
|---|---|---|---|---|---|
| Scripted expert (no noise) | - | - | 250/250 on seeds 0 to 249 | 100% | - |
| Behaviour cloning, MLP | 1 | 1 | 96, 93, 98 | 95.7% (93 to 98) | 93 to 97% |
| Behaviour cloning, MLP | 8 | 4 | 91, 95, 95 | 93.7% (91 to 95) | 90 to 96% |
| Diffusion policy, MLP | 8 | 4 | 59, 57, 49 | 55.0% (49 to 59) | 49 to 61% |

Executed-chunk sweep for the BC H=8 model (same three checkpoints):

| Executed per chunk | Success per seed | Mean (range) | Pooled 95% CI |
|---|---|---|---|
| 1 | 25, 40, 26 | 30.3% (25 to 40) | 25 to 36% |
| 2 | 83, 92, 95 | 90.0% (83 to 95) | 86 to 93% |
| 4 | 91, 95, 95 | 93.7% (91 to 95) | 90 to 96% |
| 8 | 88, 85, 91 | 88.0% (85 to 91) | 84 to 91% |

What the numbers say:

- With the current expert, plain one-step BC already reaches about 96%. The BC H=1 and BC H=8
  (exec 4) intervals overlap, so action chunking gives no measurable gain here. An earlier, weaker
  expert made H=1 fail completely, so the expert quality mattered more than the policy class.
- The diffusion policy is clearly worse than both BC models (about 55%), and the gap is larger than
  the seed spread. It is a small MLP with 10 DDIM steps, so this says little about diffusion in general.
- Executing a chunk open loop matters. Replanning every step from an H=8 model (exec 1) drops to 30%,
  probably because consecutive chunks disagree and the commands jitter. Exec 4 is best; exec 2 and
  exec 4 overlap, exec 8 is somewhat lower.

Caveats: three training seeds, state input only (no images), one dataset, one hyperparameter setting
for each policy, and no tuning of the diffusion model.

Videos: `media/bc_h8_success.mp4` (seed 0) and `media/bc_h8_failure_seed4.mp4` (seed 4), both BC H=8,
exec 4, first training seed.

## Vision policy (images plus proprioception)

Inputs: two 96x96 RGB cameras (front and side) and an 11-D proprioception vector (7 joints, gripper width, tcp xyz). No cube or goal positions are given to the policy.

Data: 500 image demos (83,579 frames, env seeds 2000 to 2515), collected with `python -m fr3_pickplace.collect --images`. Images are stored as one uint8 file and loaded fully onto the GPU for training.

Model (`ImageBCPolicy`): a small CNN per camera (GroupNorm, spatial softmax, 64-D feature), random-shift augmentation (pad 2), and an auxiliary head that predicts cube xyz and goal xy from the images. The aux head is supervised with simulator positions at training time only. The action net sees proprioception plus the predicted positions (a perception bottleneck) and outputs an 8-step action chunk. Training: 100 epochs, batch 128, lr 3e-4, L1 loss, aux weight 1.0, last 25 demos held out for validation.

Evaluation: 100 held-out episodes per seed (env seeds 0 to 99), exec horizon 4, 3 training seeds.

| Policy | Seed 0 | Seed 1 | Seed 2 | Mean | Pooled 95% interval (300 eps) |
|---|---|---|---|---|---|
| Image, end to end (v3) | 48 | 53 | 45 | 48.7% | 43.1% to 54.3% |
| Image perception plus state BC H=8 (modular) | 94 | 98 | 98 | 96.7% | 94.0% to 98.2% |
| State BC H=8 (reference, no images) | 91 | 95 | 95 | 93.7% | 90 to 96% |

The modular row uses the image model only to estimate cube and goal positions, then feeds them to the state BC H=8 policy of the same seed. Its result is statistically close to state BC (the intervals overlap), so perception from 96x96 images costs essentially nothing. The end-to-end image policy is far weaker.

What was tried, with seed 0 results out of 100:

| Variant | Success |
|---|---|
| Plain CNN BC, no aug | 26 |
| Random shift pad 4 | 33 |
| Plus aux localisation head | 48 |
| v2 (after render fix) | 34 |
| v3 (perception bottleneck, pad 2, aux head used as action input) | 48 |
| v3 perception plus state BC | 94 |

Findings:
- Render order bug: importing torch before the first OpenGL context changes the rendered pixels on this Windows setup. Training data and evaluation frames then differ and the policy degrades. Fixed by creating a throwaway MuJoCo renderer in `fr3_pickplace/__init__.py` before anything else is imported. Scripts that import torch directly must `import fr3_pickplace` first.
- The image encoder localises the cube and goal to under 1 mm in rollouts, so perception is not the bottleneck.
- The end-to-end action net is. Its held-out chunk L1 is about 0.055 against 0.043 for state BC, and failing rollouts hover above the cube and dither instead of descending. It was trained on 500 demos for 100 epochs, against 981 demos for 300 epochs for the state policies. More demos and epochs were not tried for the end-to-end net, so the gap may shrink with more data; this is untested.
- Rollouts are chaotic: thread count and numerics change which episodes fail, so single failure videos are not reproducible with multi-threaded torch. The recorded failure videos use `OMP_NUM_THREADS=1`.

Reproduce: `scripts/run_img_seeds.sh` (train and evaluate seeds), `scripts/eval_img.sh <ckpt> <out.json>` (set `CONTROL=<state ckpt>` for the modular policy). Results are in `results/img_h8_v3_s{0,1,2}.json` and `results/img_h8_v3_s{0,1,2}_modular.json`.

Videos in `media/`: `img_modular_success.mp4` (seed 0), `img_modular_failure_seed8.mp4`, `img_e2e_failure_seed0.mp4`. End-to-end success: `img_e2e_success_seed1.mp4`.

## Limits and next steps

- Vision input: `collect.py --images` stores two 96x96 camera views, but no image policy is trained yet.
- The cube orientation is fixed. Random yaw would need the gripper to rotate.
- A sweep over the executed chunk length for the diffusion policy.
- Running the same policy against a ROS2 controller for the real FR3.
