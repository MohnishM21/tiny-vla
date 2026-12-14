# TinyVLA: a vision-language-action policy trained from scratch

[![tests](https://github.com/MohnishM21/tiny-vla/actions/workflows/tests.yml/badge.svg)](https://github.com/MohnishM21/tiny-vla/actions/workflows/tests.yml)

A 6.4M-parameter transformer that reads an instruction, looks through two cameras and moves a robot arm. It is trained from scratch, with no pretrained weights, on 6,000 scripted demonstrations in a MuJoCo tabletop scene built for this project:
- four kinds of task: pick up, put in a tray, place next to another object, and stack;
- 24 objects (6 colours × 4 shapes), 3–5 on the table, in random positions and orientations;
- five test splits, each changing one thing from training: seen objects, an object never seen in training, new wording, a corner of the table where nothing ever was, and 7 objects instead of 3–5.

**The final policy completes 93–98% of test episodes on every split** (the scripted expert: 99.5–100%). Getting there took two departures from the usual recipe, and most of this README is about why they were needed:
1. **Grounding.** Behaviour cloning alone does not learn which object the instruction names. A pointing head that marks the named objects on the camera image, trained on extra single-frame scenes, fixes this.
2. **The action head.** With an L1 regression head, the policy never learns to turn its wrist. Discrete action tokens learn it, but when the most likely token is taken, the policy never lets go of an object in mid-air. Sampling the token fixes both: the same trained network goes from 58% to 96%.

<p align="center">
  <img src="figures/rollouts.gif" alt="The trained policy completing four test instructions side by side: pick up an unseen object, put it in a tray, place a cylinder to the right of a bar under new wording, and stack a bar in the unseen corner of the table" width="100%">
</p>

## Findings

1. **The final policy completes 958 of 1,000 test episodes.**

   | Test split | What changes from training | TinyVLA (95% interval) | Expert |
   |---|---|---|---|
   | Seen objects | nothing (new layouts) | 97.5% (94–99) | 100% |
   | Unseen combination | the target is a colour/shape pair never seen in training | 94.0% (90–97) | 100% |
   | New wording | instruction templates never seen (all words seen) | 96.5% (93–98) | 100% |
   | Unseen corner | the target starts in a corner where training never put anything | 93.0% (89–96) | 100% |
   | 7 objects | 7 objects on the table (training: 3–5) | 98.0% (95–99) | 99.5% |

   - It lifts the wrong object first in 1% of the episodes where it lifts something, and lifts nothing in 3%.
   - Successful episodes take 62 steps on average (6.2 s at 10 Hz), against 59 for the expert.

2. **Behaviour cloning alone does not ground the instruction.**
   - Without the grounding objective, the same network completes 0% of episodes with a continuous action head and 16% with a sampled discrete head.
     - The continuous policy heads for a blend of the objects and, in 66–82% of episodes, never comes within 2 cm of the target.
     - The sampled policy commits to an object, but it is the wrong one in 75% of the episodes where it lifts something.
   - The fix, in the middle of the network (after layer 3 of 6): a "where" token scores each of the 144 front-camera patches as the target and as the goal, trained with cross-entropy on the patches that show them. The two probability maps are added back onto the patch tokens as learned marks, so the upper layers see which objects are meant. The pointer is right on 100% of first frames of the validation episodes, for both target and goal (figure below).
   - It is trained on the demonstration frames and on 100,000 extra single-frame scenes (32 per batch), with the arm at random poses so that its position says nothing about the target. Without those scenes the mean drops from 96% to 88%, mostly on the unseen combination: 74.5% against 94%.
   - With the instruction removed, the main model completes 5% of episodes, so its success does come from reading the instruction.

3. **An L1 action head never learns to turn the wrist.**
   - A continuous head trained with L1 loss on a chunk of 8 actions completes 48% of episodes on average. Success follows how far the wrist must turn to grip the object: ball 61%, cylinder 72% (no turn), cube 45% (up to 45°), bar 10% (up to 90°).
   - In most failures the arm arrives above the object with the wrist 0.5–1.5 rad off and hovers there. The expert lowers only once aligned, so the gripper never closes.
   - On its own training frames, the network fits every other action dimension (right sign on 98–100% of large actions, mean size 0.93–1.00). On the 3.4% of frames where the expert turns the wrist at full rate, its yaw output is 0.00.
   - The network has the information. Linear probes on its final features tell whether the expert is turning (94% on held-out episodes, majority class 55%) and in which direction (90%, majority 58%).
   - L1 is minimised by the conditional median. Unless turning frames are the majority among frames the action head cannot tell apart, the best L1 answer is exactly zero. Refitting only the yaw output on the frozen features with L1 leaves it at 0.04; with squared error it reaches 0.15, with the right sign 84% of the time.

4. **Discrete tokens learn the turn, but the most likely token never lets go.**
   - With 256 bins per action dimension and cross-entropy, as in RT-1, the yaw output on turning frames has the right sign 98% of the time and size 0.95. Pick-up tasks succeed 96% of the time, and bars go from 10% to 56%.
   - But putting an object in a tray falls to 31%. The arm lowers the object to the release height above the tray and holds it there until time runs out.
     - The expert opens the gripper at a particular height, with no contact to signal it.
     - On the first frame where the expert opens, the most likely token says "open" only 14% of the time.
     - Taking the most likely token, the output there is exactly "closed". Nothing in the scene changes, so the policy stays at that fixed point.
   - Squared error learns the turn (bars 85%), but above the tray its gripper command settles between +0.1 and +0.4, between "hold" (+1) and "let go" (−1). That still pinches the object, so trays also stay at 31%.
   - **Sampling** the token from the same discrete network gives 95.8%. On that first release frame a sample opens the gripper with probability 0.30, so the arm lets go within a few steps. On frames where the expert keeps the gripper closed, a sample opens it with probability 0.014 on average (above 0.05 on 3.8% of those frames).
   - Taking the expected value over the bins also gives 95.9% here, although the squared-error head, which also predicts a mean, does not. On the first release frame the expected value opens the gripper only 14% of the time, as often as the most likely bin, so the difference arises on later frames. I have not pinned down how.

5. **Other design choices**, each changed alone from the main model (mean over the five splits):
   - Executing 4 of the 8 predicted actions before predicting again: 97.3%, against 95.8% re-planning every step.
   - Predicting one action instead of a chunk of 8 (only the first is executed either way): 84%. The longer prediction target helps even though most of it is thrown away.
   - Without the wrist camera: 88% (unseen combination 80.5%, new wording 87%).
   - Fewer demonstrations: 1,500 gives 80%, 3,000 gives 87%, and 6,000 gives 96%. The unseen combination needs the most data: 62.5%, 66% and 94%.

6. **Development notes: what did not work**, kept because each changed how the project was done.
   - The first scripted expert closed the gripper for a fixed 5 steps and released for 4, and turned the wrist while still far from the object. From a single frame the policy cannot tell how long it has been closing, so it stalled after grasping (about 1% success). Every phase change of the final expert now depends on something visible: two-finger contact, or the fingers opening clear of the object. The wrist turns only within 3 cm of the object, where the wrist camera shows it.
   - Offline grounding metrics can be fooled. An early head that regressed the target's table position scored 84% "within 3 cm" on validation frames, mostly because later frames show the gripper already at the target. On first frames only it was right 38% of the time (chance 27%). First-frame accuracy is reported for this reason.
   - That regression head stayed at chance even with the extra grounding scenes (24.5% on first frames after 7,500 steps), while pointing at a patch reached 98% by the same step.
   - The task sampler could produce "place next to" tasks with the object already at or beside its goal: 15 of the first 200 validation episodes ended within 5 steps. Tasks whose object starts near its goal are now rejected, and a test checks that none start solved.
   - The unseen-combination split iterated over a Python set, so its tasks changed between processes with hash randomisation. It is now a tuple, and a test samples tasks under three `PYTHONHASHSEED` values.
   - On Windows, if CUDA starts before the OpenGL context in the same process, rendering moves to the discrete GPU and pixels differ from the training images by up to 50/255. The scripts create the renderer first.

## Setup

### Scene and robot

- **Arm:** a 5-joint arm (base yaw, shoulder, elbow, wrist pitch, wrist roll) with a parallel gripper, on joint position servos.
- **Actions:** the policy commands end-effector changes at 10 Hz. A step moves up to 2.5 cm in x, y and z, turns the wrist up to 0.25 rad, and sets the finger opening, continuously from open (−1) to closed (+1). Analytic inverse kinematics keeps the gripper pointing down.
- **Cameras:**
  - a fixed front camera, 96 × 96 pixels;
  - a wrist camera, 64 × 64.
- **Proprioception:** gripper position, wrist yaw as (sin, cos), and the gripper opening.
- **Objects:** 6 colours × 4 shapes (cube, cylinder, ball, bar). Two trays for "put in" tasks, otherwise zero or one. Directions such as "to the left of" are as seen from the front camera.

### Tasks and splits

- **Task families:**
  - "pick up the red cube"
  - "put the red cube in the blue tray"
  - "put the red cube to the left of the green ball"
  - "stack the red cube on the white cylinder"
- **Instructions:** three templates per family in training.
- **Distractors:** they share the target's colour or its shape 60% of the time each.
- **Held-out combinations:** four colour/shape pairs (red cube, green cylinder, blue ball, yellow bar) never appear in training, not even as distractors. Every colour and every shape is still seen.
- **Test splits:** each has 200 fixed episodes, 50 per family, and is identical for every policy. An episode succeeds when the task's condition holds for 0.3 s within 15 s.

### Expert and data

- **Expert:** a scripted closed-loop state machine that reads the true simulator state. It completes 100% of the test episodes, except one crowded stacking episode.
- **Demonstrations:** 6,000 episodes, 367,707 steps.
- **Noise injection (DART):** demonstrations are recorded at noise levels σ = 0, 0.1, 0.2 and 0.3. The noise goes on the commanded motion, and the clean expert action is the label, so the data includes recoveries from small errors.
- **Grounding scenes:** 100,000 single frames: random training tasks, with the arm at a random pose 75% of the time. They carry only target and goal labels, no actions.

### Model

- **Tokens:** a single transformer reads one sequence:
  - 144 front-camera patches and 64 wrist-camera patches (small convolutional stems);
  - up to 16 instruction words from a 31-word vocabulary (plus padding and an unknown-word token);
  - one token for the arm's state;
  - the "where" token;
  - 8 action queries.
- **Size:** width 256, 6 layers, 8 heads, 6.4M parameters.
- **Output:** each action query predicts one future action. A discrete head gives 256 bins per action dimension.
- **Pointing head:** sits after layer 3, as described in finding 2.
- **Decoding:** the main model samples each action from its bins and executes the first action of the chunk.

### Training and evaluation

- **Optimisation:** 20,000 steps of AdamW (learning rate 3·10⁻⁴, 1,000-step warm-up, cosine decay to 10%, weight decay 0.05) in bfloat16. Batches have 128 demonstration frames plus 32 grounding scenes, with random image shifts of up to 4 pixels.
- **Time:** about 70 minutes per run on an RTX 4060 Laptop GPU. Each configuration is trained once.
- **Evaluation:** 8 simulator processes in parallel, with batched inference on the GPU.
- **Per-episode records** in `results/eval_*.json`:
  - which object was lifted first;
  - how close the gripper came to the target;
  - where it was each time it closed.

## Results

Success on each test split, and how the failed episodes ended:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/generalization_dark.png">
  <img alt="Success per test split with 95% intervals against the scripted expert, and a breakdown of how the episodes ended" src="figures/generalization_light.png">
</picture>

The action head and its decoding, all trained on the same data:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/heads_dark.png">
  <img alt="Success per split for a continuous head with L1 or squared-error loss and a discrete head decoded by most likely bin, expected value or sampling" src="figures/heads_light.png">
</picture>

Success by the shape of the object to be picked up, pooled over the test splits. A cube needs a wrist turn of up to 45°, a bar up to 90°:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/shapes_dark.png">
  <img alt="Success by target shape for the L1 head, the discrete head with most likely bin, and the discrete head with sampling" src="figures/shapes_light.png">
</picture>

One change at a time from the main model:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ablations_dark.png">
  <img alt="Success per split for the main model and variants without grounding, without grounding scenes, without the wrist camera, with a one-step prediction, executing four steps per prediction, and without the instruction" src="figures/ablations_light.png">
</picture>

Where the pointing head looks on the first frame of six test episodes (brighter = more target probability; solid box: the most likely target patch; dashed box: the most likely goal patch):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pointing_dark.png">
  <img alt="Front-camera images of six test scenes with the pointing head's target and goal patches marked" src="figures/pointing_light.png">
</picture>

<details>
<summary>Success by task family, and against the number of demonstrations</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/families_dark.png">
  <img alt="Success of the main model per test split and task family" src="figures/families_light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/scaling_dark.png">
  <img alt="Success per test split for 1,500, 3,000 and 6,000 training demonstrations" src="figures/scaling_light.png">
</picture>

</details>

## Limitations

- **Single seed:** each configuration was trained once. The 95% intervals cover the sampling of test episodes, not training variance, so differences of a few points between variants (for example, executing 4 steps against 1) are not established.
- **Sampled actions add randomness:** evaluating with 4 simulator processes instead of 8, which changes the random stream, gave 89.5–97% per split against 93–98%, inside the intervals.
- **Simple simulation:**
  - one scene with simple shapes and rendering;
  - a scripted expert that sees the true state;
  - no real robot, no camera noise, and no physical variation between objects.
- **Limited vocabulary:** language understanding stops at the 31 words of the training instructions; any other word maps to one unknown-word token. "New wording" means new templates of known words.
- **Small held-out corner:** about 13 × 11 cm, inside the arm's reach.
- **Unexplained result:** why expected-value decoding works while the squared-error head does not.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or /whl/cpu
pip install -e ".[dev]"
pytest -q                              # 23 tests, under a minute
bash scripts/run_all.sh                # data, 10 training runs, every evaluation and figure: about 12 h on one laptop GPU
```

`run_all.sh` skips finished stages, and an interrupted training run resumes from its last saved state. On a Linux machine without a display, set `MUJOCO_GL=egl`.

The main model is included (`models/tinyvla.pt`, 26 MB), so it can be evaluated or recorded without training:

```bash
python scripts/evaluate.py --checkpoint models/tinyvla.pt --decode sample --tag mine   # about 5 min, 8 CPU workers + GPU
python scripts/rollouts.py --checkpoint models/tinyvla.pt                               # figures/rollouts.gif
python scripts/wrist_diagnosis.py --checkpoint models/tinyvla.pt                        # needs the training data
```

## Layout

```
src/tinyvla/scene.py        MuJoCo scene: arm, gripper, objects, trays, cameras
src/tinyvla/env.py          environment: inverse kinematics, end-effector actions, success checks
src/tinyvla/tasks.py        task sampler, instruction templates, test splits
src/tinyvla/expert.py       scripted closed-loop expert
src/tinyvla/data.py         episode shards (compressed images, memory-mapped)
src/tinyvla/stream.py       training streams: demonstrations, grounding scenes, labels
src/tinyvla/model.py        the transformer, pointing head, action heads, losses and decoding
src/tinyvla/plotting.py     figures
scripts/generate*.py        demonstrations and grounding scenes
scripts/train.py            training (resumable)
scripts/evaluate.py         closed-loop evaluation with per-episode grasp records
scripts/wrist_diagnosis.py  per-dimension fit, linear probes, release frames and head refits
scripts/run_all.sh          every experiment in this README
tests/                      environment, expert, task sampler, model, losses, data streams
models/tinyvla.pt           the main model
results/                    training logs and evaluations (per episode) for every run
```

## References

- A. Brohan et al. RT-1: Robotics Transformer for real-world control at scale. RSS 2023. arXiv:2212.06817.
- T. Z. Zhao, V. Kumar, S. Levine and C. Finn. Learning fine-grained bimanual manipulation with low-cost hardware (ACT). RSS 2023. arXiv:2304.13705.
- C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel and S. Song. Diffusion Policy: visuomotor policy learning via action diffusion. RSS 2023. arXiv:2303.04137.
- N. M. Shafiullah, Z. J. Cui, A. Altanzaya and L. Pinto. Behavior Transformers: cloning k modes with one stone. NeurIPS 2022. arXiv:2206.11251.
- M. Laskey, J. Lee, R. Fox, A. Dragan and K. Goldberg. DART: noise injection for robust imitation learning. CoRL 2017. arXiv:1703.09327.
- M. Shridhar, L. Manuelli and D. Fox. CLIPort: what and where pathways for robotic manipulation. CoRL 2021. arXiv:2109.12098.
- A. Zeng et al. Transporter Networks: rearranging the visual world for robotic manipulation. CoRL 2020. arXiv:2010.14406.
- M. J. Kim et al. OpenVLA: an open-source vision-language-action model. arXiv:2406.09246, 2024.
- E. Todorov, T. Erez and Y. Tassa. MuJoCo: a physics engine for model-based control. IROS 2012.

## License

MIT
