# My FSD: a self-driving stack I built in CARLA

I built a self-driving system for a Tesla Model 3 inside [CARLA](https://carla.org), an open-source driving simulator. A camera network looks through the car's four cameras and predicts where the car should be over the next two seconds. Steering and pedals come from that path. I trained a reinforcement-learning coach first (it learns by trial and error), then used the coach's driving as the training data for the camera network. On the latest exam, 20 trips in a town the network never trained in, the 18 mph model finished 7 trips, crashed once, and ran no red lights. The 25 mph model hasn't taken that exam yet. The long-term goal is spoken instructions with steps and conditions, like *"pull into the driveway, wait until I open the garage, then back in."*

Built with a lot of AI help on the code. I set the direction, run every experiment, test it in the simulator, and decide what to fix next.

## Demo

Demo clips stay on my machine for now (`videos/` is gitignored). Drop files in and replace the placeholders below.

> **Placeholder:** GIF or short video of the camera network driving in the cockpit (four cameras, FSD on, traffic, a red-light stop).
>
> Suggested file: `docs/demo-fsd.gif` or a hosted video link.

> **Placeholder:** optional second clip of the coach's top-down view while it drives.
>
> Suggested file: `docs/demo-coach.gif`

Until those exist, you can watch a live run with the commands in [How to run](#how-to-run).

## What this is

Think of it as a small, inspectable version of a camera-in, path-out driving stack.

1. **The coach learns to drive with extra information.** It gets a top-down drawing from the simulator: road, lane lines, the route, nearby cars, and traffic-light colors. That extra view is called *privileged*, because a real car would have to work from cameras. The coach learns with **PPO** (Proximal Policy Optimization, a reinforcement-learning method). The PPO trainer is in this repo, written in PyTorch with no RL library.
2. **The coach records the training data.** After it can drive, it runs with four cameras on (front, left, right, back) and saves a snapshot five times a second, in mixed weather. I also bump the steering now and then so the data includes getting back on course.
3. **The camera network learns from those recordings.** This is the actual driver. Four cameras plus a zoomed front crop make five views. Those views, the car's speed, and a route command (follow the road, turn left, turn right, go straight) go into a ResNet-18 network. It predicts path points 0.5, 1, 1.5, and 2 seconds ahead. Steering and throttle come from that path.
4. **An exam grades it.** Twenty fixed trips in Town05, with traffic. Nothing trains in Town05, so the network cannot pass by memorizing that town.

I also built a cockpit so I can drive the same car myself: PS5 controller or keyboard, an FSD on/off button with a chime, a live path screen, traffic, and takeovers (if I grab the wheel or brake, I take over and can save the correction).

## Architecture

```mermaid
flowchart TB
  subgraph coach ["Coach: privileged top-down view"]
    BEV["Top-down map: road, lanes, route, cars, lights"]
    PPO["PPO policy in PyTorch"]
    BEV --> PPO
  end

  PPO --> Record["Coach drives with 4 cameras and records snapshots"]
  Record --> Data["Training set: pictures, speed, route command, path labels"]

  subgraph student ["Camera network: the driver"]
    Cams["4 cameras at half size + zoomed front crop"]
    Extra["Speed + route command"]
    Net["ResNet-18 backbone, path heads"]
    Path["Path points at 0.5, 1, 1.5, 2 s"]
    Ctrl["Steering from the path, pedals from target speed"]
    Cams --> Net
    Extra --> Net
    Net --> Path --> Ctrl
  end

  Data --> Net
  Ctrl --> Exam["Exam: 20 trips in held-out Town05"]
  Ctrl --> Cockpit["Cockpit: drive or hand over to FSD"]
```

**Coach.** A small CNN (a network that reads images) takes a 128×128, 9-channel top-down view: road, lane lines, route, cars now / 0.5 s ago / 1 s ago, and red / yellow / green stop lines. It also gets speed and the last controls. It outputs steering and a combined gas/brake command. Reward favors the right speed (slower for turns, a car ahead, or a red light), staying centered, pointing along the route, and smooth steering. An episode ends with a penalty for a crash, a red-light run, leaving the route, or sitting still too long. Four headless CARLA servers train at once (Town10HD, Town03, Town01, Town02) with rendering fully off (`-nullrhi`), because the coach draws its own view. My training notes put that setup at about 30× real time. The coach is now capped at 25 mph. Town05 stays unused.

**Camera network.** One ResNet-18, pretrained on ImageNet (a large photo dataset), is shared across five views: the four cameras resized to 400×240, plus a full-detail crop of the front camera for distant lights and cars. A 1×1 conv keeps where things sit in the image. Separate path heads exist for each route command. The same network also predicts whether a car or a red light is ahead, and how far. Training holds out hashed 30-second chunks, so those moments stay out of the training set.

**Control.** Steering is pure pursuit on the predicted path: the car aims at a lookahead point that sits farther ahead as speed rises. Target speed comes from how far the path travels in 0.5 seconds. A simple proportional controller turns that into throttle and brake.

**Correction loop.** The code is in the repo. The latest exam score is from before this loop ran. `coach.coach_correct` lets the camera network drive. The coach takes over if the car drifts, runs too fast, or sits too slow. Only the coach's recovery is saved, so the next training round sees the states the network actually gets itself into. That is DAgger-style correction: the student acts, a teacher labels the recovery.

## Results

Latest exam in `logs/test_results.csv`, Dec 23, 2026. This exam was run on the 18 mph model. The 25 mph model hasn't taken it yet.

| Metric | Latest exam (Town05, 20 trips) |
|---|---|
| Trips finished | **7 / 20** |
| Collisions | 1 |
| Red lights run | **0** |
| Lost the route | 2 |
| Timed out as too slow | 10 |
| Lane exits | 24 in 7.1 km |
| Average speed on finished trips | 9 mph |

A trip fails as too slow if it cannot finish in `route_length / 4 + 60` seconds (about 9 mph average, lights included). Ten of the twenty trips failed that way. The coach that made this training data was capped at 18 mph, and the camera network copied that pace.

**Caveats, so the number is not over-read:**

- An earlier Dec 18 exam scored 6/20 and ran 31 red lights. That run used one camera, my own driving as the training data, a different set of 20 trips, and different trip-picking rules. The two exams used different setups, so I treat 7/20 as the current score on its own.
- The 7/20 score is from the 18 mph model. On Dec 23 I raised the coach cap to 25 mph. The 25 mph model hasn't taken this exam yet.
- Training pictures and coach logs stay off git (they are large). The hour, distance, and frame counts below come from my training notes.

| Scale | Count |
|---|---|
| Coach driving | about 297 simulated hours, now at 25 mph |
| Coach average drive | about 1,250 m, up from about 45 m |
| Headless training speed | 4 CARLA sims at about 30× real time |
| Camera snapshots recorded by the coach | 1,033,324 (629,580 at 18 mph and 403,744 at 25 mph) |
| Student input | 4 cameras + zoomed front crop (5 views) into ResNet-18 |
| Code | about 3,500 lines of Python |

## Engineering notes

**PPO in this repo.** `coach/coach_train.py` is the full loop, with no RL library: parallel rollouts (the coach drives, then learns from that stretch), GAE advantages (how much better or worse a step was than expected), clipped policy loss, value loss, entropy bonus, gradient clipping, and early stop when the policy changes too fast. Actions are Beta distributions for steering and gas/brake. The trainer is plain PyTorch.

**Headless multi-server training.** The coach rasterizes the map itself, so four CARLA servers can run with `-nullrhi` and almost no GPU memory. My training notes put that setup at about 30× real time. Stop lines from CARLA sit several meters early, so the code walks them forward to the junction edge (the same kind of fix scenario_runner and Roach use).

**bfloat16 training speedup.** Student training was slow with the GPU half idle. I timed each part in `driver/speed.py`. Switching mixed precision from float16 to bfloat16 made each training step about 6.5× faster, from 1,017 ms to 156 ms. `driver/train.py` now trains with bfloat16. Why float16 was slow on that GPU is still an open question.

**Honest eval split.** Town05 is held out of coach training, recording, and correction. Exam trips are cached in `exam/test_trips.json` (version 2, 20 trips, seed 5, 15 traffic cars). Student training holds out hashed 30-second chunks.

**Labels that prefer the lane over the coach's wobble.** Recorded path labels follow the lane ahead, at the distance the coach actually covered. That keeps small coach swerves out of the student's target.

## Known limitations

- The car drifts toward the shoulder. That showed up on the Dec 23 test drive.
- It is slow to pull away from a stop.
- It drives past stop signs. The coach is scored on traffic lights, and stop signs are not in the reward or the labels.
- Lane changes, reverse, and parking are still ahead. Exam routes and coach routes skip lane changes on purpose.
- Half the latest exam trips timed out because the car drove too slowly, copying an 18 mph coach.
- The latest exam is still the 18 mph model. The 25 mph model hasn't taken it yet.

## Roadmap

1. Finish training on the 25 mph recordings and drive it in the cockpit.
2. Run the correction loop: the network drives, the coach takes over when it drifts, those recoveries become training data. This is the shoulder fix.
3. Retake the same 20 Town05 trips and compare with 7/20.
4. Add stop signs.
5. First voice version: turns, slow down, stop.
6. Lane changes, including a car cutting in.
7. Reverse, parking, and the garage.

The end goal is still a spoken multi-step instruction: pull into the driveway, wait until I open the garage, then back in.

## How to run

This repo is set up for **Windows**, with CARLA 0.9.16 installed at `C:\CARLA`. Several scripts hardcode that path (`CarlaUE4.exe` and `C:\CARLA\PythonAPI\carla`). Driving data and trained weights stay off git.

Python packages the code imports: `carla`, `torch`, `torchvision`, `pygame`, `numpy`, `opencv-python`. CARLA's route planner also needs whatever that CARLA install expects on `PYTHONPATH`.

FSD and the exam need a trained `models/brain.pt`. Recording or watching the coach needs `models/coach_best.pt`. Train those locally; the weights stay off git.

From the project folder:

```text
# Drive. FSD turns on after models/brain.pt exists.
python -m car.cockpit
python -m car.cockpit --town Town03

# Train the coach (starts headless CARLA servers on ports 2000, 2010, ...)
python -m coach.coach_train --hours 8 --servers 4

# Watch the coach in a normal (not -nullrhi) CARLA on port 2000
python -m coach.coach_watch

# Record the coach with cameras on
python -m coach.coach_record --hours 8

# Train the camera network on those recordings
python -m driver.train --fresh

# Time a training step (needs a GPU and coach data)
python -m driver.speed

# Correction round: network drives, coach takes over on mistakes
python -m coach.coach_correct --hours 3

# Exam: 20 trips in Town05. Close the cockpit first.
python -m exam.test
python -m exam.test --watch
```

Cockpit keys: WASD to drive, `F` toggles FSD, `R` records my driving, `V` switches first- and third-person, `M` cycles the in-car screen layout, `Q` reverse, Esc quits. A controller works if one is plugged in.

## Repo map

| Path | What it does |
|---|---|
| `car/cockpit.py` | Drive, FSD toggle, takeovers, recording |
| `car/cameras.py`, `car/screen.py`, `car/traffic.py`, `car/arms.py` | Camera mounts, in-car path screen, traffic helpers, first-person driver |
| `car/recorder.py`, `car/tidy.py` | Save my 4-camera drives; list or delete a session |
| `driver/model.py`, `driver/pilot.py`, `driver/train.py` | Camera network, path-to-controls, training |
| `driver/speed.py` | Times picture loading and one training step |
| `coach/coach_view.py`, `coach/coach_env.py`, `coach/coach_model.py`, `coach/coach_train.py` | Top-down view, CARLA env and reward, coach net, PPO |
| `coach/coach_record.py`, `coach/coach_watch.py`, `coach/coach_correct.py` | Record coach cameras, watch the coach, DAgger-style corrections |
| `exam/test.py`, `exam/test_trips.json` | Town05 exam and the 20 cached trips |
| `logs/test_results.csv` | Exam scores |
| `paths.py` | Project folders, resolved from the repo root |

## Tech stack

- Python, PyTorch, torchvision
- CARLA 0.9.16, installed at `C:\CARLA`
- pygame for the cockpit
- OpenCV and NumPy for cameras, the top-down view, and labels

## Related work

- **Roach** (Zhang et al., ICCV 2021): RL coach with a privileged top-down view, then a camera agent that imitates it in CARLA. The coach here follows that idea.
- **Learning by Cheating** (Chen et al., 2019): privileged teacher, camera student.
- **openpilot** (comma.ai): real-world driver assistance, also camera in, path out.

## Author

I'm Dreux Hebert, a software developer. I'm building this to learn the full self-driving loop: simulation, learning, testing, and the messy failures in between. I'm interested in software roles at Tesla Autopilot/AI, SpaceX, and comma.ai.

X: [@DreuxHeb](https://x.com/DreuxHeb)
