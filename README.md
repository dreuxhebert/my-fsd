# My FSD: a self-driving stack I moved from CARLA to jaywalk

I built a self-driving system that looks through a Tesla-style camera rig and predicts where the car should be over the next two seconds. Steering and pedals come from that path. The first version lived in [CARLA](https://carla.org); that code is preserved on the `carla` branch. This branch drives in [jaywalk](https://github.com/nuwandavek/jaywalk), a simulator of real New York and San Francisco streets. Jaywalk's built-in `Rules` driver already knows the lights, the cars and the route, so it replaces the PPO coach I trained in CARLA. The camera network and the training loop are the same idea as before. The cameras now follow Tesla's layout: main and wide at the windshield, B-pillar cameras looking forward and out, repeater cameras looking back, and a rear camera. The long-term goal is still spoken instructions with steps and conditions, like *"pull into the driveway, wait until I open the garage, then back in."*

Built with a lot of AI help on the code. I set the direction, run every experiment, test it in the simulator, and decide what to fix next.

## What this is

Think of it as a small, inspectable version of a camera-in, path-out driving stack.

1. **Rules already knows how to drive.** Jaywalk ships a privileged driver in `jaywalk/agents.py`. It follows the route, slows for corners, and stops for lights, cars and people. I do not train a coach on this branch.
2. **Rules records the training data.** It drives many varied routes in NYC with the seven-camera rig on and saves a snapshot five times a second. The labels are the lane ahead, how far the car travelled, the navigation command, and the gaps to a lead car and a red light.
3. **The camera network learns from those recordings.** This is the actual driver. Seven cameras plus a zoomed crop of the main camera make eight views. Those views, the car's speed, and a route command (follow the road, turn left, turn right, go straight) go into a ResNet-18 network. It predicts path points 0.5, 1, 1.5, and 2 seconds ahead. Steering and throttle come from that path. At drive time the network sees only cameras, speed and the route.
4. **An exam grades it.** Eleven fixed jaywalk drives, all in NYC, including night, turns, a cut-in and a person crossing.

The Tesla-style FSD screen is still here. `car.watch` shows the drive from the driver's seat or from behind the car, with a 3D view of the road, fed by jaywalk's lane and object data.

## Architecture

```mermaid
flowchart TB
  subgraph teacher ["Rules: privileged jaywalk driver"]
    Truth["Route, lights, nearby cars and people"]
    Rules["jaywalk Rules"]
    Truth --> Rules
  end

  Rules --> Record["Rules drives with 7 cameras and records snapshots"]
  Record --> Data["Training set: pictures, speed, route command, path labels"]

  subgraph student ["Camera network: the driver"]
    Cams["7 cameras at half size + zoomed main crop"]
    Extra["Speed + route command"]
    Net["ResNet-18 backbone, path heads"]
    Path["Path points at 0.5, 1, 1.5, 2 s"]
    Ctrl["Steering from the path, pedals from target speed"]
    Cams --> Net
    Extra --> Net
    Net --> Path --> Ctrl
  end

  Data --> Net
  Ctrl --> Exam["Exam: 11 fixed jaywalk drives"]
  Ctrl --> Watch["Watch window with the FSD screen"]
```

**Camera network.** One ResNet-18, pretrained on ImageNet (a large photo dataset), is shared across eight views: the seven cameras resized to 400×240, plus a full-detail crop of the main camera for distant lights and cars. A 1×1 conv keeps where things sit in the image. Separate path heads exist for each route command. The same network also predicts whether a car or a red light is ahead, and how far. Training holds out hashed 30-second chunks, so those moments stay out of the training set. The squeeze and head layers changed with the rig, so a full CARLA checkpoint will not load. `--from-carla` copies only the ResNet-18 backbone.

**Control.** Steering is pure pursuit on the predicted path: the car aims at a lookahead point that sits farther ahead as speed rises. Target speed comes from how far the path travels in 0.5 seconds. A simple proportional controller turns that into throttle and brake.

**Correction loop.** `coach.correct` lets the camera network drive. Rules labels what the car should have done in that same moment: the lane ahead, and how far Rules would have travelled. Those rows are saved in the same format as the Rules recordings, so the next training round sees the states the network actually gets itself into.

**Data stays split from CARLA.** Recordings go to `data/jaywalk/`. Weights go to `models/jaywalk/brain.pt`. The old CARLA folders `data/coach`, `data/drives` and `models/brain.pt` are not read, except when you pass `--from-carla` to copy the backbone.

## Talking to it (first version)

`python -m voice.drive`: hold Space, say "slow down to 15, then take the next left" or "stop, wait until I open the garage, then go", and the car does it.

- **Speech to text** runs on the PC (faster-whisper, on the processor, so the graphics card stays free for the network).
- **`voice/plan.py`** turns the sentence into steps from a fixed list: turn, change lanes, speed, stop, go, wait. Simple rules handle normal phrasing. If they don't understand, a small local language model can try (`voice/ask_llm.py`, through Ollama), and its answer goes through the same check.
- **`voice/commander.py`** carries out the steps. A turn changes the route, which the driver follows as always. Speed and stop can only hold the driver back, so a spoken order can never press the gas harder or make it run a red light.
- **`setup/add_voice_route.py`** adds one order to jaywalk, because it can't change a route after the drive has started.

The network can take turns, speeds, stops and waits as it is. Lane changes only work with the coach until the network has seen them in training. Pulling over, parking and reversing are understood but answered with "I can't do that yet".

## Results

This jaywalk exam has not been run yet. The last CARLA exam, kept on the `carla` branch, finished 7 of 20 Town05 trips on 23 Dec 2026. Scores from this version will land in `logs/jaywalk_exam.csv`.

## Engineering notes

**Same labels as the CARLA coach recorder.** `p0-p15` is eight points along the lane ahead. `d0-d3` is how far the car travels in the next 0.5-2 s. Training still turns those into path points with `where_at`. The command is read from the route the network is allowed to see, so the exam and the watch window use the same four heads.

**Cameras.** The rig lives in `car/cameras.py` and is imported by recording, training, the agent, the exam and the watch window. All seven are pinhole cameras. Jaywalk's fisheye draws several views per camera, which is too expensive here. Tesla's real wide and rear cameras are fisheye; these are wide pinholes instead.

| Camera | Place | Yaw | FOV | Size |
|---|---|---|---|---|
| `main` | windshield, 50° like Tesla's main | 0° | 50° | 800×480 |
| `wide` | windshield, beside main | 0° | 120° | 800×480 |
| `pillar_left` / `pillar_right` | B-pillar, looking forward and out | ±55° | 90° | 640×384 |
| `repeater_left` / `repeater_right` | front fender, looking back | ±140° | 80° | 640×384 |
| `rear` | above the plate | 180° | 120° | 640×384 |

Tesla also has a narrow 35° windshield camera. I left it out: main and wide already cover the near and mid field, and the main crop is there for distant lights.

**bfloat16 training speedup.** Student training was slow with the GPU half idle. I timed each part in `driver/speed.py`. Switching mixed precision from float16 to bfloat16 made each training step about 6.5× faster on the CARLA setup. `driver/train.py` still trains with bfloat16.

**Honest eval split.** Exam streets and the built-in exam scenes stay out of random recording. Student training holds out hashed 30-second chunks.

## Known limitations

- The jaywalk exam has not been scored on my PC yet.
- Jaywalk needs a graphics card and a patched Windows Chrome; this repo does not ship the cities.
- Stop signs, lane changes, reverse and parking are still ahead.
- The lanes, cars and people on the FSD screen come from the simulator. The blue path is the network's own plan.

## Roadmap

1. Record Rules in NYC, train the camera network, run the 11-drive exam.
2. Run the correction loop: the network drives, Rules labels the recovery.
3. Retake the same exam and compare.
4. Add stop signs.
5. First voice version: turns, slow down, stop.
6. Lane changes, including a car cutting in.
7. Reverse, parking, and the garage.

The end goal is still a spoken multi-step instruction: pull into the driveway, wait until I open the garage, then back in.

## How to run

This repo is set up for **Windows 11**. Jaywalk lives outside the repo, default `~/jaywalk` (`Path.home() / "jaywalk"`), or whatever `JAYWALK` points at. Setup notes are in `setup/SETUP.md`. Driving data and trained weights stay off git.

Python packages the code imports: `torch`, `torchvision`, `pygame`, `numpy`, `opencv-python`, `pillow`, `pyyaml`, `websockets`. Jaywalk's own venv already has the last four.

FSD, the exam and the watch window need a trained `models/jaywalk/brain.pt`. Train that locally; the weights stay off git. CARLA weights in `models/brain.pt` are only used as a backbone if you pass `--from-carla`.

From the project folder, with jaywalk's Python if that is where the packages are:

```text
# Record Rules with cameras on
python -m coach.record --hours 0.2
python -m coach.record --hours 8

# Train the camera network on those recordings
python -m driver.train --fresh
python -m driver.train --fresh --from-carla   # optional: copy only the CARLA ResNet-18 backbone

# Time a training step (needs a GPU and jaywalk data)
python -m driver.speed

# Correction round: network drives, Rules labels what it should have done
python -m coach.correct --hours 0.2
python -m coach.correct --hours 3

# Watch the trained network
python -m car.watch
python -m car.watch --city sf --start "Valencia Street"

# Exam: 11 fixed jaywalk drives
python -m exam.test
python -m exam.test --watch
```

Watch keys: `V` switches between the driver's seat and behind the car, `S` leans over to the car's screen and opens its settings (trail, colors), `N` starts the next drive, Esc quits. The car model's credits are in `car/CREDITS.md`.

The CARLA version, including the cockpit and the PPO coach, is on the `carla` branch.

## Repo map

| Path | What it does |
|---|---|
| `car/cameras.py`, `car/sim.py`, `car/screen.py`, `car/watch.py` | Tesla-style camera rig, jaywalk helpers, FSD screen, watch window |
| `driver/model.py`, `driver/pilot.py`, `driver/train.py`, `driver/agent.py` | Camera network, path-to-controls, training, jaywalk Agent |
| `driver/labels.py`, `driver/expert.py`, `driver/speed.py` | Command and gap labels, lane points, training step timer |
| `coach/record.py`, `coach/correct.py` | Record Rules, DAgger-style corrections |
| `exam/test.py`, `exam/test_trips.json` | Fixed jaywalk exam |
| `setup/` | Windows patch, setup note and script |
| `paths.py` | Project folders and the jaywalk location |
| `tests/test_offline.py` | Label, camera and training-loader checks that need no GPU |

## Tech stack

- Python, PyTorch, torchvision
- jaywalk, installed outside this repo
- pygame for the watch window
- OpenCV and NumPy for cameras and labels

## Related work

- **Roach** (Zhang et al., ICCV 2021): RL coach with a privileged top-down view, then a camera agent that imitates it in CARLA. The first version of this project followed that idea.
- **Learning by Cheating** (Chen et al., 2019): privileged teacher, camera student.
- **openpilot** (comma.ai): real-world driver assistance, also camera in, path out.
- **jaywalk**: NYC and SF driving sim with a built-in Rules driver.

## Author

I'm Dreux Hebert, a software developer. I'm building this to learn the full self-driving loop: simulation, learning, testing, and the messy failures in between. I'm interested in software roles at Tesla Autopilot/AI, SpaceX, and comma.ai.

X: [@DreuxHeb](https://x.com/DreuxHeb)
