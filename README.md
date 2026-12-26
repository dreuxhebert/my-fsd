# My FSD: self-driving in CARLA, built from scratch

A self-driving system for a Tesla Model 3 in the [CARLA](https://carla.org) simulator (0.9.16). Camera in, driving path out. The long-term goal is to give it spoken instructions with several steps and conditions, like *"pull into the driveway, wait for me to open the garage, then back in."*

Everything here is mostly written by hand in Python and PyTorch, including the reinforcement learning (PPO).

## How it works

**1. Camera network (the driver)**
- Input: front camera (400x240), current speed, and a GPS-style instruction (follow road, left, right, straight).
- Output: where the car should be in 0.5, 1, 1.5 and 2 seconds. Steering and braking both come from that path.
- Starts from ResNet-18. Trained on my own driving, my takeovers (when it messes up, I grab the controller and my correction is saved), and "lane school" (it steers, gets put back in its lane when it drifts, and learns from that).

**2. RL coach (the teacher)**
30 minutes of my driving can't compete with the millions of hours real self-driving teams train on, so the data comes from a coach instead:
- The coach sees a **privileged top-down view** straight from the simulator: road, lane lines, route, every car (now and the last second), and every traffic light's color.
- It learns by **PPO, written from scratch**. Reward: driving at the right speed (slower near cars and red lights), staying centered, pointing the right way, smooth steering. An episode ends with a big penalty for crashing, running a red, or leaving the lane.
- It trains in 4 CARLA servers at once (Town10HD, Town03, Town01, Town02) with rendering turned off, at **about 30x real time**.
- Next, the camera network learns from the coach (teacher-student distillation with DAgger, the "Learning by Cheating" / Roach approach).

**3. The exam**
20 fixed trips in **Town05, which nothing ever trains in**, with traffic. The simulator grades each trip: arrived, crashed, ran a red, left the lane, got stuck.

## Results so far

| | |
|---|---|
| Exam, camera network trained on my driving + takeovers | **6/20 trips arrived** (baseline) |
| RL coach after ~81 hours of simulated driving (~2.5 hours real time) | Score from below 0 to ~1,700. Goes ~1,000 m before a mistake, up from ~45 m. Most episodes now finish the full 5 minutes with no crash, red light or lane exit. |

## Files

| File | What it does |
|---|---|
| `car/cockpit.py` | Drive it yourself (PS5 controller or keyboard), first or third person, FSD button, live FSD screen, traffic, takeovers |
| `car/screen.py`, `car/traffic.py` | The in-car FSD screen; traffic, car ahead and red light helpers |
| `car/recorder.py`, `car/tidy.py` | Records 4 cameras + driving data; removes bad sessions |
| `driver/model.py`, `driver/pilot.py`, `driver/train.py` | The camera network, turning its path into steering and pedals, and its training |
| `driver/school.py`, `driver/expert.py` | Lane school and its lane teacher |
| `exam/test.py`, `exam/test_trips.json` | The exam (20 trips in Town05) and its saved trips |
| `coach/coach_view.py`, `coach/coach_env.py`, `coach/coach_model.py`, `coach/coach_train.py` | The RL coach: its top-down view, the CARLA environment and reward, the network, and PPO |
| `paths.py` | Where the folders below are, so the scripts find them from anywhere |
| `models/` | Trained networks: `brain.pt`, `brain_best.pt`, `coach.pt`, `coach_best.pt` (not in the repo) |
| `logs/` | `takeovers.csv`, `test_results.csv`, `coach_log.csv` |
| `data/drives/`, `data/school/` | Recorded driving and lane school pictures (not in the repo) |

## Running it

Needs CARLA 0.9.16 in `C:\CARLA`, Python 3.12, and `carla`, `torch`, `torchvision`, `pygame`, `numpy`, `opencv-python`, `networkx`, `shapely`.

Run everything from the project folder (`C:\carla-project`):

```
python -m car.cockpit --town Town03                  # drive
python -m car.tidy                                   # list recorded drives (add a name to remove one)
python -m driver.school                              # lane school
python -m driver.train                               # train the camera network
python -m exam.test                                  # take the exam
python -m coach.coach_train --hours 8 --servers 4    # train the RL coach
```

Driving data and trained networks aren't in this repo (they're gigabytes).

## What's next

1. The camera network learns from the coach, then retakes the exam
2. RL fine-tuning of the camera network on its own driving
3. Lane changes and parking as new coach skills
4. Voice: speech to text, an LLM turns the sentence into steps, and the steps drive the car

## Related work

- **Roach** (Zhang et al., ICCV 2021): RL coach with a privileged top-down view, imitated by a camera agent in CARLA. The coach here is based on it.
- **Learning by Cheating** (Chen et al., 2019): privileged teacher, camera student.
- **openpilot** (comma.ai): real-world driver assistance, also camera in, path out.