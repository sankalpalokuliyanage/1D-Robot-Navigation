# 1D Robot Navigation

A robot starts on square 2. It can move one square left or right. Can it find the treasure without being told where to go?

| 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 🔥 Fire | · | 🤖 Start | · | · | · | 💎 Goal |

The [environment](environment.py) pays **−1** for an ordinary move, **−100** for entering fire and **+100** for reaching the treasure. The last move earns only the terminal reward. Four moves right earn −1 −1 −1 +100 = **97 points**. Two moves left earn −101.

[Try the simulator](#interactive-simulator) · [Random walk](#start-with-a-random-walk) · [Q-learning setup](#train-the-robot) · [Experiments](#which-settings-helped) · [Charts](#read-the-learning-curves)

## Interactive simulator

![At episode 37 the robot explores left from position 5, even though right has a higher estimate.](results/simulator.png)

**Why did it turn away from the treasure?** In the example above, the robot just moved left from 5 to 4. It already estimates that right is better, but it still explores on about 27% of decisions. The highlighted row shows its new position. The line above the table shows the move it just made.

After the [Windows setup](#train-the-robot), run this from the repository root.

```powershell
.\.venv\Scripts\python.exe simulator.py
```

1. Choose **Q-learning** and click **Step** twice. With seed 42, the robot falls into the fire. Look at the left score in row 1.
2. Click **Step** again. A new episode starts at position 2. Notice that the table remembers the previous mistake.
3. Press **Resume** and switch to **Fast** for the remaining episodes. Pause at any time to compare both directions. Fast mode performs 15 moves per frame.
4. Press **Reset** to clear the table and switch to **Random walk**. This agent makes no estimates. Compare the number of goals after 300 episodes.

## Start with a random walk

The [random agent](agents.py) flips a fair coin at each step. Run this example from the project directory in Python 3.11.

```python
from agents import RandomAgent
from environment import RobotEnvironment

env = RobotEnvironment()
agent = RandomAgent(seed=42)
state = env.reset()
for _ in range(50):
    action = agent.select_action(state)
    state, reward, done = env.step(action)
    print(state, reward, done)
    if done:
        break
```

One trip from reset to fire or treasure is an **episode**. We stop after 50 moves if the robot is still wandering. This time limit belongs to the experiment. Only fire and treasure are terminal states.

## Train the robot

Use Python 3.11 in the project folder. These PowerShell commands set up the environment and compare two agents.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --random
.\.venv\Scripts\python.exe main.py --episodes 300 --seed 42
```

At position 2, left and right both pay −1. How can the robot tell them apart? **Q-learning** gives each position two scores, one for each direction. These scores estimate the reward now plus discounted rewards later.

$$Q(s,a) \leftarrow Q(s,a) + \alpha [r + \gamma \max_b Q(s',b) - Q(s,a)]$$

- **α = 0.2** moves the old score one fifth of the way toward the new target.
- **γ = 0.9** gives a reward one move later 90% of its value. At fire or treasure the future term is zero.
- **ε** is the probability of a random move. It starts at 0.8, falls by 3% each episode and stops at 0.05. Tied actions are sampled uniformly during training.

**Watch the reward travel backward.** The first right move from 5 into the treasure updates Q(5, right) from 0 to 20. If the robot later moves from 4 to 5 with Q(4, right) still zero, its target is −1 + 0.9 × 20 = 17. Its new score is 3.4.

The [training loop](training.py) resets the robot after each trip and keeps the Q-table. A timeout stops the trip but still allows the last update to use the next state's value. The final greedy test freezes the table, turns off exploration and breaks ties to the left. The best route is **2 → 3 → 4 → 5 → 6**. Its score is 97 and its discounted return at γ = 0.9 is 70.19.

## Which settings helped?

Run `python experiments.py` with the project environment active. We used seeds 0–29 for each of ten settings, with 300 episodes per seed. The [summary](results/summary.csv) includes all settings and the [episode data](results/episodes.csv) tracks changes over time.

| Setting | Mean score | Goal rate during training | Shortest route after training |
| --- | ---: | ---: | ---: |
| Random walk | −40.17 | 33.32% | No learned table |
| Default Q-learning | 91.92 | 97.74% | 30/30 |
| No future reward (γ = 0) | 58.65 | 85.40% | 0/30 |
| Fixed ε = 0.10 | 95.26 | 99.38% | 30/30 |
| Fixed ε = 0.80 | 15.35 | 61.30% | 30/30 |
| Faster decay (×0.90) | 94.38 | 98.86% | 30/30 |

**Why can 61% and 100% both be correct?** A robot exploring 80% of the time often makes a wrong turn even after learning the best route. With exploration switched off for evaluation, all 30 tables in that group led straight to the treasure.

Changing α to 0.05 or 0.5 gave 97.34% and 97.68% training success respectively. With γ = 0, the robot cannot use future treasure to distinguish ordinary moves. At γ = 0.5 and 0.99 all 30 runs found the shortest route in evaluation. These results describe this seven-square world only.

## Read the learning curves

![Learning curves and a learned Q-table](results/learning.png)

The upper charts average 30 runs and smooth the last ten episodes. Higher scores reward shorter successful trips. The lower charts follow a single run with seed 42. The dashed line marks the optimal discounted return from the start. The star in each row marks the larger estimate. Follow the stars from state 2 to read the learned route.

Run `python visualization.py` after `python experiments.py` to rebuild the figure.

## Check the project

Run `python -m unittest discover -s tests` in the activated environment. The tests cover movement, rewards, terminal states, timeouts, Q updates, repeatable experiments, the learned route and simulator controls.
