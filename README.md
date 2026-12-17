# 1D Robot Navigation

A robot starts on square 2. It can move one square left or right. Can it find the treasure without being told where to go?

| 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 🔥 Fire | · | 🤖 Start | · | · | · | 💎 Goal |

The [environment](environment.py) pays **−1** for an ordinary move, **−100** for entering fire and **+100** for reaching the treasure. The last move earns only the terminal reward. Four moves right earn −1 −1 −1 +100 = **97 points**. Two moves left earn −101.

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
