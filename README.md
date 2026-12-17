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
