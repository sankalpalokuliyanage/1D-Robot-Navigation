# 1D Robot Navigation

A robot starts on square 2. It can move one square left or right. Can it find the treasure without being told where to go?

| 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 🔥 Fire | · | 🤖 Start | · | · | · | 💎 Goal |

The [environment](environment.py) pays **−1** for an ordinary move, **−100** for entering fire and **+100** for reaching the treasure. The last move earns only the terminal reward. Four moves right earn −1 −1 −1 +100 = **97 points**. Two moves left earn −101.

[Try the simulator](#interactive-simulator) · [Random walk](#start-with-a-random-walk) · [Q-learning setup](#train-the-robot) · [Bellman and Q-learning](#q-learning-explained) · [Experiments](#which-settings-helped) · [Charts](#read-the-learning-curves)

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

## Q-learning explained

At square 2, **both directions pay −1**. Why does the robot eventually prefer right? The difference lies in the rewards that come *after* that first move.

### 1. Where does the Bellman equation come from?

Let $G_t$ be the total discounted reward from turn $t$ onward. Each extra step into the future contributes one more factor of $\gamma$.

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
$$

Take out the first reward and factor $\gamma$ out of everything left. The expression in parentheses is exactly the return from the next turn.

$$
G_t = R_{t+1} + \gamma (R_{t+2} + \gamma R_{t+3} + \cdots)
    = R_{t+1} + \gamma G_{t+1}
$$

For a fixed strategy (policy) $\pi$, averaging this identity over possible outcomes gives the **Bellman expectation equation** for a state's value.

$$
V^\pi(s) = \mathbb{E}_\pi[R_{t+1} + \gamma V^\pi(S_{t+1}) \mid S_t=s]
$$

Now fix the first action $a$ and assume the robot makes the best possible choices afterward. This gives the **Bellman optimality equation** for action values.

$$
Q^*(s,a) = \mathbb{E}[R_{t+1} + \gamma \max_b Q^*(S_{t+1},b) \mid S_t=s, A_t=a]
$$

The star means optimal. In this world each move has a predictable outcome, so the expectation reduces to a single reward and next state. At fire or treasure the future term is zero. Q-learning uses one observed transition and the current table to approximate this equation.

### 2. Why take the maximum in the next state?

Suppose the robot moves from 4 to 5 and receives −1. At 5, its current estimates are 0 for left and 20 for right. The best estimated continuation is 20, giving a target of −1 + 0.9 × 20 = **17**.

```python
target = reward
if not done:
    target += self.gamma * max(self.q[next_state])
self.q[state, action] += self.alpha * (target - self.q[state, action])
```

In [agents.py](agents.py), **max** answers “How valuable is the best option from there?” The **argmax** operation in [evaluation](training.py) answers “Which direction has that value?” Here the answers are 20 and right, respectively.

During training, exploration may send the robot left on its next move. The update still uses the best estimated continuation. Learning a greedy strategy while behaving more exploratively is called **off-policy learning**.

### 3. What do alpha and gamma change?

| Setting | Question | Example |
| --- | --- | --- |
| Learning rate $\alpha$ | How far should this estimate move toward the target? | From 0 toward 100, α = 0.2 gives 20. With α = 0.5 it gives 50. |
| Discount factor $\gamma$ | How much does a later reward count today? | With reward −1 and next value 20, γ = 0.9 gives a target of 17. With γ = 0.5 it gives 9. |

The difference **target − old estimate** is the temporal difference (TD) error. Alpha scales this correction. Gamma changes the target itself. Epsilon has a separate job. It controls how often the robot explores.

### 4. How does the treasure affect earlier squares?

Imagine the next estimates were already correct. Working backward from the treasure gives the following optimal values for moving right.

| Move | Immediate reward | Best continuation | Optimal Q |
| --- | ---: | ---: | ---: |
| 5 → 6 | +100 | 0 | 100 |
| 4 → 5 | −1 | 100 | 89 |
| 3 → 4 | −1 | 89 | 79.10 |
| 2 → 3 | −1 | 79.10 | 70.19 |

At square 2, going left first and then acting optimally is worth about **54.95**. That detour costs two extra moves. Going right is worth **70.19**, even though the first reward is identical.

**Watch the actual updates.** For this demonstration only, start from zeros and repeat the route 2 → 3 → 4 → 5 → 6. Update immediately after each move with α = 0.2 and γ = 0.9. These are right-action estimates from the real update method, rounded to four decimals. The normal training policy chooses its own moves.

| Completed trips | Q(2, right) | Q(3, right) | Q(4, right) | Q(5, right) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −0.2000 | −0.2000 | −0.2000 | 20.0000 |
| 2 | −0.3600 | −0.3600 | 3.2400 | 36.0000 |
| 3 | −0.4880 | 0.0952 | 8.8720 | 48.8000 |
| 4 | −0.5733 | 1.4731 | 15.6816 | 59.0400 |
| 10 | 7.1268 | 24.6499 | 55.2845 | 89.2626 |
| 30 | 61.2915 | 75.5323 | 88.0542 | 99.8762 |
| 100 | 70.1900 | 79.1000 | 89.0000 | 100.0000 |

Why 3.24 instead of the earlier 3.4 example? Square 4 already had an estimate of −0.2 from the first trip. The next update is −0.2 + 0.2 × (17 − (−0.2)) = **3.24**. The target is the same, but the starting estimate differs.

On trip four, the start finally uses a positive estimate from square 3. Its own score is still negative because the correction is gradual. Updating one estimate using another is called **bootstrapping**.

<details>
<summary>Reproduce the table in Python</summary>

```python
from agents import QLearningAgent
from environment import RobotEnvironment

agent = QLearningAgent(alpha=0.2, gamma=0.9)
env = RobotEnvironment()
for trip in range(1, 101):
    state = env.reset()
    while not env.done:
        dest, reward, done = env.step(env.RIGHT)
        agent.update(state, env.RIGHT, reward, dest, done)
        state = dest
    if trip in (1, 2, 3, 4, 10, 30, 100):
        print(trip, agent.q[2:6, env.RIGHT].round(4))
```

</details>

### 5. When do Q-values converge?

Convergence means the estimates approach stable values as updates continue. At square 5, moving right always gives a target of 100. With α = 0.2 each update removes 20% of the remaining error. Starting at zero, after $n$ visits:

$$
Q_n(5,\mathrm{right}) = 100(1-0.8^n)
$$

The sequence starts **0 → 20 → 36 → 48.8 → 59.04** and approaches 100. Earlier squares have moving targets because their neighbors are still learning.

In this deterministic world, with γ = 0.9, a full Bellman optimality update shrinks the largest absolute error by a factor of at most 0.9. The maximum operation cannot enlarge that error, and discounting reduces it. Our code updates one entry at a time, so every relevant state and action needs repeated visits for the full table to settle. The right-only demonstration leaves the left entries untouched.

**Finding the best route and estimating every action accurately are different milestones.** After 300 episodes with seed 42, Q(2, left) is about 45.03, below its optimal value of 54.95. The robot already chooses right correctly. In noisy environments a constant learning rate can leave estimates fluctuating. Standard tabular convergence guarantees require sufficient exploration and appropriately decreasing learning rates under the usual discounted, stationary assumptions.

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
