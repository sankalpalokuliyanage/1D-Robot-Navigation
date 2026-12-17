"""Plot the saved training curves alongside one reproducible learned policy."""

import csv

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from experiments import OUTPUT
from training import Training


def make_figure():
    with (OUTPUT / "episodes.csv").open() as source:
        rows = list(csv.DictReader(source))
    fig = Figure(figsize=(12, 7.6), layout="constrained")
    axes = fig.subplots(2, 2)
    reward, success, convergence, heat = axes.flat
    colors = ["#93612b", "#007568", "#6353b9"]
    for name, color in zip(["Random", "Default", "Fixed 0.8"], colors):
        data = [r for r in rows if r["setting"] == name]
        for ax, key in [(reward, "reward"), (success, "success")]:
            series = np.array([float(r[key]) for r in data])
            window = np.convolve(series, np.ones(10)/10, mode="valid")
            ax.plot(range(10, len(data)+1), window, label=name, color=color, lw=2)
    success.yaxis.set_major_formatter(PercentFormatter(1))
    success.set_ylim(0, 1.05)
    session = Training()
    history = []
    for _ in range(300):
        session.run(1)
        history.append(session.agent.q[2].copy())
    for i, direction in enumerate(["Left", "Right"]):
        convergence.plot(range(1, 301), np.array(history)[:, i], label=direction,
                         color=colors[i], lw=2)
    convergence.axhline(70.19, ls="--", color="#697985", lw=1)
    for ax, title in zip([reward, success, convergence], [
            "Mean episode reward", "Trips reaching the goal", "Q at the start position · seed 42"]):
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.set_xlabel("Episode")
        ax.grid(axis="y", alpha=.2)
        ax.spines[:].set_visible(False)
        ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -0.36))
    q = session.agent.q[1:6]
    heat.imshow(q, cmap="BrBG", vmin=-100, vmax=100, aspect="auto")
    heat.set_title("Learned policy after 300 episodes · seed 42", loc="left", weight="bold", pad=12)
    heat.set_xticks([0, 1], ["Left", "Right"])
    heat.set_yticks(range(5), [f"State {i}" for i in range(1, 6)])
    heat.spines[:].set_visible(False)
    for i, pair in enumerate(q):
        for j, value in enumerate(pair):
            chosen = j == pair.argmax()
            heat.text(j, i, f"{value:.2f}" + ("  ★" if chosen else ""),
                      ha="center", va="center", color="white" if abs(value)>55 else "#122636")
    return fig


if __name__ == "__main__":
    make_figure().savefig(OUTPUT / "learning.png", dpi=150)
