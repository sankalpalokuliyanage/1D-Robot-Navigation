"""Repeat each configuration on the same 30 seeds and export results."""

import csv
from pathlib import Path

import numpy as np

from training import Training, evaluate

OUTPUT = Path(__file__).resolve().parent / "results"
CONFIGS = {
    "Random": dict(random_walk=True),
    "Default": {},
    "Alpha 0.05": dict(alpha=.05),
    "Alpha 0.5": dict(alpha=.5),
    "Gamma 0": dict(gamma=0),
    "Gamma 0.5": dict(gamma=.5),
    "Gamma 0.99": dict(gamma=.99),
    "Fixed 0.1": dict(epsilon=.1, decay=1),
    "Fixed 0.8": dict(epsilon=.8, decay=1),
    "Fast decay": dict(decay=.90),
}


def experiment(seeds=30, episodes=300):
    results, curves = [], []
    for name, settings in CONFIGS.items():
        traces = []
        routes = []
        for seed in range(seeds):
            session = Training(seed=seed, **settings)
            rows = session.run(episodes)
            traces.append([[r["reward"], r["outcome"] == "Goal", r["steps"],
                            r["outcome"] == "Timeout"] for r in rows])
            if not session.random_walk:
                routes.append(evaluate(session.agent)[1] == 97)
        data = np.array(traces)
        results.append([name, seeds, episodes, data[:, :, 0].mean(),
                        100 * data[:, :, 1].mean(), 100 * data[:, -50:, 1].mean(),
                        data[:, :, 2].mean(), data[:, :, 3].sum(),
                        sum(routes) if routes else ""])
        for i, values in enumerate(data.mean(axis=0), 1):
            curves.append([name, i, *values])
    return results, curves


def save(filename, header, rows):
    with (OUTPUT / filename).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    results, curves = experiment()
    save("summary.csv", "setting runs episodes reward success_pct last50_pct steps timeouts optimal_routes", results)
    save("episodes.csv", "setting episode reward success steps timeout", curves)
    for row in results:
        print("{}  reward {:.2f}  goal {:.2f}%  last 50 {:.2f}%  optimal {}".format(row[0], *row[3:6], row[-1]))
