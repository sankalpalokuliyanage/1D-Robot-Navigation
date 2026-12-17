import argparse

from training import Training, evaluate


def main():
    parser = argparse.ArgumentParser(description="Train a robot on seven positions.")
    parser.add_argument("--random", action="store_true", help="Run the random baseline")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Choose at least one episode.")
    session = Training(seed=args.seed, random_walk=args.random)
    history = session.run(args.episodes)
    print("First episode:", history[0])
    for outcome in ("Goal", "Fire", "Timeout"):
        print(outcome, sum(row["outcome"] == outcome for row in history))
    if not args.random:
        print("State     Left    Right")
        for state in range(1, 6):
            left, right = session.agent.q[state]
            print(f"{state:5} {left:8.2f} {right:8.2f}")
        path, score = evaluate(session.agent)
        print("Greedy route:", " -> ".join(map(str, path)), "Reward:", score)


if __name__ == "__main__":
    main()
