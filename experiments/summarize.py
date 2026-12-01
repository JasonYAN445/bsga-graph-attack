"""Print the results in results/*.json as Markdown tables."""

import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["cora", "cora_ml", "citeseer", "polblogs"]
NAMES = {"cora": "Cora", "cora_ml": "Cora-ML", "citeseer": "Citeseer", "polblogs": "Pol.Blogs"}


def main():
    runs = {}
    for path in glob.glob(os.path.join(ROOT, "results", "*.json")):
        with open(path) as f:
            r = json.load(f)
        runs[r["dataset"]] = r
    datasets = [d for d in ORDER if d in runs]
    if not datasets:
        print("no results found")
        return
    methods = list(next(iter(runs.values()))["attack_seconds_per_target"])

    for setting in ["evasion", "poisoning"]:
        print(f"\n**{setting.capitalize()}** (attack success rate, higher is better)\n")
        print("| Dataset | " + " | ".join(methods) + " |")
        print("|---" * (len(methods) + 1) + "|")
        for d in datasets:
            rates = runs[d]["success_rate"].get(setting)
            if rates is None:
                continue
            best = max(rates.values())
            cells = [f"**{rates[m]:.1%}**" if rates[m] == best else f"{rates[m]:.1%}" for m in methods]
            print(f"| {NAMES[d]} | " + " | ".join(cells) + " |")

    print("\n**Attack time per target** (seconds, CPU)\n")
    print("| Dataset | " + " | ".join(methods) + " |")
    print("|---" * (len(methods) + 1) + "|")
    for d in datasets:
        t = runs[d]["attack_seconds_per_target"]
        print(f"| {NAMES[d]} | " + " | ".join(f"{t[m]:.2f}" for m in methods) + " |")

    print("\nTargets per dataset: " + ", ".join(
        f"{NAMES[d]} {runs[d]['n_targets']} ({runs[d].get('n_targets_capped', 0)} capped)" for d in datasets))


if __name__ == "__main__":
    main()
