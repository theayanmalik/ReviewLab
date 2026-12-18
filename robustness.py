import csv
from evaluate import build

if __name__ == "__main__":
    with open("sensitivity.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "scenario", "errors", "confidence", "support", "hybrid"])
        for seed in range(40, 50):
            for scenario, row in build(seed)[0]["scenarios"].items():
                writer.writerow([seed, scenario, row["errors"], row["baseline"],
                                 row["support_only"], row["hybrid"]])
