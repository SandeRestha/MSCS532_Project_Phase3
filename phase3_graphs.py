import csv
import matplotlib.pyplot as plt
from collections import defaultdict


def load_results(filename="phase3_benchmark_results.csv"):
    data = defaultdict(list)

    with open(filename, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            version = row["version"]
            data[version].append({
                "size": int(row["size"]),
                "insert": float(row["insert"]),
                "lookup": float(row["lookup"]),
                "update": float(row["update"]),
                "category": float(row["category"]),
                "reorder_pop": float(row["reorder_pop"])
            })

    for version in data:
        data[version] = sorted(data[version], key=lambda x: x["size"])

    return data


def plot_metric(data, metric, title, filename):
    plt.figure(figsize=(8, 5))

    for version in ["PoC", "Optimized"]:
        x = [row["size"] for row in data[version]]
        y = [row[metric] for row in data[version]]
        plt.plot(x, y, marker="o", label=version)

    plt.xlabel("Dataset Size")
    plt.ylabel("Average Time (seconds)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def main():
    data = load_results()

    plot_metric(
        data,
        "insert",
        "Insertion Time by Dataset Size",
        "phase3_insert_time.png"
    )

    plot_metric(
        data,
        "lookup",
        "Lookup Time by Dataset Size",
        "phase3_lookup_time.png"
    )

    plot_metric(
        data,
        "category",
        "Category Retrieval Time by Dataset Size",
        "phase3_category_time.png"
    )

    plot_metric(
        data,
        "update",
        "Update Time by Dataset Size",
        "phase3_update_time.png"
    )

    print("Graphs generated successfully.")


if __name__ == "__main__":
    main()