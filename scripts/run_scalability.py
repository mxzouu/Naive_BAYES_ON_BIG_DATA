"""
Scalability analysis, mirroring the paper's section 3.5 / 4.2: we vary the
amount of parallelism available to Spark (standing in for "number of cluster
nodes", since we only have one machine) and time how long the core MapReduce
counting job (naive_bayes_rdd.train / naive_bayes_df.train) takes on an
artificially augmented, larger copy of the adult dataset.

"Number of nodes" -> local[k]: Spark's local[k] gives it k worker threads
that can each process one partition of data at a time, exactly like k
cluster nodes each running one mapper/reducer.
"""

import csv
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import rdd_pipeline, df_pipeline, naive_bayes_rdd, naive_bayes_df
from src.schemas import ADULT
from src.spark_utils import get_spark

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CORE_SETTINGS = [1, 2, 4, 6, 8, 10, 12]
REPEATS = 2
AUGMENT_FACTOR = 10  # replicate the (already ~34k row) training split 10x -> ~340k rows
SEED = 42


def augmented_train_rdd(sc, spec, factor, n_partitions):
    raw = rdd_pipeline.load_rdd(sc, spec)
    train, _ = rdd_pipeline.train_test_split(raw, 0.3, SEED)
    boundaries = rdd_pipeline.fit_discretizer(train, spec)
    train = rdd_pipeline.apply_discretizer(train, spec, boundaries)
    # one partition per "mapper", exactly like the paper's Table 2 (# mappers = # nodes)
    return sc.union([train] * factor).repartition(n_partitions).persist()


def augmented_train_df(spark, spec, factor, n_partitions):
    raw = df_pipeline.load_df(spark, spec)
    train, _ = df_pipeline.train_test_split(raw, 0.3, SEED)
    boundaries = df_pipeline.fit_discretizer(train, spec)
    train = df_pipeline.apply_discretizer(train, spec, boundaries)
    dfs = [train] * factor
    out = dfs[0]
    for d in dfs[1:]:
        out = out.unionByName(d)
    return out.repartition(n_partitions).persist()


def run_backend(backend):
    rows = []
    for cores in CORE_SETTINGS:
        # spark.sql.shuffle.partitions defaults to 200, which massively over-partitions
        # DataFrame groupBy shuffles once "cores" is small and data is only ~1M rows --
        # that mismatch (200 shuffle tasks competing over few cores/little heap) is what
        # caused wildly inconsistent, sometimes 100x-slower runs in the DataFrame backend.
        # Tying it to the current core count keeps shuffle partitions proportional to
        # available parallelism, exactly like the paper ties reducer count to node count.
        spark = get_spark(app_name=f"scalability-{backend}-{cores}", n_cores=cores,
                           shuffle_partitions=max(cores * 2, 4))
        sc = spark.sparkContext

        if backend == "rdd":
            train_data = augmented_train_rdd(sc, ADULT, AUGMENT_FACTOR, cores)
            n_rows = train_data.count()  # materialize the persisted RDD once
        else:
            train_data = augmented_train_df(spark, ADULT, AUGMENT_FACTOR, cores)
            n_rows = train_data.count()

        run_times = []
        for run in range(REPEATS):
            t0 = time.time()
            if backend == "rdd":
                naive_bayes_rdd.train(train_data, ADULT)
            else:
                naive_bayes_df.train(train_data, ADULT)
            elapsed = time.time() - t0
            run_times.append(elapsed)
            rows.append({"backend": backend, "cores": cores, "run": run, "n_rows": n_rows, "seconds": elapsed})
            print(f"[{backend}] cores={cores:>2}  run={run}  rows={n_rows}  time={elapsed:.2f}s", flush=True)

        spark.stop()

    return rows


def summarize(rows, backend):
    by_cores = {}
    for r in rows:
        by_cores.setdefault(r["cores"], []).append(r["seconds"])
    summary = []
    for cores, times in sorted(by_cores.items()):
        summary.append({
            "backend": backend,
            "cores": cores,
            "avg_seconds": statistics.mean(times),
            "stdev_seconds": statistics.stdev(times) if len(times) > 1 else 0.0,
        })
    return summary


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for backend in sorted({r["backend"] for r in summary}):
        pts = sorted((r["cores"], r["avg_seconds"]) for r in summary if r["backend"] == backend)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", label=backend.upper())
    ax.set_xlabel("Number of local Spark workers (proxy for cluster nodes)")
    ax.set_ylabel("Average job time (seconds)")
    ax.set_title("Naive Bayes MapReduce counting job: scalability")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def main():
    all_rows = []
    all_summary = []
    for backend in ["rdd", "df"]:
        rows = run_backend(backend)
        all_rows.extend(rows)
        all_summary.extend(summarize(rows, backend))

    save_csv(RESULTS_DIR / "scalability_raw.csv", all_rows)
    save_csv(RESULTS_DIR / "scalability_summary.csv", all_summary)
    plot(all_summary, RESULTS_DIR / "scalability_plot.png")
    print(f"\nSaved scalability_raw.csv, scalability_summary.csv, scalability_plot.png in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
