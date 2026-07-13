# Naive Bayes Classifier: A Spark MapReduce Approach

Project for the "ML on Big Data" course, subject **"K-NN or Naive Bayes"**: port the
MapReduce Naive Bayes classifier described in

> Songtao Zheng, *"Naive Bayes Classifier: A MapReduce Approach"*, MS paper, North Dakota
> State University, 2014.

from Hadoop/Java to **Spark** (Python), using **both RDD and DataFrame** APIs, and reproduce
the paper's experiments (5 UCI datasets + a scalability analysis) in Spark instead of Hadoop.

## Why Naive Bayes (not K-NN)

The two problems on the assignment slide are alternatives ("K-NN **or** Naive Bayes");
we picked Naive Bayes because the original paper's MapReduce job is a clean map/reduce
counting step (easy to reason about and to translate faithfully to Spark), and because
classification at prediction time doesn't require comparing against every training point
the way K-NN does.

## Datasets

Same 5 datasets as the paper, downloaded from the UCI Machine Learning Repository into
`data/raw/`: **adult**, **car evaluation**, **contraceptive method choice (cmc)**,
**mushroom**, **nursery**. See `src/schemas.py` for exactly which columns are continuous
(and therefore need discretization) vs. categorical.

## Project layout

```
data/raw/                 the 5 UCI datasets (plain text, comma-separated)
src/
  schemas.py              dataset metadata (columns, class column, continuous attrs + bin counts)
  spark_utils.py          get_spark(): starts a local SparkSession
  rdd_pipeline.py         RDD data wrangling: load, clean, discretize, split, k-fold
  df_pipeline.py          same, with the DataFrame API
  naive_bayes_rdd.py      Naive Bayes training/prediction, RDD MapReduce job
  naive_bayes_df.py       Naive Bayes training/prediction, DataFrame groupBy/agg
  evaluation.py           accuracy / precision / recall / F1 / confusion matrix
scripts/
  run_experiments.py      full 5-dataset x 2-backend experiment -> results/*.json, summary.csv
  run_scalability.py      scalability analysis (1 to 12 parallel workers) -> results/scalability_*.csv/png
notebooks/
  demo_naive_bayes.ipynb  small-data, step-by-step demo (car dataset) -- run this first
results/                  output of the scripts above: per-dataset/backend JSON, summary.csv,
                          scalability_summary.csv and scalability_plot.png
```

## Setup

**Everything must run inside WSL2 (Ubuntu), not directly on Windows.** PySpark's local
mode spawns Python worker processes that talk to the JVM over a local socket, and on this
machine Windows' antivirus/EDR resets that socket after a few seconds no matter which
Python distribution is used (Microsoft Store Python *and* the official python.org
installer both fail the same way). Running inside WSL2 sidesteps the problem entirely.

1. Open a WSL Ubuntu terminal (or use VS Code's *Remote - WSL* extension so you can keep
   editing/browsing from the same window). Clone/copy this repository somewhere under
   your Linux home or under `/mnt/c/...` if you keep it on the Windows drive.
2. Set up the environment (Java 17 + Python 3 + PySpark 3.5.1 + pandas/matplotlib/
   scikit-learn/jupyter):
   ```bash
   sudo apt-get update && sudo apt-get install -y openjdk-17-jdk-headless python3-venv
   python3 -m venv .venv
   ./.venv/bin/pip install -r requirements.txt
   ```

## Running things

From a WSL terminal, in the project directory:

```bash
# activate the environment
source .venv/bin/activate

# 1. quick sanity check on small data (recommended first step)
jupyter notebook notebooks/demo_naive_bayes.ipynb
# (Jupyter prints a localhost URL -- open it in your Windows browser)

# 2. full experiments on all 5 datasets, both backends (takes a few minutes)
python scripts/run_experiments.py

# 3. scalability analysis (takes longer: 7 core-counts x 2 backends x 3 repeats)
python scripts/run_scalability.py
```

Results land in `results/`: one JSON per dataset/backend with accuracy, precision, recall,
F1 and the full confusion matrix, a `summary.csv` table, and for the scalability run a CSV
plus a `scalability_plot.png` (job time vs. number of parallel workers, comparable to
Figure 9 in the paper).

## What's implemented, in a nutshell

For every attribute *A* and class *c*, the Naive Bayes model needs `P(c)` (the prior) and
`P(A=a | c)` (the likelihood of every attribute value given the class). The MapReduce job
that estimates them (`naive_bayes_rdd.train` / `naive_bayes_df.train`) is:

- **map**: for every training row and every attribute, emit the key
  `(attribute, value, class)` with value `1`.
- **reduce**: sum the 1s per key -> for every (attribute, value, class) triple, how many
  training rows had that combination. This single count is enough to derive every prior
  and every likelihood.

Continuous attributes (e.g. age, hours-per-week in `adult`) are turned into categorical
bins first, using boundaries computed with a small MapReduce min/max job on the
*training split only* (to avoid leaking test-set information into the model) -- see
`fit_discretizer` in `rdd_pipeline.py` / `df_pipeline.py`.

One deliberate deviation from the paper: the paper's Laplace smoothing only adds 1 to the
numerator of `P(A=a|c)` and leaves the denominator as `N_j`, which does not actually sum to
1 over all values of `A`. We use the standard, properly-normalized add-one smoothing
(denominator `N_j + V_i`, where `V_i` is the number of distinct values attribute `i` takes).

## Validation protocol (matches the paper)

For every dataset: 70%/30% train/test holdout split, then 6-fold cross validation on the
70% training split to pick the best-performing fold, then that fold's model is evaluated
on the untouched 30% test split -- accuracy, precision/recall/F1 (binary datasets), and the
full confusion matrix are reported.
