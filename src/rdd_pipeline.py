"""
RDD-based data wrangling: load raw UCI files, clean them, discretize continuous
attributes, and split into train/test/folds.

This mirrors the "file preprocessing" stage of the reference paper (section 3.3),
but instead of a Hadoop Java job we use Spark RDD transformations, and instead of
computing min/max on the whole dataset (which leaks test information into the
model) we compute bin boundaries on the training split only and re-use them
everywhere else.
"""


def load_rdd(sc, spec):
    """Read every raw file of a dataset into one RDD[List[str]] of cleaned fields.

    A line is kept only if, once split on commas and stripped, it has exactly
    as many fields as the schema expects. This one condition is enough to drop
    UCI's stray header/footer lines and blank lines without hard-coding them.
    """
    n_cols = len(spec.columns)
    rdds = [sc.textFile(str(f)) for f in spec.files]
    lines = rdds[0]
    for r in rdds[1:]:
        lines = lines.union(r)

    def parse(line):
        fields = [f.strip() for f in line.split(",")]
        if spec.strip_trailing_dot and fields:
            fields[-1] = fields[-1].rstrip(".")
        return fields

    return (
        lines.map(parse)
        .filter(lambda fields: len(fields) == n_cols and all(f != "" for f in fields))
    )


def col_index(spec, name):
    return spec.columns.index(name)


def compute_min_max(rdd, idx):
    """MapReduce-style min/max: map each row to a (value, value) pair, then
    reduce with an associative/commutative combiner that keeps the running
    min in the first slot and the running max in the second. Equivalent in
    spirit to the paper's PreprocessMapper/PreprocessReducer pair (Figures 5-6),
    but expressed as Spark map + reduce instead of a Hadoop job.
    """
    pairs = rdd.map(lambda row: (float(row[idx]), float(row[idx])))
    return pairs.reduce(lambda a, b: (min(a[0], b[0]), max(a[1], b[1])))


def make_boundaries(min_v, max_v, n_bins):
    """Equal-width bin boundaries: n_bins-1 interior cut points."""
    width = (max_v - min_v) / n_bins
    return [min_v + i * width for i in range(1, n_bins)]


def fit_discretizer(train_rdd, spec):
    """Learn bin boundaries for every continuous attribute from the training data only."""
    boundaries = {}
    for cont in spec.continuous:
        idx = col_index(spec, cont.name)
        lo, hi = compute_min_max(train_rdd, idx)
        boundaries[cont.name] = make_boundaries(lo, hi, cont.n_bins)
    return boundaries


def bin_label(value, boundaries):
    v = float(value)
    for i, b in enumerate(boundaries):
        if v <= b:
            return f"bin{i}"
    return f"bin{len(boundaries)}"


def apply_discretizer(rdd, spec, boundaries):
    """Replace each continuous attribute's raw numeric string with its bin label,
    keeping every row the same shape so the rest of the pipeline can treat all
    attributes as categorical.
    """
    if not spec.continuous:
        return rdd
    cont_idx = [(col_index(spec, c.name), boundaries[c.name]) for c in spec.continuous]

    def transform(row):
        row = list(row)
        for idx, bnds in cont_idx:
            row[idx] = bin_label(row[idx], bnds)
        return row

    return rdd.map(transform)


def train_test_split(rdd, test_fraction=0.3, seed=42):
    train_rdd, test_rdd = rdd.randomSplit([1 - test_fraction, test_fraction], seed=seed)
    return train_rdd, test_rdd


def make_folds(rdd, k=6, seed=42):
    """Split an RDD into k roughly-equal folds for k-fold cross validation."""
    weights = [1.0 / k] * k
    return rdd.randomSplit(weights, seed=seed)


def fold_train_test(folds, i):
    """Fold i is the held-out test set; the union of the rest is the training set."""
    test_fold = folds[i]
    train_folds = [f for j, f in enumerate(folds) if j != i]
    train_fold = train_folds[0]
    for f in train_folds[1:]:
        train_fold = train_fold.union(f)
    return train_fold, test_fold
