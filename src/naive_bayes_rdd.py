"""
Naive Bayes classifier trained with a Spark RDD MapReduce job.

This is a direct Spark translation of the MapReduce model described in the
reference paper, section 3.4.1 ("Naive Bayes MapReduce model", Figures 7-8):

  map  : for every training row and every feature attribute i, emit a key
         made of (attribute name, attribute value, class) with value 1 --
         exactly the paper's "A_i_a_i_c_j" key, split into a tuple instead
         of a string for speed.
  reduce: sum the 1s per key with reduceByKey -> n_i, the number of training
          instances where attribute i has value a AND the class is c_j.

From N (total rows), N_j (rows per class) and n_i we get the model parameters:

  P(c_j)          = N_j / N                                (prior)
  P(A_i = a | c_j) = (n_i + 1) / (N_j + V_i)                (likelihood, Laplace smoothed)

where V_i is the number of distinct values attribute i takes in the training
data. Note: the paper only adds 1 to the numerator (n_i + 1) and leaves the
denominator as N_j, which does not actually normalize the distribution to sum
to 1 over all values of A_i. We instead use the textbook add-one (Laplace)
smoothing with denominator N_j + V_i, which is properly normalized and behaves
better when an attribute has many possible values. This is discussed in the
report as an improvement over the original paper.
"""

import math
from dataclasses import dataclass
from operator import add

from .rdd_pipeline import col_index


@dataclass
class NaiveBayesModel:
    class_col: str
    feature_cols: list
    classes: list
    class_counts: dict          # class -> N_j
    n_total: int                # N
    class_log_prior: dict       # class -> log P(c_j)
    feature_log_prob: dict      # (attr, value, class) -> log P(A_i=a|c_j)
    distinct_counts: dict       # attr -> V_i (number of distinct values seen)

    def unseen_log_prob(self, attr, cls):
        """Log-probability assigned to an attribute value never seen in training
        for this class (pure Laplace smoothing: numerator becomes 0 + 1 = 1)."""
        V = self.distinct_counts[attr]
        Nj = self.class_counts[cls]
        return math.log(1.0 / (Nj + V))


def train(train_rdd, spec):
    """Run the MapReduce counting job and estimate all Naive Bayes parameters."""
    class_idx = col_index(spec, spec.class_col)
    feature_idx = [(name, col_index(spec, name)) for name in spec.feature_cols]

    n_total = train_rdd.count()

    class_counts = (
        train_rdd.map(lambda row: (row[class_idx], 1))
        .reduceByKey(add)
        .collectAsMap()
    )
    classes = sorted(class_counts.keys())
    class_log_prior = {c: math.log(class_counts[c] / n_total) for c in classes}

    # --- the actual MapReduce job (map -> reduceByKey) ---
    def emit_attr_value_class(row):
        cls = row[class_idx]
        return [((name, row[idx], cls), 1) for name, idx in feature_idx]

    counts_map = (
        train_rdd.flatMap(emit_attr_value_class)
        .reduceByKey(add)
        .collectAsMap()
    )

    # Number of distinct values per attribute (needed for the smoothing denominator),
    # computed in a single pass rather than one job per attribute.
    distinct_counts = (
        train_rdd.flatMap(lambda row: [(name, row[idx]) for name, idx in feature_idx])
        .distinct()
        .map(lambda kv: (kv[0], 1))
        .reduceByKey(add)
        .collectAsMap()
    )

    feature_log_prob = {}
    for (attr, value, cls), n_i in counts_map.items():
        V = distinct_counts[attr]
        Nj = class_counts[cls]
        feature_log_prob[(attr, value, cls)] = math.log((n_i + 1) / (Nj + V))

    return NaiveBayesModel(
        class_col=spec.class_col,
        feature_cols=spec.feature_cols,
        classes=classes,
        class_counts=class_counts,
        n_total=n_total,
        class_log_prior=class_log_prior,
        feature_log_prob=feature_log_prob,
        distinct_counts=distinct_counts,
    )


def predict(sc, model, test_rdd, spec):
    """Classify every row of test_rdd, returning an RDD of (true_label, predicted_label).

    The model is broadcast once so every executor gets a single copy instead of
    Spark re-shipping it with every task closure.
    """
    bc_model = sc.broadcast(model)
    class_idx = col_index(spec, spec.class_col)
    feature_idx = [(name, col_index(spec, name)) for name in spec.feature_cols]

    def classify(row):
        m = bc_model.value
        true_label = row[class_idx]
        best_cls, best_score = None, float("-inf")
        for cls in m.classes:
            score = m.class_log_prior[cls]
            for name, idx in feature_idx:
                key = (name, row[idx], cls)
                prob = m.feature_log_prob.get(key)
                score += prob if prob is not None else m.unseen_log_prob(name, cls)
            if score > best_score:
                best_score, best_cls = score, cls
        return (true_label, best_cls)

    return test_rdd.map(classify)
