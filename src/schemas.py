"""
Dataset metadata for the 5 UCI datasets used in the reference paper
(Zheng, "Naive Bayes Classifier: A MapReduce Approach", NDSU, 2014).

This module has NO Spark dependency on purpose: it only describes *where*
the raw files are and *how* to interpret their columns. The actual loading
happens in rdd_pipeline.py / df_pipeline.py using Spark.
"""

from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


@dataclass
class ContinuousAttr:
    """A numeric column that must be discretized (binned) before Naive Bayes can use it."""
    name: str
    n_bins: int


@dataclass
class DatasetSpec:
    name: str
    files: list          # raw text file(s) to concatenate
    columns: list         # all column names, in file order (including the class column)
    class_col: str        # name of the target column
    continuous: list      # list[ContinuousAttr] for columns that need binning
    skip_lines: int = 0    # header lines to skip (only adult.test has one)
    strip_trailing_dot: bool = False  # adult.test labels end with "."

    @property
    def feature_cols(self):
        return [c for c in self.columns if c != self.class_col]


ADULT = DatasetSpec(
    name="adult",
    files=[DATA_DIR / "adult.data", DATA_DIR / "adult.test"],
    columns=[
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country",
        "income",
    ],
    class_col="income",
    continuous=[
        ContinuousAttr("age", 4),
        ContinuousAttr("fnlwgt", 4),
        ContinuousAttr("education_num", 4),
        ContinuousAttr("capital_gain", 4),
        ContinuousAttr("capital_loss", 4),
        ContinuousAttr("hours_per_week", 4),
    ],
    strip_trailing_dot=True,
)

CAR = DatasetSpec(
    name="car",
    files=[DATA_DIR / "car.data"],
    columns=["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"],
    class_col="class",
    continuous=[],
)

CMC = DatasetSpec(
    name="cmc",
    files=[DATA_DIR / "cmc.data"],
    columns=[
        "wife_age", "wife_education", "husband_education", "num_children",
        "wife_religion", "wife_working", "husband_occupation",
        "standard_of_living", "media_exposure", "contraceptive_method",
    ],
    class_col="contraceptive_method",
    continuous=[
        ContinuousAttr("wife_age", 5),
        ContinuousAttr("num_children", 8),
    ],
)

MUSHROOM = DatasetSpec(
    name="mushroom",
    files=[DATA_DIR / "mushroom.data"],
    columns=[
        "class", "cap_shape", "cap_surface", "cap_color", "bruises", "odor",
        "gill_attachment", "gill_spacing", "gill_size", "gill_color",
        "stalk_shape", "stalk_root", "stalk_surface_above_ring",
        "stalk_surface_below_ring", "stalk_color_above_ring",
        "stalk_color_below_ring", "veil_type", "veil_color", "ring_number",
        "ring_type", "spore_print_color", "population", "habitat",
    ],
    class_col="class",
    continuous=[],
)

NURSERY = DatasetSpec(
    name="nursery",
    files=[DATA_DIR / "nursery.data"],
    columns=[
        "parents", "has_nurs", "form", "children", "housing", "finance",
        "social", "health", "class",
    ],
    class_col="class",
    continuous=[],
)

ALL_DATASETS = {d.name: d for d in [ADULT, CAR, CMC, MUSHROOM, NURSERY]}
