"""
Small helper to start a local SparkSession consistently across scripts/notebooks.

Runs inside WSL2 (Ubuntu): JDK 17 and PySpark are installed there via
~/venvs/nb-project (see README.md for why plain Windows doesn't work: local
antivirus/EDR resets the local sockets PySpark uses to talk to its Python
worker processes).
"""

import os
import sys
from pathlib import Path

JDK17_HOME_WINDOWS = r"C:\Program Files\Eclipse Adoptium\jdk-17.0.12.7-hotspot"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_spark(app_name="naive-bayes-mapreduce", n_cores="*", shuffle_partitions=None):
    """Create (or fetch) a local SparkSession configured to run on this machine."""
    if os.path.isdir(JDK17_HOME_WINDOWS):
        os.environ["JAVA_HOME"] = JDK17_HOME_WINDOWS
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    # Local-mode Python workers are separate processes: they inherit env vars
    # (so PYTHONPATH) but not the driver's runtime sys.path.insert() calls.
    # Without this, unpickling a broadcast NaiveBayesModel on a worker fails
    # with "No module named 'src'" whenever the caller's cwd isn't the
    # project root (e.g. a notebook launched from notebooks/).
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    existing = os.environ.get("PYTHONPATH", "")
    if root_str not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join([root_str, existing]) if existing else root_str

    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.appName(app_name)
        .master(f"local[{n_cores}]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
    )
    if shuffle_partitions is not None:
        builder = builder.config("spark.sql.shuffle.partitions", str(shuffle_partitions))

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
