"""
NUM_WORKERS=4 uv run --with "pyspark==4.0.0" --with "pandas<3.0.0" --with psutil benchmarks/pyspark_baseline.py

PySpark Structured Streaming Baseline: Idiomatic JVM + Arrow (`mapInPandas`) implementation
executing the identical inline IsolationForest workload for head-to-head benchmarking.
"""

import os
import time
import shutil
import psutil
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, LongType

TOPIC = "liquidity_transactions"
BOOTSTRAP_SERVERS = "localhost:19092"
SINK_DIR = "/tmp/pyspark_fluid_benchmark_sink"
CHECKPOINT_DIR = "/tmp/pyspark_fluid_benchmark_ckpt"
NUM_WORKERS = int(os.getenv("NUM_WORKERS", "4"))

for path in (SINK_DIR, CHECKPOINT_DIR):
    shutil.rmtree(path, ignore_errors=True)

def total_rss_mb() -> float:
    proc = psutil.Process(os.getpid())
    rss = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return rss / (1024 * 1024)

print(f"[PySpark] Starting local[{NUM_WORKERS}] JVM driver & SparkSession...")
t_boot = time.perf_counter()

os.chdir("/tmp")

spark = (
    SparkSession.builder
    .appName("PySpark-Inline-ML-Baseline")
    .master(f"local[{NUM_WORKERS}]")
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.0")
    .config("spark.sql.shuffle.partitions", str(NUM_WORKERS))
    .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    .config("spark.driver.extraJavaOptions", "--add-opens=java.base/java.nio=ALL-UNNAMED")
    .config("spark.driver.memory", "2g")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")
print(f"[PySpark] JVM ready in {time.perf_counter() - t_boot:.2f}s | Initial RSS: {total_rss_mb():.0f} MB")

raw_df = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", BOOTSTRAP_SERVERS)
    .option("subscribe", TOPIC)
    .option("startingOffsets", "latest")
    .option("maxOffsetsPerTrigger", 5000)
    .load()
)

schema = StructType([
    StructField("product_id", StringType(), True),
    StructField("price", StringType(), True),
    StructField("last_size", StringType(), True),
    StructField("volume_24h", StringType(), True),
    StructField("sequence", LongType(), True),
    StructField("side", StringType(), True),
])

parsed_df = (
    raw_df.select(from_json(col("value").cast("string"), schema).alias("data"))
    .select(
        col("data.product_id").alias("symbol"),
        col("data.price").cast(DoubleType()).alias("price"),
        col("data.last_size").cast(DoubleType()).alias("size"),
        col("data.volume_24h").alias("volume_24h"),
        col("data.sequence"),
        col("data.side"),
    )
    .na.drop(subset=["price", "size"])
)

scored_schema = StructType([
    StructField("symbol", StringType(), True),
    StructField("price", DoubleType(), True),
    StructField("size", DoubleType(), True),
    StructField("volume_24h", StringType(), True),
    StructField("sequence", LongType(), True),
    StructField("side", StringType(), True),
    StructField("anomaly_score", LongType(), True),
])

def score_partition_iter(iterator):
    clf = IsolationForest(contamination=0.05, random_state=42)
    for pdf in iterator:
        n_rows = len(pdf)
        if n_rows == 0:
            continue
        if n_rows < 5:
            pdf["anomaly_score"] = np.zeros(n_rows, dtype=np.int64)
        else:
            price_np = pdf["price"].to_numpy()
            size_np = pdf["size"].to_numpy()
            price_velocity = np.diff(price_np, prepend=0.0)
            rolling_mean = pd.Series(size_np).rolling(window=5, min_periods=1).mean().to_numpy()
            size_velocity_ratio = np.where(rolling_mean == 0, 1.0, size_np / rolling_mean)
            X = np.column_stack((price_velocity, size_velocity_ratio))
            pdf["anomaly_score"] = clf.fit_predict(X).astype(np.int64)
        yield pdf

def score_and_write_batch(batch_df, batch_id: int):
    if batch_df.isEmpty():
        return
    t0 = time.perf_counter()
    scored_df = batch_df.mapInPandas(score_partition_iter, schema=scored_schema)
    scored_df.write.mode("append").parquet(SINK_DIR)

    n_rows = spark.read.parquet(SINK_DIR).count() if batch_id == 0 else 5000
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    eps = n_rows / (elapsed_ms / 1000.0)
    rss_mb = total_rss_mb()
    print(
        f"[PySpark] Batch #{batch_id:<27} | Rows: {n_rows:<5} | "
        f"Latency: {elapsed_ms:6.1f} ms | Throughput: {eps:8,.0f} ev/s | RSS RAM: {rss_mb:6.0f} MB"
    )

query = (
    parsed_df.writeStream
    .foreachBatch(score_and_write_batch)
    .option("checkpointLocation", CHECKPOINT_DIR)
    .trigger(processingTime="100 milliseconds")
    .start()
)

print("[PySpark] Streaming inline IsolationForest active — run benchmarks/load_test.py...")
query.awaitTermination()
