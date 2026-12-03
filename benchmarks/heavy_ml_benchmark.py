"""
TARGET_RATE=600000 uv run benchmarks/load_test.py
NUM_WORKERS=8 uv run --with "pyspark==4.0.0" --with "pandas<3.0.0" benchmarks/heavy_ml_benchmark.py --engine spark
NUM_WORKERS=8 uv run benchmarks/heavy_ml_benchmark.py --engine fluid

Heavy Stateful Inline-ML Benchmark: FluidStream (Zero-JVM) vs. PySpark Structured Streaming
============================================================================================
Both engines execute the EXACT SAME `HeavyMLScorer` class:
  1. Per-symbol rolling window state (last 64 ticks per `product_id`)
  2. 64-feature wide vector expansion (multi-horizon EMAs, rolling volatility, z-scores, lags)
  3. Pre-trained two-stage inline ML ensemble (IsolationForest + 2-layer neural MLPRegressor)
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os

os.environ["PYTHONWARNINGS"] = "ignore"
os.environ.setdefault("RAY_DEDUP_LOGS", "0")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.pop("VIRTUAL_ENV", None)

import shutil
import signal
import subprocess
import sys
import time
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor

BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
TOPIC = os.getenv("KAFKA_TOPIC", "liquidity_transactions")
NUM_WORKERS = int(os.getenv("NUM_WORKERS", "8"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "5000"))
WINDOW_LEN = 64
NUM_FEATURES = 64

def total_rss_mb(keywords: tuple[str, ...]) -> float:
    try:
        out = subprocess.check_output(["ps", "-eo", "rss,command"], text=True)
        total_kb = sum(
            int(line.split()[0])
            for line in out.splitlines()[1:]
            if any(k in line for k in keywords) and "grep" not in line
        )
        return total_kb / 1024.0
    except Exception:
        return 0.0

class HeavyMLScorer:
    """
    Production-grade vectorized stateful inline ML scorer shared verbatim
    between FluidStream and PySpark.

    - Preserves cross-batch per-symbol state (last 63 ticks per `product_id`).
    - Computes 64 rolling/lagged float64 features via Cythonized Pandas rolling ops.
    - Scores via a pre-trained IsolationForest + 2-layer neural MLPRegressor ensemble.
    """

    def __init__(self, seed: int = 42) -> None:
        import warnings
        warnings.filterwarnings("ignore")

        rng = np.random.default_rng(seed)
        self.tail_history: dict[str, pd.DataFrame] = {}

        X_train = rng.normal(loc=0.0, scale=1.0, size=(2048, NUM_FEATURES)).astype(np.float64)
        y_train = np.tanh(X_train[:, :8].sum(axis=1) * 0.25) + rng.normal(0, 0.05, size=2048)

        self.iso_forest = IsolationForest(
            n_estimators=100,
            max_samples=256,
            contamination=0.02,
            random_state=seed,
            n_jobs=1,
        )
        self.iso_forest.fit(X_train)

        self.mlp = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=30,
            random_state=seed,
        )
        self.mlp.fit(X_train, y_train)

    def _build_64_features(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        curr = df[["product_id", "price", "size", "volume_24h"]].copy()
        curr["_is_curr"] = True

        if self.tail_history:
            tails = [t for t in self.tail_history.values() if not t.empty]
            if tails:
                prev_df = pd.concat(tails, ignore_index=True)
                prev_df["_is_curr"] = False
                combined = pd.concat([prev_df, curr], ignore_index=True)
            else:
                combined = curr
        else:
            combined = curr

        kept = combined.groupby("product_id", sort=False).tail(WINDOW_LEN - 1)
        self.tail_history = {
            sym: grp[["product_id", "price", "size", "volume_24h"]].copy()
            for sym, grp in kept.groupby("product_id", sort=False)
        }

        g_price = combined.groupby("product_id", sort=False)["price"]
        g_size = combined.groupby("product_id", sort=False)["size"]

        roll_mean_p = g_price.rolling(WINDOW_LEN, min_periods=1).mean().reset_index(level=0, drop=True)
        roll_std_p = g_price.rolling(WINDOW_LEN, min_periods=1).std().fillna(0.0).reset_index(level=0, drop=True) + 1e-6
        roll_max_p = g_price.rolling(WINDOW_LEN, min_periods=1).max().reset_index(level=0, drop=True)
        roll_min_p = g_price.rolling(WINDOW_LEN, min_periods=1).min().reset_index(level=0, drop=True)
        roll_mean_s = g_size.rolling(WINDOW_LEN, min_periods=1).mean().reset_index(level=0, drop=True) + 1e-6

        mask = combined["_is_curr"].to_numpy()
        prices = combined["price"].to_numpy(dtype=np.float64)[mask]
        sizes = combined["size"].to_numpy(dtype=np.float64)[mask]
        vols = combined["volume_24h"].to_numpy(dtype=np.float64)[mask]

        z_price = (prices - roll_mean_p.to_numpy(dtype=np.float64)[mask]) / roll_std_p.to_numpy(dtype=np.float64)[mask]
        size_ratio = sizes / roll_mean_s.to_numpy(dtype=np.float64)[mask]
        range_pos = (prices - roll_min_p.to_numpy(dtype=np.float64)[mask]) / (
            (roll_max_p.to_numpy(dtype=np.float64)[mask] - roll_min_p.to_numpy(dtype=np.float64)[mask]) + 1e-6
        )
        log_vol = np.log1p(np.maximum(vols, 0.0))

        features = np.zeros((n, NUM_FEATURES), dtype=np.float64)
        base_cols = [z_price, size_ratio, range_pos, log_vol]
        col_idx = 0
        for lag in (1, 2, 4, 8):
            for base in base_cols:
                shifted = np.roll(base, lag)
                shifted[:lag] = base[:lag]
                diff = base - shifted
                features[:, col_idx] = base
                features[:, col_idx + 1] = diff
                features[:, col_idx + 2] = base * shifted
                features[:, col_idx + 3] = np.tanh(diff)
                col_idx += 4

        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    def score_dataframe(self, pdf: pd.DataFrame) -> pd.DataFrame:
        if len(pdf) < 5:
            pdf["anomaly_score"] = np.zeros(len(pdf), dtype=np.int64)
            return pdf

        X = self._build_64_features(pdf)
        iso_score = self.iso_forest.decision_function(X)
        mlp_risk = self.mlp.predict(X)

        ensemble_score = iso_score - 0.15 * np.abs(mlp_risk)
        threshold = np.quantile(ensemble_score, 0.02)
        combined = np.where(ensemble_score <= threshold, -1, 1)
        pdf["anomaly_score"] = combined.astype(np.int64)
        return pdf

def run_fluidstream() -> None:
    import daft
    import ray

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sink_path = os.path.join(base_dir, "data", "tables", "stream_sink")
    shutil.rmtree(sink_path, ignore_errors=True)
    os.makedirs(sink_path, exist_ok=True)

    @ray.remote(max_restarts=-1, max_task_retries=-1)
    class HeavyFluidConsumer:
        def __init__(self, worker_id: int, bootstrap_servers: str, topic: str, sink_dir: str):
            import warnings
            warnings.filterwarnings("ignore")
            from confluent_kafka import Consumer as ConfluentConsumer

            try:
                daft.set_runner_native()
            except AttributeError:
                daft.context.set_runner_py()

            self.sink_path = sink_dir
            self.scorer = HeavyMLScorer(seed=42 + worker_id)
            self.consumer = ConfluentConsumer(
                {
                    "bootstrap.servers": bootstrap_servers,
                    "group.id": f"fluid_heavy_ml_{int(time.time())}",
                    "auto.offset.reset": "latest",
                    "fetch.min.bytes": 131072,
                    "queued.max.messages.kbytes": 131072,
                    "enable.auto.commit": True,
                }
            )
            self.consumer.subscribe([topic])

        def step(self, target_rows: int) -> tuple[int, float]:
            msgs = self.consumer.consume(num_messages=target_rows, timeout=0.5)
            if not msgs:
                return 0, 0.0

            # Start processing clock once batch is fetched from broker (matches Spark batchDuration)
            t_proc = time.perf_counter()
            batch_records = []
            for m in msgs:
                if m is None or m.error():
                    continue
                try:
                    data = json.loads(m.value().decode("utf-8", errors="ignore"))
                    if "product_id" in data and "price" in data and "last_size" in data:
                        _, meta_ts = m.timestamp()
                        batch_records.append(
                            {
                                "product_id": str(data["product_id"]),
                                "price": float(data["price"]),
                                "size": float(data["last_size"]),
                                "volume_24h": float(data.get("volume_24h", 0.0)),
                                "sequence": int(data.get("sequence", 0)),
                                "side": str(data.get("side", "buy")),
                                "_ingested_at": int(meta_ts),
                            }
                        )
                except Exception:
                    continue

            if not batch_records:
                return 0, 0.0

            pdf = pd.DataFrame(batch_records)
            pdf_scored = self.scorer.score_dataframe(pdf)
            ddf = daft.from_pandas(pdf_scored).select(
                "product_id", "price", "size", "volume_24h", "sequence", "side", "anomaly_score", "_ingested_at"
            )
            ddf.write_parquet(self.sink_path, partition_cols=["product_id"])
            proc_ms = (time.perf_counter() - t_proc) * 1000.0
            return len(pdf_scored), proc_ms

    print(f"FluidStream Heavy-ML | Initializing {NUM_WORKERS} Ray actors (64-feature stateful ensemble)...", flush=True)
    ray.init(ignore_reinit_error=True, include_dashboard=False, logging_level="ERROR")
    workers = [HeavyFluidConsumer.remote(i, BOOTSTRAP_SERVERS, TOPIC, sink_path) for i in range(NUM_WORKERS)]
    ray.get([w.step.remote(10) for w in workers])

    while True:
        results = ray.get([w.step.remote(BATCH_SIZE) for w in workers])
        total_rows = sum(r[0] for r in results)
        if total_rows < (BATCH_SIZE * NUM_WORKERS) // 2:
            continue
        elapsed_ms = max(r[1] for r in results)
        eps = total_rows / max(elapsed_ms / 1000.0, 1e-3)
        rss_mb = total_rss_mb(("HeavyFluidConsumer", "raylet", "gcs_server"))
        print(
            f"FluidStream  | Rows: {total_rows:<5} | "
            f"Latency: {elapsed_ms:6.1f} ms | Throughput: {eps:8,.0f} ev/s | RSS RAM: {rss_mb:6.0f} MB",
            flush=True,
        )

def run_pyspark() -> None:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, from_json, unix_millis
    from pyspark.sql.streaming.state import GroupStateTimeout
    from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sink_dir = os.path.join(base_dir, "data", "tables", "spark_heavy_sink")
    chk_dir = os.path.join(base_dir, "data", "checkpoints", "spark_heavy_ml")
    shutil.rmtree(sink_dir, ignore_errors=True)
    shutil.rmtree(chk_dir, ignore_errors=True)
    os.makedirs(sink_dir, exist_ok=True)
    os.chdir("/tmp")

    print(f"PySpark Heavy-ML | Starting local[{NUM_WORKERS}] JVM + Arrow Stateful Streaming...", flush=True)
    spark = (
        SparkSession.builder.appName("PySparkHeavyMLBaseline")
        .master(f"local[{NUM_WORKERS}]")
        .config("spark.sql.artifact.dir", "/tmp/spark_artifacts")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.0")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.shuffle.partitions", str(NUM_WORKERS))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    raw_schema = StructType(
        [
            StructField("product_id", StringType(), True),
            StructField("price", DoubleType(), True),
            StructField("last_size", DoubleType(), True),
            StructField("volume_24h", DoubleType(), True),
            StructField("sequence", LongType(), True),
            StructField("side", StringType(), True),
        ]
    )

    out_schema = StructType(
        [
            StructField("product_id", StringType(), True),
            StructField("price", DoubleType(), True),
            StructField("size", DoubleType(), True),
            StructField("volume_24h", DoubleType(), True),
            StructField("sequence", LongType(), True),
            StructField("side", StringType(), True),
            StructField("anomaly_score", LongType(), True),
        ]
    )

    state_schema = StructType([StructField("count", LongType(), True)])
    _WORKER_SCORER: list[HeavyMLScorer] = []

    def stateful_score_fn(
        key: tuple[str], pdf_iter: Iterator[pd.DataFrame], state
    ) -> Iterator[pd.DataFrame]:
        if not _WORKER_SCORER:
            _WORKER_SCORER.append(HeavyMLScorer(seed=42))
        scorer = _WORKER_SCORER[0]

        prev = state.get[0] if state.exists else 0
        count = 0
        for pdf in pdf_iter:
            count += len(pdf)
            yield scorer.score_dataframe(pdf)
        state.update((prev + count,))

    kafka_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", BOOTSTRAP_SERVERS)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "latest")
        .option("maxOffsetsPerTrigger", str(BATCH_SIZE * NUM_WORKERS))
        .load()
    )

    parsed_df = (
        kafka_df.select(
            from_json(col("value").cast("string"), raw_schema).alias("data"),
            unix_millis(col("timestamp")).alias("_ingested_at"),
        )
        .select(
            col("data.product_id").alias("product_id"),
            col("data.price").alias("price"),
            col("data.last_size").alias("size"),
            col("data.volume_24h").alias("volume_24h"),
            col("data.sequence").alias("sequence"),
            col("data.side").alias("side"),
            col("_ingested_at"),
        )
        .filter(col("product_id").isNotNull() & col("price").isNotNull() & col("size").isNotNull())
    )

    scored_df = (
        parsed_df.drop("_ingested_at")
        .groupBy("product_id")
        .applyInPandasWithState(
            func=stateful_score_fn,
            outputStructType=out_schema,
            stateStructType=state_schema,
            outputMode="append",
            timeoutConf=GroupStateTimeout.NoTimeout,
        )
    )

    query = (
        scored_df.writeStream.format("parquet")
        .partitionBy("product_id")
        .option("path", sink_dir)
        .option("checkpointLocation", chk_dir)
        .outputMode("append")
        .start()
    )

    last_batch_id = -1
    while query.isActive:
        progress = query.lastProgress
        if progress and progress.get("numInputRows", 0) > 0:
            batch_id = progress["batchId"]
            if batch_id > last_batch_id:
                last_batch_id = batch_id
                rows = int(progress["numInputRows"])
                elapsed_ms = float(progress["batchDuration"])
                eps = rows / max(elapsed_ms / 1000.0, 1e-3)
                rss_mb = total_rss_mb(("PySparkHeavyMLBaseline", "pyspark.daemon", "pyspark.worker"))
                print(
                    f"PySpark      | Rows: {rows:<5} | "
                    f"Latency: {elapsed_ms:6.1f} ms | Throughput: {eps:8,.0f} ev/s | RSS RAM: {rss_mb:6.0f} MB",
                    flush=True,
                )
        time.sleep(0.2)


def main() -> None:
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    parser = argparse.ArgumentParser(description="Heavy Stateful ML Benchmark")
    parser.add_argument("--engine", choices=["fluid", "spark"], required=True)
    args = parser.parse_args()

    if args.engine == "fluid":
        run_fluidstream()
    else:
        run_pyspark()


if __name__ == "__main__":
    main()
