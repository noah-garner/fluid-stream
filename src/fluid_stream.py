"""
NUM_WORKERS=4 uv run src/fluid_stream.py

Distributed Zero-JVM Stream Engine: Orchestrates isolated Ray worker actors running
inline IsolationForest anomaly detection and zero-copy Daft Parquet writes.
"""

import os

print("FluidStream | Loading Rust/Arrow execution engine & Ray runtime...", flush=True)

os.environ.setdefault("RAY_DEDUP_LOGS", "0")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.pop("VIRTUAL_ENV", None)

import time
import json
import daft
import ray
import subprocess
from sklearn.ensemble import IsolationForest
import pandas as pd
import numpy as np

def total_fluid_rss_mb() -> float:
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "rss,command"], text=True
        )
        total_kb = sum(
            int(line.split()[0])
            for line in out.splitlines()[1:]
            if any(k in line for k in ("fluid_stream", "FluidStreamConsumer", "raylet", "gcs_server"))
            and "grep" not in line
        )
        return total_kb / 1024.0
    except Exception:
        return 0.0

class AnomalyScorer:
    def __init__(self):
        self.model = IsolationForest(contamination=0.05, random_state=42)

    def score_dataframe(self, pdf):
        if len(pdf) < 5:
            pdf["anomaly_score"] = np.zeros(len(pdf), dtype=np.int64)
            return pdf
            
        price_np = pdf["price"].to_numpy()
        size_np = pdf["size"].to_numpy()
        
        price_velocity = np.diff(price_np, prepend=0.0)
        rolling_mean = pd.Series(size_np).rolling(window=5, min_periods=1).mean().to_numpy()
        size_velocity_ratio = np.where(rolling_mean == 0, 1.0, size_np / rolling_mean)
        
        X = np.column_stack((price_velocity, size_velocity_ratio))
        pdf["anomaly_score"] = self.model.fit_predict(X)
        return pdf

@ray.remote(max_restarts=-1, max_task_retries=-1)
class FluidStreamConsumer:
    def __init__(self, bootstrap_servers, topic, sink_path):
        try:
            daft.set_runner_native()
        except AttributeError:
            daft.context.set_runner_py()

        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.sink_path = sink_path
        self.scorer = AnomalyScorer()
        self.is_running = True

    def start_streaming(self):
        from confluent_kafka import Consumer as ConfluentConsumer, KafkaError
        
        print(f"Client socket listening on: '{self.topic}'")
        
        conf = {
            'bootstrap.servers': self.bootstrap_servers,
            'group.id': 'fluid_stream_group',
            'auto.offset.reset': 'earliest',
            "session.timeout.ms": 6000,
            "heartbeat.interval.ms": 2000,   
            'enable.auto.commit': True
        }
        
        consumer = ConfluentConsumer(conf)
        consumer.subscribe([self.topic])
        
        batch_records = []
        last_flush_time = time.time()
        
        try:
            while self.is_running:
                msg = consumer.poll(timeout=0.1)
                
                if msg is None:
                    if len(batch_records) > 0 and (time.time() - last_flush_time >= 2.0):
                        self.flush_batch(batch_records)
                        batch_records = []
                        last_flush_time = time.time()
                    continue
                    
                if msg.error():
                    if msg.error().code() != KafkaError._PARTITION_EOF:
                        print(f"Broker Error: {msg.error()}")
                    continue
                    
                try:
                    raw_val = msg.value().decode('utf-8', errors='ignore')
                    data = json.loads(raw_val)
                    
                    if "product_id" in data and "price" in data and "last_size" in data:
                        meta_offset = msg.offset()
                        meta_ts_type, meta_timestamp = msg.timestamp()
                        
                        batch_records.append({
                            "product_id": str(data["product_id"]),
                            "price": float(data["price"]),
                            "size": float(data["last_size"]),
                            "volume_24h": float(data.get("volume_24h", 0.0)),
                            "sequence": int(data.get("sequence", 0)),
                            "side": str(data.get("side", "buy")),
                            "offset_val": int(meta_offset),
                            "_ingested_at": int(meta_timestamp)
                        })
                except Exception as parse_err:
                    print(f"Parse Error: {parse_err}", flush=True)
                    
                if len(batch_records) >= 5000 or (time.time() - last_flush_time >= 2.0 and len(batch_records) > 0):
                    self.flush_batch(batch_records)
                    batch_records = []
                    last_flush_time = time.time()

        finally:
            consumer.close()

    def flush_batch(self, batch_records):
        try:
            t0 = time.perf_counter()
            pdf = pd.DataFrame(batch_records)
            pdf_scored = self.scorer.score_dataframe(pdf)

            df_gold = daft.from_pandas(pdf_scored).select(
                "product_id", "price", "size", "volume_24h", "sequence", "side", "anomaly_score", "_ingested_at"
            )

            df_gold.write_parquet(self.sink_path, partition_cols=["product_id"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            eps = len(pdf_scored) / (elapsed_ms / 1000.0)
            rss_mb = total_fluid_rss_mb()
            print(
                f"Fluid Stream | Rows: {len(pdf_scored):<5} | "
                f"Latency: {elapsed_ms:6.1f} ms | Throughput: {eps:8,.0f} ev/s | RSS RAM: {rss_mb:6.0f} MB",
                flush=True,
            )
        except Exception as e:
            print(f"Write Error: {e}")

    def stop_streaming(self):
        self.is_running = False

def main():
    bootstrap_servers = "localhost:19092"
    topic = "liquidity_transactions"
    num_workers = int(os.getenv("NUM_WORKERS", "4"))
    
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sink_path = os.path.join(base_dir, "data", "tables", "stream_sink")
    os.makedirs(sink_path, exist_ok=True)

    print("FluidStream | Initializing local Ray runtime...", flush=True)
    ray.init(
        runtime_env={"env_vars": {"VIRTUAL_ENV": os.environ.get("VIRTUAL_ENV", "")}},
        ignore_reinit_error=True,
        include_dashboard=False,
        logging_level="ERROR",
    )
    
    workers = [
        FluidStreamConsumer.remote(bootstrap_servers, topic, sink_path)
        for _ in range(num_workers)
    ]
    print(f"FluidStream | Spawning {num_workers} Ray actors & joining Redpanda consumer group...", flush=True)
    ray.get([w.start_streaming.remote() for w in workers])

if __name__ == "__main__":
    main()
