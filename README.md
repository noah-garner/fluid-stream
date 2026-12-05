<!-- markdownlint-disable-file MD041 -->
![Fluid Data Systems](assets/banner.png)

# FluidStream: Zero-JVM Distributed Stream Engine

A high-throughput, zero-copy stream processing reference architecture built on **Redpanda**, **Ray**, and **Daft**—engineered to replace expensive Spark and Flink pipelines for real-time analytics, telemetry, fraud detection, and inline ML.

▶ **[Watch the 60-Second Head-to-Head Benchmark: FluidStream vs. PySpark](https://www.youtube.com/watch?v=mBJBP8iWN6w)**  
▶ **[Watch the 90-Second Live Chaos Failover Demo](https://www.youtube.com/watch?v=DAKHyepB16U)**  

## Performance & Cloud Cost Benchmark

Measured head-to-head on identical bare-metal hardware (Ryzen 9 9950X3D, 64GB DDR5-6000, Samsung 9100 PRO NVMe; 8 workers, 64-feature stateful IsolationForest + MLPRegressor over compact float64 payloads via [benchmarks/heavy_ml_benchmark.py](benchmarks/heavy_ml_benchmark.py)):

| Metric | PySpark (Measured Baseline) | FluidStream (Measured Baseline) | Enterprise Scale (10x Workload)* |
| :--- | :--- | :--- | :--- |
| **Sustained Throughput** | ≈ 185,000 ev/s | **1,000,000+ ev/s** *(peak 1.08M)* | **5.5x higher throughput per core** |
| **Micro-Batch Latency** | 210 – 250 ms *(600ms+ GC spikes)* | **37 – 43 ms** *(flat)* | **5.5x lower P99 latency** |
| **Cluster Footprint\*** | 5 – 6 nodes (c6i.2xlarge) | **1 node (c6i.2xlarge)** | **45+ fewer cloud nodes required** |
| **Raw 24/7 AWS EC2\*** | $1,370 – $1,640 / mo | **$248 / mo** | **$11,200+ / mo saved** *(raw EC2)* |
| **Est. Managed Platform Spend\*\*** | ≈ $3,400 – $4,100 / mo | **≈ $400 / mo** *(self-hosted)* | **$28,000+ / mo saved** *($336k+/yr)* |

> **\*Hardware Equivalence:** Extrapolated from observed per-worker throughput using on-demand AWS c6i.2xlarge pricing (8 vCPU, 16 GB RAM @ $0.34/hr × 730 hrs/mo). **10x Workload** represents either 10M compact events/sec or ~1M–2M rich JSON/Protobuf events/sec with heavier serialization overhead.  
> **\*\*Managed Platform Multiplier:** Reflects typical ≈ 2.5x total run-rate for managed Databricks Jobs/DLT (EC2 + DBU licensing) or managed Flink clusters compared to self-hosted Redpanda + Ray on EC2.

## Architecture

```mermaid
%%{init: {'theme': 'dark', 'flowchart': { 'nodeSpacing': 18, 'rankSpacing': 32, 'wrappingWidth': 320 }, 'themeVariables': { 'lineColor': '#8b949e' }}}%%
flowchart TD
    A["<b>Coinbase WebSocket</b><br/>12 Pairs · L2 + Matches"] --> B["<b>Redpanda Broker</b><br/>C++ · 4 Partitions"]

    B --> C1["<b>Ray Actor 1</b><br/>NumPy + IsolationForest"]
    B --> C2["<b>Ray Actor 2</b><br/>NumPy + IsolationForest"]
    B --> C3["<b>Ray Actor 3</b><br/>NumPy + IsolationForest"]
    B --> C4["<b>Ray Actor 4</b><br/>NumPy + IsolationForest"]

    C1 & C2 & C3 & C4 --> D[("<b>Daft Rust Writer</b><br/>Partitioned Parquet Sink")]

    D --> E["<b>DuckDB + Streamlit</b><br/>Live Anomaly Dashboard"]

    style A fill:#161b22,stroke:#30363d,color:#f0f6fc
    style B fill:#161b22,stroke:#ff2a6d,color:#f0f6fc
    style C1 fill:#161b22,stroke:#00f2fe,color:#f0f6fc
    style C2 fill:#161b22,stroke:#00f2fe,color:#f0f6fc
    style C3 fill:#161b22,stroke:#00f2fe,color:#f0f6fc
    style C4 fill:#161b22,stroke:#00f2fe,color:#f0f6fc
    style D fill:#161b22,stroke:#30363d,color:#f0f6fc
    style E fill:#161b22,stroke:#00f2fe,color:#f0f6fc
```

## Key Architectural Features

* **C-Level Network Ingestion (Redpanda + librdkafka):** Connects directly to Redpanda partitions via librdkafka, bypassing heavy JVM deserialization and query planners to pull raw event bytes into RAM at sub-millisecond latency.
* **Stateful Distributed Orchestration (Ray):** Spawns a pool of isolated `@ray.remote` worker actors across compute nodes, decoupling network consumption and inline ML scoring from the main driver thread with automatic offset-checkpoint fault recovery.
* **Zero-Copy Columnar Storage (Daft + Apache Arrow):** Evaluates price velocity and volume ratios through scikit-learn IsolationForest models in memory, then uses Daft's Rust execution engine to write partitioned Parquet blocks in parallel.
* **Sub-10ms Analytical Telemetry (DuckDB + Streamlit):** Queries partitioned Parquet storage directly via DuckDB to power a live anomaly dashboard without a separate OLAP database.

## Repository Structure

* `src/fetch_feed.py` — Asynchronous WebSocket client streaming live order book and trade ticks into Redpanda across 12 markets.
* `src/fluid_stream.py` — Distributed Ray actor pool running inline IsolationForest anomaly detection and Daft Parquet writes.
* `src/dashboard.py` — Real-time DuckDB and Streamlit telemetry dashboard highlighting the top 4 most anomalous seconds inside the rolling 30-second window (with dot size scaled by total anomaly volume).
* `benchmarks/load_test.py` — Synthetic high-throughput load generator for reproducible multi-core stress testing.
* `benchmarks/pyspark_baseline.py` — Idiomatic PySpark Structured Streaming baseline (`mapInPandas` + Apache Arrow) executing the identical inline IsolationForest workload for head-to-head throughput, latency, and RSS memory benchmarking.
* `benchmarks/heavy_ml_benchmark.py` — Side-by-side 1,000,000+ events/sec stateful 64-feature ML ensemble benchmark (`IsolationForest` + `MLPRegressor`) comparing FluidStream (`--engine fluid`) against PySpark Structured Streaming (`--engine spark`) with live DuckDB/Streamlit telemetry.
* `examples/iceberg_rest_sink.py` — Reference production sink demonstrating zero-JVM atomic commits and Redpanda offset watermark recovery against an open Apache Iceberg REST Catalog.

## Quickstart

Ensure Docker (for Redpanda) and `uv` are installed, then launch the pipeline across three terminal panes:

```bash
# 1. Clone and sync dependencies
git clone https://github.com/noah-garner/fluid-stream.git && cd fluid-stream
uv sync

# 2. Start Redpanda (pre-configured with 4 default partitions)
docker compose up -d --wait

# 3. Run the ingestion feed, distributed Ray workers, and live dashboard
uv run src/fetch_feed.py
uv run src/fluid_stream.py
uv run streamlit run src/dashboard.py
```

Once running, inspect the `liquidity_transactions` topic in the [Redpanda Console](http://localhost:8080/topics/liquidity_transactions) or open the [live ML anomaly dashboard](http://localhost:8501).

## Consulting & Advisory

I help high-growth engineering teams offload expensive, serialization-bound Spark, Flink, and Databricks streaming pipelines onto lean Python-and-Rust engines that sink directly into your existing Apache Iceberg or Delta lakehouse—slashing compute costs without touching your batch warehouse.

* **Get in Touch:** Connect with me on [LinkedIn](https://www.linkedin.com/in/noah-douglas-garner/) or schedule a brief [Technical Exploration Call](https://calendly.com/fluid-data-systems/technical-exploration-call) to walk through your architecture.
