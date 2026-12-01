"""
uv run --with "pyiceberg[sql-sqlite]" examples/iceberg_rest_sink.py

Production Sink Pattern: Atomic Apache Iceberg (Open REST Catalog) + Offset Watermarks.
Replaces raw Parquet writes in `src/fluid_stream.py` (`flush_batch`) for strict
exactly-once lakehouse commits across SIGKILL crashes and consumer-group rebalances.
"""

import daft
import pyarrow as pa
from pyiceberg.catalog import Catalog, load_catalog
from pyiceberg.catalog.sql import SqlCatalog
import pyarrow.parquet as pq
import multiprocessing as mp
import os
import shutil
import signal
import tempfile
import time

def get_committed_watermarks(table) -> dict[int, int]:
    snap = table.current_snapshot()
    if not snap or not snap.summary:
        return {}
    props = snap.summary.additional_properties
    return {
        int(k.removeprefix("redpanda.offset.p")): int(v)
        for k, v in props.items()
        if k.startswith("redpanda.offset.p")
    }

def commit_batch_atomic(
    scored_batch: pa.Table,
    partition_offsets: dict[int, int],
    catalog: Catalog | None = None,
    catalog_uri: str = "http://localhost:8181",
    table_ident: str = "telemetry.liquidity_anomalies",
) -> None:
    cat = catalog or load_catalog("rest", uri=catalog_uri)
    table = cat.load_table(table_ident)

    arrow_payload = daft.from_arrow(scored_batch).to_arrow()
    watermark_props = {
        f"redpanda.offset.p{partition}": str(offset)
        for partition, offset in partition_offsets.items()
    }
    table.append(arrow_payload, snapshot_properties=watermark_props)

def crashing_worker(catalog_uri: str, warehouse_uri: str, ready_event) -> None:
    cat = SqlCatalog("local", uri=catalog_uri, warehouse=warehouse_uri)
    tbl = cat.load_table("telemetry.liquidity_anomalies")
    uncommitted = pa.table({"offset": list(range(100, 200)), "anomaly_score": [0.95] * 100})
    orphan_path = f"{tbl.location().removeprefix('file://')}/data/orphan_100_199.parquet"
    os.makedirs(os.path.dirname(orphan_path), exist_ok=True)
    pq.write_table(uncommitted, orphan_path)
    ready_event.set()
    time.sleep(30)

if __name__ == "__main__":
    
    tmp_dir = tempfile.mkdtemp(prefix="fluid_iceberg_")
    catalog_uri = f"sqlite:///{tmp_dir}/catalog.db"
    warehouse_uri = f"file://{tmp_dir}/warehouse"

    try:
        local_cat = SqlCatalog("local", uri=catalog_uri, warehouse=warehouse_uri)
        local_cat.create_namespace_if_not_exists("telemetry")
        schema_sample = pa.table({"offset": pa.array([0], type=pa.int64()), "anomaly_score": pa.array([0.0], type=pa.float64())})
        local_cat.create_table_if_not_exists("telemetry.liquidity_anomalies", schema=schema_sample.schema)

        batch_1 = pa.table({"offset": list(range(0, 100)), "anomaly_score": [0.1] * 100})
        commit_batch_atomic(batch_1, partition_offsets={0: 99}, catalog=local_cat)
        tbl = local_cat.load_table("telemetry.liquidity_anomalies")
        print(f"[1] Committed 0..99         | Watermark: {get_committed_watermarks(tbl)} | Rows: {len(tbl.scan().to_arrow())}")

        ready = mp.Event()
        proc = mp.Process(target=crashing_worker, args=(catalog_uri, warehouse_uri, ready))
        proc.start()
        ready.wait()
        os.kill(proc.pid, signal.SIGKILL)
        proc.join()
        tbl.refresh()
        print(f"[2] SIGKILL mid-100..199    | Watermark: {get_committed_watermarks(tbl)} | Rows: {len(tbl.scan().to_arrow())}")

        resume_offset = get_committed_watermarks(tbl)[0] + 1
        batch_2 = pa.table({"offset": list(range(resume_offset, 150)), "anomaly_score": [0.2] * 50})
        commit_batch_atomic(batch_2, partition_offsets={0: 149}, catalog=tbl.catalog)
        tbl.refresh()
        rows = sorted(tbl.scan().to_arrow()["offset"].to_pylist())

        assert rows == list(range(0, 150))
        
        print(f"[3] Rebalance 100..149      | Watermark: {get_committed_watermarks(tbl)} | Rows: {len(rows)} (0 dupes, 0 gaps)")
        data_dir = f"{tbl.location().removeprefix('file://')}/data"
        disk_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".parquet"))
        manifest_files = sorted(os.path.basename(task.file.file_path) for task in tbl.scan().plan_files())
        print(f"[Disk vs Manifest] On disk: {len(disk_files)} parquet files (incl. orphan_100_199.parquet) | Iceberg manifest: {len(manifest_files)} files")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
