"""Local baseline. Run from the repository root with python -m benchmarks.phase2."""
import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

# Disable optional tracing before importing the application.
for key in ("LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"):
    os.environ[key] = "false"
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import psutil
import xgboost
from fastapi.testclient import TestClient

from src.models.evaluate import evaluate_model

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dashboard_rows(n):
    """Match the seven fields in dashboard/app.py. No real transactions or labels."""
    return [dict(TransactionAmt=float(10 * (i % 11)), card1=float(1000 + i),
                 C13=1.0, C14=1.0, V258=0.0, V317=0.0,
                 P_emaildomain=["gmail.com", "yahoo.com", "hotmail.com", "unknown"][i % 4])
            for i in range(n)]


def load_test(directory, columns):
    paths = [directory / name for name in ("X_test.parquet", "Y_test.parquet")]
    x, labels = (pd.read_parquet(p) for p in paths)
    if labels.shape != (len(x), 1) or not x.index.equals(labels.index):
        raise ValueError("Use aligned test files from the same preprocessing run")
    if not x.columns.is_unique or set(x.columns) != set(columns):
        raise ValueError("Feature names must match the saved model exactly")
    y = labels.iloc[:, 0]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Expected both binary classes and no missing labels")
    if not all(pd.api.types.is_numeric_dtype(t) for t in x.dtypes):
        raise ValueError("Use encoded numeric features")
    if not all(np.isfinite(x[c]).all() and not x[c].isna().any() for c in columns):
        raise ValueError("Features must be finite for JSON requests")
    return x.loc[:, columns], y, {p.name: digest(p) for p in paths}


def workload(directory, nodes, n):
    if directory is None:
        return dashboard_rows(n), None, None, {}
    x, y, hashes = load_test(directory, nodes.FEATURE_COLS)
    if n > len(x):
        raise ValueError("Reduce --requests to the test row count or less")
    quality = evaluate_model(nodes.MODEL, x, y, float(nodes.THRESHOLD), "phase2")
    quality.pop("timestamp", None)
    sample = x.sample(n=n, random_state=SEED)
    reference = nodes.MODEL.predict_proba(sample)[:, 1]
    return sample.to_dict("records"), reference, quality, hashes


def expected_policy(score, threshold):
    if score >= threshold:
        return "high", "deny", True
    if score >= threshold * 0.5:
        return "medium", "flag", True
    return "low", "approve", False


def check(response, tx, threshold, reference):
    if response.status_code != 200:
        return "http_" + str(response.status_code)
    body = response.json()
    score = body["fraud_probability"]
    if body["transaction_id"] != tx or not 0 <= score <= 1:
        return "invalid_response"
    if body["errors"]:
        return "agent_error"
    if reference is not None and abs(score - float(reference)) > 1e-6:
        return "score_mismatch"
    policy = body["risk_level"], body["decision"], body["requires_human"]
    if policy != expected_policy(score, threshold):
        return "policy_mismatch"
    if not body["explanation"]:
        return "missing_text"
    if not body["shap_top_features"]:
        return "missing_structured_features"
    return "complete"


def trial(client, rows, threshold, reference):
    process = psutil.Process()
    timings, outcomes, codes, decisions = [], Counter(), Counter(), Counter()
    cpu = time.process_time()
    start = time.perf_counter()
    rss = process.memory_info().rss
    for i, row in enumerate(rows):
        tx = f"phase2-{i}"
        before = time.perf_counter()
        try:
            response = client.post("/predict", json={"transaction_id": tx, "features": row})
        except Exception as exc:
            timings.append(1000 * (time.perf_counter() - before))
            codes["transport_error"] += 1
            outcomes[type(exc).__name__] += 1
        else:
            timings.append(1000 * (time.perf_counter() - before))
            codes[str(response.status_code)] += 1
            try:
                result = check(response, tx, threshold, None if reference is None else reference[i])
                outcomes[result] += 1
                if result in ("complete", "missing_text", "missing_structured_features"):
                    decisions[response.json()["decision"]] += 1
            except (KeyError, ValueError, TypeError):
                outcomes["invalid_response"] += 1
        rss = max(rss, process.memory_info().rss)
    elapsed = time.perf_counter() - start
    return dict(status=codes, outcomes=outcomes, verified_decisions=decisions,
                mean_ms=statistics.mean(timings), median_ms=statistics.median(timings),
                p95_ms=sorted(timings)[math.ceil(0.95 * len(timings)) - 1],
                attempts_per_second=len(rows) / elapsed, complete_per_second=outcomes["complete"] / elapsed,
                cpu_seconds=time.process_time() - cpu, max_sampled_rss_mib=rss / 2**20)


def run(args):
    from api.main import app
    from src.agents import nodes

    rows, reference, quality, hashes = workload(args.data, nodes, args.requests)
    for path in (nodes.MODEL_PATH, nodes.EXPLAINER_PATH):
        hashes[Path(path).name] = digest(Path(path))
    with TestClient(app, raise_server_exceptions=False) as client:
        for i in range(5):
            client.post("/predict", json={"transaction_id": "warmup", "features": rows[i % len(rows)]})
        trials = [trial(client, rows, nodes.THRESHOLD, reference) for _ in range(args.trials)]
    packages = ("numpy", "pandas", "shap", "scikit-learn", "fastapi", "langgraph",
                "httpx", "psutil", "pyarrow", "joblib", "pydantic", "starlette")
    versions = {name: metadata.version(name) for name in packages}
    versions["xgboost"] = xgboost.__version__
    return dict(profile="processed" if args.data else "synthetic_dashboard",
                python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                versions=versions, artifact_sha256=hashes, seed=SEED, warmups=5,
                threshold=float(nodes.THRESHOLD), features=len(nodes.FEATURE_COLS),
                requests_per_trial=args.requests, trials=trials, offline_quality=quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory containing X_test and Y_test Parquet files")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path, help="New aggregate JSON file, never overwritten")
    args = parser.parse_args()
    if min(args.requests, args.trials) < 1:
        parser.error("Counts must be positive")
    # Existing nodes print raw feature values. Keep these out of the result.
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        report = run(args)
    serialized = json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.item())
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(serialized + "\n")
        print("Saved aggregate results.")
    else:
        print(serialized)
    if any(t["outcomes"].get("complete", 0) != args.requests for t in report["trials"]):
        print("Incomplete responses detected. Inspect trials[].outcomes.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
