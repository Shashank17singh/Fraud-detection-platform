# Phase 2 | Measure the existing fraud pipeline

The goal is to capture current behavior before fixing any model, feature, policy or API code.
Base revision is 3c69f0b. Nothing here starts a server or calls Railway.

## Two different questions

1. Does the saved model still reproduce its historical scores on the processed test set? Run the full offline evaluation with both files from the same preprocessing run. The original threshold was selected on this test set, so these scores measure reproducibility only. We need an untouched later time period to estimate future performance.
2. Does the service return the right response for the inputs it receives? FastAPI TestClient sends a request inside the Python process. It exercises validation, LangGraph, XGBoost, SHAP and response serialization. We can isolate these costs without network traffic, a cloud bill or live user data. Network delay, dashboard rendering, cold starts, concurrent capacity and production costs remain unmeasured.

Each run uses one client, five warm-ups, then three trials of 50 sequential requests.
The synthetic profile repeats 50 dashboard-shaped inputs with seven fields. Its scores have no ground truth.
The processed profile compares API scores against direct batch predictions on a fixed sample (seed 42, absolute tolerance 0.000001). Quality metrics use the full processed dataset.
A complete response requires HTTP 200, matching ID, valid score, consistent policy, no reported errors, text and nonempty structured attribution. It does not establish whether an analyst actually received a case or whether an explanation is faithful.

## Run locally with Python 3.12

Use only your own trusted model files. Loading a joblib pickle can execute code. Verify origin before running any command that imports the application. The API prefers data/models over notebooks/data/models if a production bundle exists there. Use the same artifacts across trials.
Only two processed files are needed. Keep the original data, models and generated reports out of commits. The result contains aggregates, software versions and file fingerprints. Review it before sharing.

From the project root in Windows PowerShell, after switching to the Phase 2 branch:

```powershell
py -3.12 -m venv ..\fraud-bench
$py = "..\fraud-bench\Scripts\python.exe"
& $py -m pip install -r benchmarks/requirements.txt
& $py -m pip check
& $py -m unittest discover -s tests -v
& $py -m benchmarks.phase2 --data notebooks/data/processed --output ../phase2-real.json
```

If your Parquet files live elsewhere, pass their directory after --data. The expected names are X_test.parquet and Y_test.parquet. They must be in the same order. Matching dimensions cannot detect a shuffled label file with reset indexes. Do not substitute raw rows, zero-fill missing columns or rebuild this split to improve results.

For macOS or Linux use python3.12 -m venv ../fraud-bench and replace `& $py` with `../fraud-bench/bin/python`. For a synthetic run, omit --data and choose a different output filename. A report is never overwritten. Use the same interpreter, versions, CPU resources, idle machine and identical input hashes for comparisons. Save pip freeze locally for the full resolved environment.

## Reading results

- Expected failures document existing bugs. Remove each expectedFailure decorator when correcting its underlying issue, then require that test to pass normally.
- The runner exits with code 1 after writing a report if even one response is incomplete. Check trials[].outcomes. If no report was written, inspect the first error for a version, schema, path or file conflict. Do not share raw data or debug logs.
- The 95th percentile is the 48th sorted duration out of 50 attempts. Durations include the in-process client request. Throughput includes validation and measurement overhead. CPU seconds are process time. Resident memory is sampled before and after requests and includes the loaded dataset when provided. Short peaks may be missed.
- Compare trial medians across revisions. Keep failures visible alongside latency. A quick incomplete report cannot count as a successful result.
- Undo by switching back to your previous branch. This benchmark changes no production files. Its virtual environment and result files live outside the repository.

## Decision record

The saved XGBoost model carries version 3.4.0. Loading with the production pin 2.1.4 gave a serialization warning. Both versions gave the same decisions for the 50 dashboard examples in a separate batch comparison, but the largest score difference was about 0.0002293. This narrow test cannot establish equivalence near either policy boundary. Benchmark dependencies pin the model version separately. Application dependencies remain unchanged.
The reference host used Python 3.12.16 on Linux x86-64. Windows installation remains unverified.

## Practice

Trace one score just below the saved threshold. Predict the route and check the policy boundary test. Explain why a correct route alone is insufficient evidence of model quality.

1. What does an HTTP 200 response establish about an explanation?
2. Why compare predictions on the same rows with the same model fingerprint?
3. Why can a historical test set reproduce a score and still give an optimistic quality estimate?

Further reading: [FastAPI testing](https://fastapi.tiangolo.com/tutorial/testing/), [XGBoost model serialization](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html), [joblib loading](https://joblib.readthedocs.io/en/stable/generated/joblib.load.html).

## Reference run on synthetic dashboard inputs

The trained model matches the repository blob. The saved explainer could not be transferred here, so this run used a local replacement built with src.explainibility.shap_explainer.build_explainer(model, None). The function uses tree_path_dependent and ignores the second argument. That temporary file was never committed. Do not compare these timings against a different explainer as if they used identical artifacts. Establish your own baseline with your trusted original pair.

| Trial | Mean ms | Median ms | P95 ms | Attempts/s | CPU seconds | Max sampled MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 148.89 | 119.01 | 337.08 | 6.70 | 7.43 | 354.80 |
| 2 | 161.66 | 116.34 | 333.79 | 6.17 | 8.06 | 354.99 |
| 3 | 135.77 | 116.94 | 315.20 | 7.35 | 6.78 | 355.00 |

All 150 measured requests received HTTP 200 and a denial decision. Each response had explanation text but no structured features. Complete reports per second were zero. A separate small generated Parquet fixture verified the file-loading and score-comparison path. Neither synthetic exercise measures fraud detection quality.

Five automated tests passed and four reproduced known issues. The affected checks cover an empty features dictionary, overlapping card history calculations, the missing metrics route and the missing structured features. The six routing boundary cases control the model score. The prediction smoke test uses the actual model.
