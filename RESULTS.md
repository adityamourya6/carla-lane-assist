# Lane perception and evaluation in CARLA | Technical report

## Detection coverage and residuals

Of **9,770 logged rows**, **8,407 (86.05%)** contained a lane pair and reference. Three entire runs produced zero detections, accounting for 1,122 of the 1,363 misses. Keeping those rows in the coverage denominator makes the failure visible. Their cause cannot be determined from the CSVs alone.

On paired rows the mean point hit fraction was **83.41%** and mean absolute cross-track discrepancy was **0.2185 m**. The longest run supplies over half of all paired rows. The pooled row weights individual observations equally across different test variants.

## Measurement protocol

The current sequential harness uses a 90° camera at 800 × 600 in Town04, projects waypoint boundaries up to 50 m ahead and evaluates the fit at each reference row. A hit has absolute horizontal residual below 20 px. RMSE here averages frame-level pixel RMSE. CTE compares signed waypoint distance with the image estimate at 92% height using a nominal 3.5 m lane width. Calibration and sign conventions affect this comparison.

[Aggregation code](summarize.py) excludes unpaired rows from the three error and hit columns. Timings include startup and misses, using the median and nearest-rank p95 of logged detector latency. They exclude the rest of the control loop. The asynchronous camera can repeat frames. Older experiments may differ from the current harness. These are historical simulator results from April 22, 2026. Only aggregate results are published.

| Run | Rows | Detected | Paired | Hit fraction | RMSE (px) | CTE (m) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
 | clrnet_test_20260422_061308 | 134 | 134 | 134 | 0.8496 | 9.9156 | 0.1794 | 103.06 | 134.23 | 
 | clrnet_test_20260422_062745 | 279 | 279 | 279 | 0.8404 | 10.1845 | 0.1834 | 81.20 | 100.10 | 
 | clrnet_test_20260422_064648 | 288 | 288 | 288 | 0.8431 | 10.0569 | 0.1860 | 78.66 | 97.04 | 
 | clrnet_test_20260422_064916 | 289 | 289 | 289 | 0.8452 | 9.9788 | 0.1804 | 79.00 | 93.99 | 
 | clrnet_test_20260422_065818 | 251 | 251 | 251 | 0.8432 | 10.0397 | 0.1901 | 79.33 | 101.77 | 
 | multi_lane_20260422_091035 | 4967 | 4783 | 4783 | 0.8376 | 12.6384 | 0.2215 | 80.59 | 103.29 | 
 | multi_lane_20260422_091348 | 570 | 0 | 0 | n/a | n/a | n/a | 29.77 | 38.76 | 
 | multi_lane_20260422_091447 | 165 | 165 | 165 | 0.7675 | 13.9317 | 0.3232 | 78.84 | 91.40 | 
 | multi_lane_20260422_091808 | 1940 | 1883 | 1883 | 0.8364 | 12.8116 | 0.2152 | 80.42 | 99.56 | 
 | multi_lane_seq_20260422_092456 | 353 | 0 | 0 | n/a | n/a | n/a | 30.74 | 32.94 | 
 | multi_lane_seq_20260422_092547 | 199 | 0 | 0 | n/a | n/a | n/a | 30.34 | 740.76 | 
 | multi_lane_seq_20260422_093658 | 335 | 335 | 335 | 0.7682 | 17.9888 | 0.2681 | 78.39 | 107.06 | 
 | All runs | 9770 | 8407 | 8407 | 0.8341 | 12.5335 | 0.2185 | 78.88 | 102.26 | 

Checkpoint SHA-256 recorded from the local workspace: `042f0a1e8d5f1cdfcf97b21b93c6f40d3d67cdeb682a5fcf80e49e65af887322`.

Offline validation passed on 303 synthetic offsets across three lane widths, missing fits, mixed detections and an all-miss report.
