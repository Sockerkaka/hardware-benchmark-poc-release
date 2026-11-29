# CPU benchmark report

**The benchmark did not complete successfully.** No successful timing result is available.

Recorded error: MemoryError: simulated allocation failure; no allocation was attempted

This is a small NumPy numerical baseline, not an ML training or inference test, and not an overall computer performance score.

## Requested workload

The workload squares every number in a float64 array and sums the results. Timing includes allocating the temporary squared array and converting the sum to a Python number. Input generation, warmup, and correctness checks are outside the workload timing.

| Setting | Value |
| --- | --- |
| Input shape (rows × columns) | 128 × 128 |
| Warmup calls (not measured) | 2 |
| Requested measured calls on the same input | 5 |
| Random seed | 42 |
| Input memory budget | 64.000 MiB (67,108,864 bytes) |
| Estimated array memory budget | 128.000 MiB (134,217,728 bytes) |

## Computer and software

| Item | Recorded value |
| --- | --- |
| Operating system | Windows 11 |
| Architecture | ARM64 |
| Physical CPU cores | 12 |
| Logical processors | 12 |
| Benchmark application | 0.1.0 |
| Python (benchmark) | 3.14.7 |
| Python (hardware snapshot) | 3.14.7 |
| NumPy | 2.5.4 |
| Effective runtime thread count | Unknown |

### Detected devices

Detection does not establish that a device was used by this benchmark.

| Type | Name | Manufacturer | Snapshot ID |
| --- | --- | --- | --- |
| CPU | Snapdragon(R) X 12-core X1E80100 @ 3.40 GHz | Qualcomm Technologies Inc | cpu&#95;0 |
| GPU | Qualcomm(R) Adreno(TM) X1-85 GPU | Qualcomm Incorporated | gpu&#95;0 |
| MEMORY | System memory | Unknown | memory&#95;0 |

### Hardware discovery coverage

| Category | Status | Details |
| --- | --- | --- |
| CPU | ok | No additional details |
| GPU | ok | No additional details |
| MEMORY | ok | No additional details |

## Notes and limitations

- Simulated failure fixture derived from a native report; not a measured failed run.
- This workload is a NumPy float64 baseline, not a general CPU/ML score.
- Thread environment variables are recorded; effective runtime thread counts are unknown.
- Thread environment settings are requests, not proof of the threads used.
- Validation checks the saved report's consistency; it does not independently prove hardware placement or that the measurement occurred.

## Technical details

<details>
<summary>Run identity, correctness, hardware details, and individual measurements</summary>

| Field | Recorded value |
| --- | --- |
| Run ID | simulated-error-fixture |
| Started (UTC) | 2026-10-18T13:50:43.528326+00:00 |
| Finished (UTC) | 2026-10-18T13:50:48.365133+00:00 |
| Hardware collected (UTC) | 2026-10-18T13:50:43.528358+00:00 |
| Report schema | 1.0 |
| Hardware schema | 0.1 |
| Markdown renderer | 1 |

### Thread environment

| Variable | Recorded value |
| --- | --- |
| MKL&#95;NUM&#95;THREADS | Not set |
| NUMEXPR&#95;NUM&#95;THREADS | Not set |
| OMP&#95;NUM&#95;THREADS | Not set |
| OPENBLAS&#95;NUM&#95;THREADS | Not set |

### Device attributes and sources

**cpu&#95;0 — Snapdragon(R) X 12-core X1E80100 @ 3.40 GHz**

| Attribute | Recorded value |
| --- | --- |
| logical&#95;processor&#95;count | 12 |
| physical&#95;core&#95;count | 12 |
| scope | package |

Sources: windows&#95;cim

**gpu&#95;0 — Qualcomm(R) Adreno(TM) X1-85 GPU**

| Attribute | Recorded value |
| --- | --- |
| driver&#95;name | Unknown |
| driver&#95;version | 31.0.133.1 |
| integrated | Unknown |
| pci&#95;address | Unknown |

Sources: windows&#95;cim

**memory&#95;0 — System memory**

| Attribute | Recorded value |
| --- | --- |
| memory&#95;role | system |
| total&#95;bytes | 16757260288 |

Sources: psutil.virtual&#95;memory

</details>

Derived from a saved JSON report. JSON remains the authoritative record.
