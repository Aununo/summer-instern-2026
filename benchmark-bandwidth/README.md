# Figure 5 · NPU–NPU SDMA bandwidth

The probe measures transfers between two NPU dies on different packages in the same CloudMatrix384 node. In read mode the destination initiates the copy. In write mode the source initiates it. The output reports aggregate bandwidth in decimal GB/s, with both directions summed for bidirectional copies. [Section 5.1](https://arxiv.org/pdf/2612.05370v1#page=6)

Load your CANN environment and set `ASCEND_CANN_PACKAGE_PATH` to the SDK directory. Select two logical devices with peer access and verify their package placement on your system. The example runs four streams in each direction with 64 MiB per stream.

```sh
mkdir -p results
SRC=0 DST=2 bash benchmark-bandwidth/run_npu_npu_directionality.sh > results/figure5.tsv
```

The script builds the C++17 probe with CMake and verifies the data before timing. The probe uses `aclrtMemcpyAsync` and measures host submission through completion of all streams. [Benchmark launcher](run_npu_npu_directionality.sh)

| Operation | Direction | Measured (GB/s) | Reference (GB/s) |
| --- | --- | ---: | ---: |
| Read | Unidirectional | 164.4 | 167.0 |
| Read | Bidirectional | 269.6 | 270.1 |
| Write | Unidirectional | 137.6 | 137.0 |
| Write | Bidirectional | 248.8 | 250.0 |
