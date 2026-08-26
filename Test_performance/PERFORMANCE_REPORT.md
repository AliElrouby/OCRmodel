# PP-OCRv6 Performance Test Report

## Conclusion

**PP-OCRv6 Tiny is the recommended model when inference time is the priority.**
It processed the 20-invoice test set in **16.17 seconds** (**0.81 seconds per
invoice**), making it **2.69 times faster** than PP-OCRv6 Small. Its character
accuracy remained high at **98.13%**.

PP-OCRv6 Small is the accuracy-focused alternative: it achieved the best
recorded character accuracy (**98.27%**) and the lowest character error rate
(**1.73%**), but required **2.18 seconds per invoice**.

## Models Tested

The benchmark scripts define and evaluate these three PP-OCRv6 model pairs with
ONNX Runtime:

| Model | Detection model | Recognition model |
| --- | --- | --- |
| Medium | `PP-OCRv6_medium_det` | `PP-OCRv6_medium_rec` |
| Small | `PP-OCRv6_small_det` | `PP-OCRv6_small_rec` |
| Tiny | `PP-OCRv6_tiny_det` | `PP-OCRv6_tiny_rec` |

## Recorded Benchmark Results

The persisted run in [`selected_model/test_tiny.txt`](selected_model/test_tiny.txt)
measured 20 invoice images. Model initialization and one warm-up prediction were
performed before the timed inference loop. The measured metrics are:

| Model | Character error rate (CER) | Word error rate (WER) | Character accuracy | Load time | Warm-up time | Average inference | Total inference (20 invoices) | Fastest / slowest inference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 1.73% | 8.62% | **98.27%** | 1.84 s | 2.53 s | 2.18 s | 43.70 s | 1.82 s / 2.86 s |
| Tiny | 1.87% | 9.22% | 98.13% | **0.35 s** | **0.89 s** | **0.81 s** | **16.17 s** | **0.71 s / 1.01 s** |

## Inference-Time Comparison

Tiny reduced average inference time by **1.37 seconds per invoice** compared
with Small, a **62.8% reduction**. Across 20 invoices, this saved **27.53
seconds**.

| Decision criterion | Best recorded model | Reason |
| --- | --- | --- |
| Lowest average inference time | **Tiny** | 0.81 s per invoice |
| Lowest total inference time | **Tiny** | 16.17 s for 20 invoices |
| Fastest startup | **Tiny** | 0.35 s load and 0.89 s warm-up |
| Best OCR quality | **Small** | 1.73% CER, 8.62% WER, and 98.27% character accuracy |

## Recommendation

Use **PP-OCRv6 Tiny** for production scenarios where response time and
throughput are the main requirements. The quality trade-off versus Small is
small: Tiny's character accuracy is only **0.14 percentage points** lower,
while it is **2.69x faster** on the recorded invoice workload.

Use **PP-OCRv6 Small** only when extracting the maximum accuracy is more
important than latency.

## Note on the Medium Model

Medium is included in the three-model benchmark and accuracy scripts
([`comparison.py`](comparison.py) and [`accuracy_test.py`](accuracy_test.py)),
but no saved Medium execution results were found in `Test_performance`.
Therefore, this report confirms that all three models were configured for the
test, while the numerical comparison and recommendation above are based only on
the recorded Small and Tiny measurements. Add the Medium run output before
claiming a measured three-way numerical ranking.
