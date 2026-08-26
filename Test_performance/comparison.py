from paddleocr import PaddleOCR
import time
import os


# --------------------------------------------------
# 10 TEST INVOICES
# --------------------------------------------------

image_paths = [
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd2d.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd2e.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd2f.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3a.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3b.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3c.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3d.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3e.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3f.jpg",
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd4a.jpg",
]


# --------------------------------------------------
# MODELS
# --------------------------------------------------

models = {
    "MEDIUM": {
        "det": "PP-OCRv6_medium_det",
        "rec": "PP-OCRv6_medium_rec",
    },

    "SMALL": {
        "det": "PP-OCRv6_small_det",
        "rec": "PP-OCRv6_small_rec",
    },

    "TINY": {
        "det": "PP-OCRv6_tiny_det",
        "rec": "PP-OCRv6_tiny_rec",
    },
}


benchmark_results = {}


# --------------------------------------------------
# BENCHMARK
# --------------------------------------------------

for model_name, model_config in models.items():

    print("\n" + "=" * 60)
    print(f"PP-OCRv6 {model_name}")
    print("=" * 60)

    ocr = PaddleOCR(
        engine="onnxruntime",

        text_detection_model_name=model_config["det"],
        text_recognition_model_name=model_config["rec"],

        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    times = []

    for i, image_path in enumerate(image_paths, start=1):

        start = time.perf_counter()

        results = ocr.predict(image_path)

        # Force PaddleOCR to finish processing
        results = list(results)

        elapsed = time.perf_counter() - start

        times.append(elapsed)

        print(
            f"Invoice {i:02d} | "
            f"{os.path.basename(image_path)} | "
            f"{elapsed:.2f} seconds"
        )

    total_time = sum(times)
    average_time = total_time / len(times)
    fastest_time = min(times)
    slowest_time = max(times)

    benchmark_results[model_name] = {
        "average": average_time,
        "total": total_time,
        "fastest": fastest_time,
        "slowest": slowest_time,
    }

    print("\n--- RESULT ---")
    print(f"Average: {average_time:.2f} seconds")
    print(f"Total:   {total_time:.2f} seconds")
    print(f"Fastest: {fastest_time:.2f} seconds")
    print(f"Slowest: {slowest_time:.2f} seconds")


# --------------------------------------------------
# FINAL COMPARISON
# --------------------------------------------------

print("\n")
print("=" * 75)
print("FINAL PP-OCRv6 ONNXRUNTIME BENCHMARK")
print("=" * 75)

print(
    f"{'MODEL':<12}"
    f"{'AVG / INVOICE':<18}"
    f"{'TOTAL 10':<15}"
    f"{'FASTEST':<15}"
    f"{'SLOWEST':<15}"
)

print("-" * 75)

for model_name, result in benchmark_results.items():

    print(
        f"{model_name:<12}"
        f"{result['average']:<18.2f}"
        f"{result['total']:<15.2f}"
        f"{result['fastest']:<15.2f}"
        f"{result['slowest']:<15.2f}"
    )


# --------------------------------------------------
# FASTEST MODEL
# --------------------------------------------------

fastest_model = min(
    benchmark_results,
    key=lambda x: benchmark_results[x]["average"]
)

print("\nFastest model:", fastest_model)
print(
    f"Average inference time: "
    f"{benchmark_results[fastest_model]['average']:.2f} seconds"
)