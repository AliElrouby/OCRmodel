from paddleocr import PaddleOCR
import json
import os
import re
import time
import unicodedata


JSON_PATH = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\invoices.json"
IMAGES_DIR = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images"


SAMPLE_IDS = [
    "6984bad10f763d83586fdd2d",
    "6984bad10f763d83586fdd2e",
    "6984bad10f763d83586fdd2f",
    "6984bad10f763d83586fdd3a",
    "6984bad10f763d83586fdd3b",
    "6984bad10f763d83586fdd3c",
    "6984bad10f763d83586fdd3d",
    "6984bad10f763d83586fdd3e",
    "6984bad10f763d83586fdd3f",
    "6984bad10f763d83586fdd4a",
    "6984bad10f763d83586fdd4d",
    "6984bad10f763d83586fdd4e",
    "6984bad10f763d83586fdd4f",
    "6984bad10f763d83586fdd5a",
    "6984bad10f763d83586fdd5b",
    "6984bad10f763d83586fdd5c",
    "6984bad10f763d83586fdd5d",
    "6984bad10f763d83586fdd5e",
    "6984bad10f763d83586fdd5f",
    "6984bad10f763d83586fdd6a",
]


MODELS = {
    "SMALL": (
        "PP-OCRv6_small_det",
        "PP-OCRv6_small_rec",
    ),
    "TINY": (
        "PP-OCRv6_tiny_det",
        "PP-OCRv6_tiny_rec",
    ),
}


SCRIPT_START = time.perf_counter()


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_text(results):
    texts = []

    for result in results:
        data = result.json

        if isinstance(data, str):
            data = json.loads(data)

        data = data.get("res", data)

        texts.extend(
            str(text)
            for text in data.get("rec_texts", [])
            if text
        )

    return " ".join(texts)


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))

    for i, ref_item in enumerate(reference, start=1):
        current = [i]

        for j, pred_item in enumerate(prediction, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (ref_item != pred_item)

            current.append(
                min(insertion, deletion, substitution)
            )

        previous = current

    return previous[-1]


# Load ground truth
with open(JSON_PATH, "r", encoding="utf-8") as file:
    invoice_data = json.load(file)

labels = {
    item["sample_id"]: item["ocr_text"]
    for item in invoice_data
}


# Verify samples
for sample_id in SAMPLE_IDS:

    if sample_id not in labels:
        raise ValueError(
            f"{sample_id} not found in invoices.json"
        )

    image_path = os.path.join(
        IMAGES_DIR,
        f"{sample_id}.jpg"
    )

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )


print(f"\nFound all {len(SAMPLE_IDS)} invoices.")


summary = []


for model_name, (det_model, rec_model) in MODELS.items():

    model_total_start = time.perf_counter()

    print("\n" + "=" * 100)
    print(f"PP-OCRv6 {model_name}")
    print("=" * 100)


    # --------------------------------------------------------
    # MODEL LOAD
    # --------------------------------------------------------

    load_start = time.perf_counter()

    ocr = PaddleOCR(
        engine="onnxruntime",
        text_detection_model_name=det_model,
        text_recognition_model_name=rec_model,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    load_time = time.perf_counter() - load_start


    # --------------------------------------------------------
    # WARM-UP
    # --------------------------------------------------------

    warmup_image = os.path.join(
        IMAGES_DIR,
        f"{SAMPLE_IDS[0]}.jpg"
    )

    warmup_start = time.perf_counter()

    _ = list(
        ocr.predict(warmup_image)
    )

    warmup_time = time.perf_counter() - warmup_start


    print(f"Model load : {load_time:.2f}s")
    print(f"Warm-up    : {warmup_time:.2f}s")
    print()


    inference_times = []

    total_char_errors = 0
    total_gt_chars = 0

    total_word_errors = 0
    total_gt_words = 0


    # --------------------------------------------------------
    # 20 INVOICES
    # --------------------------------------------------------

    for index, sample_id in enumerate(SAMPLE_IDS, start=1):

        image_path = os.path.join(
            IMAGES_DIR,
            f"{sample_id}.jpg"
        )

        gt = normalize_text(
            labels[sample_id]
        )


        # PURE INFERENCE TIME
        inference_start = time.perf_counter()

        results = list(
            ocr.predict(image_path)
        )

        inference_time = (
            time.perf_counter() - inference_start
        )

        inference_times.append(inference_time)


        # Accuracy calculation starts after inference timing
        pred = normalize_text(
            extract_text(results)
        )


        char_errors = edit_distance(
            gt,
            pred
        )

        cer = (
            char_errors
            / max(len(gt), 1)
        )


        gt_words = gt.split()
        pred_words = pred.split()

        word_errors = edit_distance(
            gt_words,
            pred_words
        )

        wer = (
            word_errors
            / max(len(gt_words), 1)
        )


        accuracy = max(
            0,
            (1 - cer) * 100
        )


        total_char_errors += char_errors
        total_gt_chars += len(gt)

        total_word_errors += word_errors
        total_gt_words += len(gt_words)


        print(
            f"{index:02d} | "
            f"{sample_id} | "
            f"Time: {inference_time:6.2f}s | "
            f"CER: {cer * 100:6.2f}% | "
            f"WER: {wer * 100:6.2f}% | "
            f"Accuracy: {accuracy:6.2f}%"
        )


    # --------------------------------------------------------
    # MODEL RESULTS
    # --------------------------------------------------------

    avg_inference = (
        sum(inference_times)
        / len(inference_times)
    )

    total_inference = sum(inference_times)

    fastest = min(inference_times)
    slowest = max(inference_times)


    global_cer = (
        total_char_errors
        / total_gt_chars
    )

    global_wer = (
        total_word_errors
        / total_gt_words
    )

    global_accuracy = (
        1 - global_cer
    ) * 100


    total_model_runtime = (
        time.perf_counter()
        - model_total_start
    )


    summary.append({
        "model": model_name,
        "cer": global_cer * 100,
        "wer": global_wer * 100,
        "accuracy": global_accuracy,
        "load": load_time,
        "warmup": warmup_time,
        "avg_inference": avg_inference,
        "total_inference": total_inference,
        "fastest": fastest,
        "slowest": slowest,
        "total_runtime": total_model_runtime,
    })


    print("\n--- MODEL SUMMARY ---")

    print(f"CER                  : {global_cer * 100:.2f}%")
    print(f"WER                  : {global_wer * 100:.2f}%")
    print(f"Character Accuracy   : {global_accuracy:.2f}%")

    print()

    print(f"Model Load Time      : {load_time:.2f}s")
    print(f"Warm-up Time         : {warmup_time:.2f}s")
    print(f"Average Inference    : {avg_inference:.2f}s")
    print(f"Fastest Inference    : {fastest:.2f}s")
    print(f"Slowest Inference    : {slowest:.2f}s")
    print(f"20 Images Inference  : {total_inference:.2f}s")
    print(f"Total Model Runtime  : {total_model_runtime:.2f}s")


# ============================================================
# FINAL COMPARISON
# ============================================================

total_script_runtime = (
    time.perf_counter()
    - SCRIPT_START
)


print("\n\n" + "=" * 105)
print("FINAL SMALL vs TINY COMPARISON - 20 INVOICES")
print("=" * 105)

print(
    f"{'MODEL':<10}"
    f"{'CER':>10}"
    f"{'WER':>10}"
    f"{'ACC':>10}"
    f"{'LOAD':>12}"
    f"{'WARMUP':>12}"
    f"{'AVG INF':>12}"
    f"{'TOTAL INF':>14}"
)

print("-" * 105)


for result in summary:

    print(
        f"{result['model']:<10}"
        f"{result['cer']:>9.2f}%"
        f"{result['wer']:>9.2f}%"
        f"{result['accuracy']:>9.2f}%"
        f"{result['load']:>11.2f}s"
        f"{result['warmup']:>11.2f}s"
        f"{result['avg_inference']:>11.2f}s"
        f"{result['total_inference']:>13.2f}s"
    )


print("=" * 105)


best_accuracy = min(
    summary,
    key=lambda x: x["cer"]
)

fastest_model = min(
    summary,
    key=lambda x: x["avg_inference"]
)


print(
    f"\nBest Accuracy : "
    f"{best_accuracy['model']} "
    f"| CER {best_accuracy['cer']:.2f}% "
    f"| WER {best_accuracy['wer']:.2f}% "
    f"| Accuracy {best_accuracy['accuracy']:.2f}%"
)

print(
    f"Fastest Model : "
    f"{fastest_model['model']} "
    f"| Avg Inference {fastest_model['avg_inference']:.2f}s"
)

print(
    f"\nTOTAL SCRIPT RUNTIME: "
    f"{total_script_runtime:.2f}s"
)