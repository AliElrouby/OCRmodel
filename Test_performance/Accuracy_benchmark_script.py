from paddleocr import PaddleOCR
import json
import os
import re
import unicodedata


# ============================================================
# PATHS
# ============================================================

json_path = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\invoices.json"

images_dir = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images"


# ============================================================
# FIRST 10 LABELED INVOICES ONLY
# ============================================================

sample_ids = [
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
]


# ============================================================
# MODELS
# ============================================================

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


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """
    Normalize formatting without hiding actual OCR mistakes.

    Example:

        "Invoice no: 123\n   Date: 2020"

    becomes:

        "Invoice no: 123 Date: 2020"

    We DO NOT remove punctuation.
    We DO NOT remove numbers.
    We DO NOT change commas to dots.
    """

    text = unicodedata.normalize("NFKC", text)

    # Replace all whitespace/newlines/tabs with one space
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# LEVENSHTEIN EDIT DISTANCE
# ============================================================

def edit_distance(reference, prediction):
    """
    Calculate minimum insertions, deletions and substitutions
    needed to change prediction into reference.
    """

    previous_row = list(range(len(prediction) + 1))

    for i, ref_item in enumerate(reference, start=1):

        current_row = [i]

        for j, pred_item in enumerate(prediction, start=1):

            insertion = current_row[j - 1] + 1
            deletion = previous_row[j] + 1

            substitution = previous_row[j - 1]

            if ref_item != pred_item:
                substitution += 1

            current_row.append(
                min(
                    insertion,
                    deletion,
                    substitution
                )
            )

        previous_row = current_row

    return previous_row[-1]


# ============================================================
# EXTRACT OCR TEXT FROM PADDLEOCR RESULTS
# ============================================================

def extract_paddle_text(results):

    all_texts = []

    for result in results:

        data = result.json

        # Some versions may return JSON as a string
        if isinstance(data, str):
            data = json.loads(data)

        # PaddleOCR result may have "res"
        if "res" in data:
            data = data["res"]

        texts = data.get("rec_texts", [])

        for text in texts:
            if text:
                all_texts.append(str(text))

    # Join all detected text regions with spaces
    return " ".join(all_texts)


# ============================================================
# LOAD JSON GROUND TRUTH
# ============================================================

with open(json_path, "r", encoding="utf-8") as f:
    invoice_data = json.load(f)


# Build lookup by sample_id
labels = {
    invoice["sample_id"]: invoice
    for invoice in invoice_data
}


# ============================================================
# CHECK ALL 10 INVOICES EXIST
# ============================================================

for sample_id in sample_ids:

    if sample_id not in labels:
        raise ValueError(
            f"{sample_id} not found in invoices.json"
        )

    image_path = os.path.join(
        images_dir,
        sample_id + ".jpg"
    )

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )


# ============================================================
# BENCHMARK
# ============================================================

benchmark_results = {}


for model_name, model_config in models.items():

    print("\n" + "=" * 75)
    print(f"PP-OCRv6 {model_name} - OCR ACCURACY")
    print("=" * 75)

    ocr = PaddleOCR(
        engine="onnxruntime",

        text_detection_model_name=model_config["det"],
        text_recognition_model_name=model_config["rec"],

        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


    total_char_errors = 0
    total_gt_chars = 0

    total_word_errors = 0
    total_gt_words = 0


    for index, sample_id in enumerate(sample_ids, start=1):

        # ----------------------------------------------------
        # IMAGE
        # ----------------------------------------------------

        image_path = os.path.join(
            images_dir,
            sample_id + ".jpg"
        )


        # ----------------------------------------------------
        # GROUND TRUTH
        # ----------------------------------------------------

        ground_truth = labels[sample_id]["ocr_text"]


        # ----------------------------------------------------
        # PADDLEOCR PREDICTION
        # ----------------------------------------------------

        results = ocr.predict(image_path)

        predicted_text = extract_paddle_text(results)


        # ----------------------------------------------------
        # NORMALIZE BOTH
        # ----------------------------------------------------

        gt = normalize_text(ground_truth)
        pred = normalize_text(predicted_text)


        # ----------------------------------------------------
        # CHARACTER ERROR RATE
        # ----------------------------------------------------

        char_errors = edit_distance(
            list(gt),
            list(pred)
        )

        cer = char_errors / max(len(gt), 1)


        # ----------------------------------------------------
        # WORD ERROR RATE
        # ----------------------------------------------------

        gt_words = gt.split()
        pred_words = pred.split()

        word_errors = edit_distance(
            gt_words,
            pred_words
        )

        wer = word_errors / max(len(gt_words), 1)


        # ----------------------------------------------------
        # TEXT ACCURACY
        # ----------------------------------------------------

        text_accuracy = max(
            0,
            (1 - cer) * 100
        )


        # ----------------------------------------------------
        # ADD TO GLOBAL COUNTS
        # ----------------------------------------------------

        total_char_errors += char_errors
        total_gt_chars += len(gt)

        total_word_errors += word_errors
        total_gt_words += len(gt_words)


        # ----------------------------------------------------
        # PRINT INVOICE RESULT
        # ----------------------------------------------------

        print(
            f"Invoice {index:02d} | "
            f"{sample_id} | "
            f"CER: {cer * 100:6.2f}% | "
            f"WER: {wer * 100:6.2f}% | "
            f"Accuracy: {text_accuracy:6.2f}%"
        )


    # ========================================================
    # GLOBAL MODEL RESULTS
    # ========================================================

    global_cer = (
        total_char_errors / total_gt_chars
    )

    global_wer = (
        total_word_errors / total_gt_words
    )

    global_accuracy = max(
        0,
        (1 - global_cer) * 100
    )


    benchmark_results[model_name] = {
        "cer": global_cer * 100,
        "wer": global_wer * 100,
        "accuracy": global_accuracy,
    }


    print("\n--- MODEL RESULT ---")

    print(
        f"CER:      {global_cer * 100:.2f}%"
    )

    print(
        f"WER:      {global_wer * 100:.2f}%"
    )

    print(
        f"Accuracy: {global_accuracy:.2f}%"
    )


# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n")
print("=" * 70)
print("FINAL PP-OCRv6 ACCURACY COMPARISON")
print("=" * 70)

print(
    f"{'MODEL':<12}"
    f"{'CER':<15}"
    f"{'WER':<15}"
    f"{'TEXT ACCURACY':<18}"
)

print("-" * 70)


for model_name, result in benchmark_results.items():

    print(
        f"{model_name:<12}"
        f"{result['cer']:<15.2f}"
        f"{result['wer']:<15.2f}"
        f"{result['accuracy']:<18.2f}"
    )


# ============================================================
# BEST MODEL
# ============================================================

best_model = max(
    benchmark_results,
    key=lambda model: benchmark_results[model]["accuracy"]
)


print("\nBest accuracy:", best_model)

print(
    f"Text accuracy: "
    f"{benchmark_results[best_model]['accuracy']:.2f}%"
)