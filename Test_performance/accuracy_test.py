from paddleocr import PaddleOCR
import json
import os
import re
import unicodedata


# ============================================================
# CONFIG
# ============================================================

JSON_PATH = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\invoices.json"
IMAGES_DIR = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images"

SAMPLE_IDS = [
    "6984bad10f763d83586fdd2d",
    "6984bad10f763d83586fdd2e",
    "6984bad10f763d83586fdd2f",
]

MODELS = {
    "MEDIUM": (
        "PP-OCRv6_medium_det",
        "PP-OCRv6_medium_rec",
    ),
    "SMALL": (
        "PP-OCRv6_small_det",
        "PP-OCRv6_small_rec",
    ),
    "TINY": (
        "PP-OCRv6_tiny_det",
        "PP-OCRv6_tiny_rec",
    ),
}

MAX_ERRORS = 8


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


# ============================================================
# EXTRACT PADDLEOCR TEXT
# ============================================================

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


# ============================================================
# LEVENSHTEIN + ERROR ALIGNMENT
# ============================================================

def compare(reference, prediction):
    n, m = len(reference), len(prediction)

    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i

    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,        # deletion
                dp[i][j - 1] + 1,        # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )

    errors = []
    i, j = n, m

    while i > 0 or j > 0:

        if (
            i > 0
            and j > 0
            and reference[i - 1] == prediction[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            i -= 1
            j -= 1

        elif (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            errors.append(
                ("SUB", reference[i - 1], prediction[j - 1])
            )
            i -= 1
            j -= 1

        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            errors.append(
                ("DEL", reference[i - 1], "")
            )
            i -= 1

        else:
            errors.append(
                ("INS", "", prediction[j - 1])
            )
            j -= 1

    errors.reverse()

    return dp[n][m], errors


# ============================================================
# ERROR DISPLAY
# ============================================================

def show_errors(title, errors):
    print(f"\n{title}")

    if not errors:
        print("  No errors")
        return

    for i, (error_type, gt, pred) in enumerate(errors[:MAX_ERRORS], 1):

        gt = "<SPACE>" if gt == " " else gt
        pred = "<SPACE>" if pred == " " else pred

        if error_type == "SUB":
            print(f"  {i}. SUB | GT: '{gt}' -> OCR: '{pred}'")

        elif error_type == "DEL":
            print(f"  {i}. DEL | GT: '{gt}' -> missed")

        elif error_type == "INS":
            print(f"  {i}. INS | OCR added: '{pred}'")

    if len(errors) > MAX_ERRORS:
        print(f"  ... {len(errors) - MAX_ERRORS} more errors")


# ============================================================
# LOAD LABELS
# ============================================================

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

labels = {
    item["sample_id"]: item["ocr_text"]
    for item in data
}


# ============================================================
# VERIFY DATA
# ============================================================

for sample_id in SAMPLE_IDS:

    if sample_id not in labels:
        raise ValueError(f"{sample_id} not found in JSON")

    image_path = os.path.join(IMAGES_DIR, f"{sample_id}.jpg")

    if not os.path.exists(image_path):
        raise FileNotFoundError(image_path)


# ============================================================
# RUN BENCHMARK
# ============================================================

summary = []


for model_name, (det_model, rec_model) in MODELS.items():

    print("\n" + "=" * 80)
    print(f"PP-OCRv6 {model_name}")
    print("=" * 80)

    ocr = PaddleOCR(
        engine="onnxruntime",
        text_detection_model_name=det_model,
        text_recognition_model_name=rec_model,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    model_char_errors = 0
    model_char_count = 0

    model_word_errors = 0
    model_word_count = 0


    for image_number, sample_id in enumerate(SAMPLE_IDS, 1):

        image_path = os.path.join(
            IMAGES_DIR,
            f"{sample_id}.jpg"
        )

        # Ground truth
        gt = normalize(labels[sample_id])

        # OCR prediction
        results = ocr.predict(image_path)
        pred = normalize(extract_text(results))


        # ----------------------------------------------------
        # CHARACTER LEVEL
        # ----------------------------------------------------

        char_errors_count, char_errors = compare(
            list(gt),
            list(pred)
        )

        cer = char_errors_count / max(len(gt), 1)


        # ----------------------------------------------------
        # WORD LEVEL
        # ----------------------------------------------------

        gt_words = gt.split()
        pred_words = pred.split()

        word_errors_count, word_errors = compare(
            gt_words,
            pred_words
        )

        wer = word_errors_count / max(len(gt_words), 1)


        # ----------------------------------------------------
        # TOTALS
        # ----------------------------------------------------

        model_char_errors += char_errors_count
        model_char_count += len(gt)

        model_word_errors += word_errors_count
        model_word_count += len(gt_words)


        # ----------------------------------------------------
        # OUTPUT
        # ----------------------------------------------------

        print("\n" + "-" * 80)
        print(f"IMAGE {image_number}: {sample_id}")
        print("-" * 80)

        print(f"CER      : {cer * 100:.2f}%")
        print(f"WER      : {wer * 100:.2f}%")
        print(f"Char Acc : {(1 - cer) * 100:.2f}%")

        print(
            f"Characters: GT={len(gt)}, "
            f"OCR={len(pred)}, "
            f"Errors={char_errors_count}"
        )

        print(
            f"Words     : GT={len(gt_words)}, "
            f"OCR={len(pred_words)}, "
            f"Errors={word_errors_count}"
        )

        show_errors(
            "8 CHARACTER ERROR EXAMPLES",
            char_errors
        )

        show_errors(
            "8 WORD ERROR EXAMPLES",
            word_errors
        )


    # --------------------------------------------------------
    # OVERALL RESULT FOR MODEL
    # --------------------------------------------------------

    overall_cer = model_char_errors / model_char_count
    overall_wer = model_word_errors / model_word_count

    summary.append({
        "model": model_name,
        "cer": overall_cer * 100,
        "wer": overall_wer * 100,
        "accuracy": (1 - overall_cer) * 100,
    })


# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n\n")
print("=" * 65)
print("FINAL COMPARISON - 3 IMAGES")
print("=" * 65)

print(
    f"{'MODEL':<12}"
    f"{'CER':>12}"
    f"{'WER':>12}"
    f"{'CHAR ACC':>15}"
)

print("-" * 65)

for result in summary:
    print(
        f"{result['model']:<12}"
        f"{result['cer']:>11.2f}%"
        f"{result['wer']:>11.2f}%"
        f"{result['accuracy']:>14.2f}%"
    )

print("=" * 65)


best = min(
    summary,
    key=lambda x: x["cer"]
)

print(
    f"\nBest model: {best['model']} "
    f"| CER: {best['cer']:.2f}% "
    f"| WER: {best['wer']:.2f}%"
)