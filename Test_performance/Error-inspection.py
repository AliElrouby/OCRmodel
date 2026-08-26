from paddleocr import PaddleOCR

import json
import os
import re
import unicodedata


# ============================================================
# PATHS
# ============================================================

json_path = (
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0"
    r"\PaddleOCR-3.7.0\Test_performance\invoices.json"
)

images_dir = (
    r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0"
    r"\PaddleOCR-3.7.0\Test_performance\images"
)


# ============================================================
# SELECT MODEL
# ============================================================
#
# Change this to:
#
# "MEDIUM"
# "SMALL"
# "TINY"
#
# ============================================================

MODEL_NAME = "MEDIUM"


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
# EXACT 10 INVOICES TO TEST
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
# NUMBER OF ERRORS TO DISPLAY
# ============================================================

MAX_WORD_ERRORS_TO_SHOW = 40
MAX_CHAR_ERRORS_TO_SHOW = 40


# ============================================================
# NORMALIZE TEXT
# ============================================================

def normalize_text(text):

    """
    Normalize only formatting differences.

    Example:

        Invoice no: 123
        Date: 2020

    becomes:

        Invoice no: 123 Date: 2020


    IMPORTANT:

    We DO NOT:
        - lowercase text
        - remove punctuation
        - change commas to dots
        - remove numbers

    because those could be real OCR errors.
    """

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    # Replace:
    # newline
    # tabs
    # multiple spaces
    #
    # with a single space

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# EXTRACT PADDLEOCR TEXT
# ============================================================

def extract_paddle_text(results):

    """
    Extract all recognized text from PaddleOCR.

    PaddleOCR normally gives multiple detected text regions.

    Example:

        [
            "Invoice no:",
            "123456",
            "Date:",
            "01/01/2020"
        ]

    We combine them into:

        Invoice no: 123456 Date: 01/01/2020
    """

    all_texts = []

    for result in results:

        data = result.json

        # Some PaddleOCR versions may return JSON string
        if isinstance(data, str):
            data = json.loads(data)

        # Some versions wrap result inside "res"
        if "res" in data:
            data = data["res"]

        texts = data.get(
            "rec_texts",
            []
        )

        for text in texts:

            if text:

                all_texts.append(
                    str(text)
                )

    return " ".join(all_texts)


# ============================================================
# LEVENSHTEIN ALIGNMENT
# ============================================================

def levenshtein_alignment(
    reference,
    prediction
):

    """
    Compare two sequences.

    Can compare:

        characters

    or:

        words


    Returns:

        edit_distance
        operations


    Operations are:

        equal
        substitute
        delete
        insert
    """

    n = len(reference)
    m = len(prediction)


    # ========================================================
    # CREATE MATRIX
    # ========================================================

    dp = [

        [0] * (m + 1)

        for _ in range(n + 1)

    ]


    # ========================================================
    # INITIALIZE MATRIX
    # ========================================================

    for i in range(n + 1):

        dp[i][0] = i


    for j in range(m + 1):

        dp[0][j] = j


    # ========================================================
    # CALCULATE EDIT DISTANCE
    # ========================================================

    for i in range(
        1,
        n + 1
    ):

        for j in range(
            1,
            m + 1
        ):

            if (
                reference[i - 1]
                ==
                prediction[j - 1]
            ):

                cost = 0

            else:

                cost = 1


            dp[i][j] = min(

                # deletion
                dp[i - 1][j] + 1,

                # insertion
                dp[i][j - 1] + 1,

                # substitution
                dp[i - 1][j - 1] + cost
            )


    # ========================================================
    # BACKTRACK TO FIND ACTUAL ERRORS
    # ========================================================

    operations = []

    i = n
    j = m


    while (
        i > 0
        or
        j > 0
    ):


        # ----------------------------------------------------
        # SAME
        # ----------------------------------------------------

        if (
            i > 0
            and
            j > 0
            and
            reference[i - 1]
            ==
            prediction[j - 1]
            and
            dp[i][j]
            ==
            dp[i - 1][j - 1]
        ):

            operations.append(

                (
                    "equal",
                    reference[i - 1],
                    prediction[j - 1]
                )

            )

            i -= 1
            j -= 1


        # ----------------------------------------------------
        # SUBSTITUTION
        # ----------------------------------------------------

        elif (
            i > 0
            and
            j > 0
            and
            dp[i][j]
            ==
            dp[i - 1][j - 1] + 1
        ):

            operations.append(

                (
                    "substitute",
                    reference[i - 1],
                    prediction[j - 1]
                )

            )

            i -= 1
            j -= 1


        # ----------------------------------------------------
        # DELETION
        # ----------------------------------------------------

        elif (
            i > 0
            and
            dp[i][j]
            ==
            dp[i - 1][j] + 1
        ):

            operations.append(

                (
                    "delete",
                    reference[i - 1],
                    ""
                )

            )

            i -= 1


        # ----------------------------------------------------
        # INSERTION
        # ----------------------------------------------------

        else:

            operations.append(

                (
                    "insert",
                    "",
                    prediction[j - 1]
                )

            )

            j -= 1


    operations.reverse()

    return (
        dp[n][m],
        operations
    )


# ============================================================
# COUNT ERROR TYPES
# ============================================================

def count_operations(
    operations
):

    substitutions = 0
    deletions = 0
    insertions = 0


    for operation, gt, pred in operations:

        if operation == "substitute":

            substitutions += 1

        elif operation == "delete":

            deletions += 1

        elif operation == "insert":

            insertions += 1


    return (
        substitutions,
        deletions,
        insertions
    )


# ============================================================
# PRINT WORD ERRORS
# ============================================================

def print_word_errors(
    operations
):

    errors = [

        operation

        for operation in operations

        if operation[0] != "equal"

    ]


    print()
    print("WORD ERRORS")
    print("-" * 90)


    if not errors:

        print("No word errors.")

        return


    for number, (
        operation,
        gt,
        pred
    ) in enumerate(

        errors[
            :MAX_WORD_ERRORS_TO_SHOW
        ],

        start=1

    ):


        if operation == "substitute":

            print(

                f"{number:02d}. SUBSTITUTE | "
                f"GT: '{gt}' "
                f"-> OCR: '{pred}'"

            )


        elif operation == "delete":

            print(

                f"{number:02d}. DELETE     | "
                f"GT: '{gt}' "
                f"-> OCR missed this word"

            )


        elif operation == "insert":

            print(

                f"{number:02d}. INSERT     | "
                f"OCR added: '{pred}'"

            )


    if len(errors) > MAX_WORD_ERRORS_TO_SHOW:

        print()

        print(
            f"... {len(errors) - MAX_WORD_ERRORS_TO_SHOW} "
            f"more word errors not displayed"
        )


# ============================================================
# FORMAT CHARACTER FOR TERMINAL
# ============================================================

def printable_character(
    character
):

    if character == " ":

        return "<SPACE>"


    if character == "":

        return "<NONE>"


    if character == "\n":

        return "<NEWLINE>"


    return character


# ============================================================
# PRINT CHARACTER ERRORS
# ============================================================

def print_character_errors(
    operations
):

    errors = [

        operation

        for operation in operations

        if operation[0] != "equal"

    ]


    print()
    print("CHARACTER ERRORS")
    print("-" * 90)


    if not errors:

        print("No character errors.")

        return


    for number, (
        operation,
        gt,
        pred
    ) in enumerate(

        errors[
            :MAX_CHAR_ERRORS_TO_SHOW
        ],

        start=1

    ):


        gt = printable_character(
            gt
        )

        pred = printable_character(
            pred
        )


        if operation == "substitute":

            print(

                f"{number:02d}. SUBSTITUTE | "
                f"GT: '{gt}' "
                f"-> OCR: '{pred}'"

            )


        elif operation == "delete":

            print(

                f"{number:02d}. DELETE     | "
                f"GT: '{gt}' "
                f"-> OCR missed it"

            )


        elif operation == "insert":

            print(

                f"{number:02d}. INSERT     | "
                f"OCR added: '{pred}'"

            )


    if len(errors) > MAX_CHAR_ERRORS_TO_SHOW:

        print()

        print(
            f"... {len(errors) - MAX_CHAR_ERRORS_TO_SHOW} "
            f"more character errors not displayed"
        )


# ============================================================
# LOAD JSON
# ============================================================

print()
print("Loading labels...")

with open(
    json_path,
    "r",
    encoding="utf-8"
) as file:

    invoice_data = json.load(
        file
    )


# ============================================================
# CREATE LOOKUP BY SAMPLE ID
# ============================================================

invoice_lookup = {

    invoice["sample_id"]: invoice

    for invoice in invoice_data

}


# ============================================================
# VERIFY IDS
# ============================================================

print()
print("Checking selected invoices...")

for sample_id in sample_ids:


    if sample_id not in invoice_lookup:

        raise ValueError(

            f"\nID NOT FOUND IN JSON:\n"
            f"{sample_id}"

        )


    image_path = os.path.join(

        images_dir,

        sample_id + ".jpg"

    )


    if not os.path.exists(
        image_path
    ):

        raise FileNotFoundError(

            f"\nIMAGE NOT FOUND:\n"
            f"{image_path}"

        )


print(
    f"All {len(sample_ids)} invoices found."
)


# ============================================================
# SHOW SELECTED IDS
# ============================================================

print()
print("=" * 90)
print("SELECTED TEST INVOICES")
print("=" * 90)


for index, sample_id in enumerate(
    sample_ids,
    start=1
):

    print(
        f"{index:02d}. {sample_id}"
    )


# ============================================================
# CREATE PADDLEOCR MODEL
# ============================================================

model = models[
    MODEL_NAME
]


print()
print("=" * 90)
print(
    f"LOADING PP-OCRv6 {MODEL_NAME}"
)
print("=" * 90)


ocr = PaddleOCR(

    engine="onnxruntime",

    text_detection_model_name=model["det"],

    text_recognition_model_name=model["rec"],

    use_doc_orientation_classify=False,

    use_doc_unwarping=False,

    use_textline_orientation=False,

)


# ============================================================
# GLOBAL TOTALS
# ============================================================

total_character_errors = 0
total_characters = 0

total_char_substitutions = 0
total_char_deletions = 0
total_char_insertions = 0


total_word_errors = 0
total_words = 0

total_word_substitutions = 0
total_word_deletions = 0
total_word_insertions = 0


invoice_results = []


# ============================================================
# PROCESS 10 SELECTED INVOICES
# ============================================================

for invoice_index, sample_id in enumerate(
    sample_ids,
    start=1
):


    # ========================================================
    # MATCH JSON RECORD
    # ========================================================

    invoice = invoice_lookup[
        sample_id
    ]


    # ========================================================
    # IMAGE PATH
    # ========================================================

    image_path = os.path.join(

        images_dir,

        sample_id + ".jpg"

    )


    # ========================================================
    # GROUND TRUTH
    # ========================================================

    ground_truth_raw = invoice[
        "ocr_text"
    ]


    # ========================================================
    # RUN OCR
    # ========================================================

    results = ocr.predict(
        image_path
    )


    # ========================================================
    # EXTRACT OCR TEXT
    # ========================================================

    prediction_raw = extract_paddle_text(
        results
    )


    # ========================================================
    # NORMALIZE
    # ========================================================

    ground_truth = normalize_text(
        ground_truth_raw
    )


    prediction = normalize_text(
        prediction_raw
    )


    # ========================================================
    # CHARACTER COMPARISON
    # ========================================================

    (
        char_distance,
        char_operations

    ) = levenshtein_alignment(

        list(
            ground_truth
        ),

        list(
            prediction
        )

    )


    cer = (

        char_distance
        /
        max(
            len(ground_truth),
            1
        )

    )


    (
        char_substitutions,
        char_deletions,
        char_insertions

    ) = count_operations(

        char_operations

    )


    # ========================================================
    # WORD COMPARISON
    # ========================================================

    ground_truth_words = (
        ground_truth.split()
    )


    prediction_words = (
        prediction.split()
    )


    (
        word_distance,
        word_operations

    ) = levenshtein_alignment(

        ground_truth_words,

        prediction_words

    )


    wer = (

        word_distance
        /
        max(
            len(ground_truth_words),
            1
        )

    )


    (
        word_substitutions,
        word_deletions,
        word_insertions

    ) = count_operations(

        word_operations

    )


    # ========================================================
    # CHARACTER ACCURACY
    # ========================================================

    character_accuracy = max(

        0,

        (
            1 - cer
        ) * 100

    )


    # ========================================================
    # SAVE GLOBAL TOTALS
    # ========================================================

    total_character_errors += (
        char_distance
    )

    total_characters += (
        len(ground_truth)
    )


    total_char_substitutions += (
        char_substitutions
    )

    total_char_deletions += (
        char_deletions
    )

    total_char_insertions += (
        char_insertions
    )


    total_word_errors += (
        word_distance
    )

    total_words += (
        len(ground_truth_words)
    )


    total_word_substitutions += (
        word_substitutions
    )

    total_word_deletions += (
        word_deletions
    )

    total_word_insertions += (
        word_insertions
    )


    # ========================================================
    # SAVE INVOICE RESULT
    # ========================================================

    invoice_results.append(

        {
            "id": sample_id,

            "cer": cer * 100,

            "wer": wer * 100,

            "accuracy":
                character_accuracy,

            "char_errors":
                char_distance,

            "word_errors":
                word_distance,
        }

    )


    # ========================================================
    # PRINT INVOICE
    # ========================================================

    print()
    print()
    print("=" * 90)

    print(
        f"INVOICE {invoice_index:02d}"
    )

    print(
        f"ID: {sample_id}"
    )

    print("=" * 90)


    # ========================================================
    # SHOW GT / OCR LENGTH
    # ========================================================

    print()
    print("CHARACTER RESULTS")
    print("-" * 90)

    print(
        f"GT characters:       "
        f"{len(ground_truth)}"
    )

    print(
        f"OCR characters:      "
        f"{len(prediction)}"
    )

    print(
        f"Character errors:    "
        f"{char_distance}"
    )

    print(
        f"Substitutions:       "
        f"{char_substitutions}"
    )

    print(
        f"Deletions:           "
        f"{char_deletions}"
    )

    print(
        f"Insertions:          "
        f"{char_insertions}"
    )

    print(
        f"CER:                 "
        f"{cer * 100:.2f}%"
    )

    print(
        f"Character Accuracy:  "
        f"{character_accuracy:.2f}%"
    )


    # ========================================================
    # WORD RESULTS
    # ========================================================

    print()
    print("WORD RESULTS")
    print("-" * 90)

    print(
        f"GT words:            "
        f"{len(ground_truth_words)}"
    )

    print(
        f"OCR words:           "
        f"{len(prediction_words)}"
    )

    print(
        f"Word errors:         "
        f"{word_distance}"
    )

    print(
        f"Substitutions:       "
        f"{word_substitutions}"
    )

    print(
        f"Deletions:           "
        f"{word_deletions}"
    )

    print(
        f"Insertions:          "
        f"{word_insertions}"
    )

    print(
        f"WER:                 "
        f"{wer * 100:.2f}%"
    )


    # ========================================================
    # PRINT ACTUAL WORD ERRORS
    # ========================================================

    print_word_errors(
        word_operations
    )


    # ========================================================
    # PRINT ACTUAL CHARACTER ERRORS
    # ========================================================

    print_character_errors(
        char_operations
    )


# ============================================================
# GLOBAL CER
# ============================================================

global_cer = (

    total_character_errors
    /
    max(
        total_characters,
        1
    )

)


# ============================================================
# GLOBAL WER
# ============================================================

global_wer = (

    total_word_errors
    /
    max(
        total_words,
        1
    )

)


global_accuracy = max(

    0,

    (
        1 - global_cer
    ) * 100

)


# ============================================================
# FINAL PER-INVOICE TABLE
# ============================================================

print()
print()
print("=" * 100)
print(
    f"PP-OCRv6 {MODEL_NAME} - "
    f"10 INVOICE ACCURACY RESULTS"
)
print("=" * 100)


print(

    f"{'NO.':<6}"
    f"{'SAMPLE ID':<30}"
    f"{'CER':<12}"
    f"{'WER':<12}"
    f"{'CHAR ACC':<12}"

)

print("-" * 100)


for index, result in enumerate(
    invoice_results,
    start=1
):

    print(

        f"{index:<6}"

        f"{result['id']:<30}"

        f"{result['cer']:<12.2f}"

        f"{result['wer']:<12.2f}"

        f"{result['accuracy']:<12.2f}"

    )


# ============================================================
# FINAL GLOBAL RESULTS
# ============================================================

print()
print("=" * 90)
print("FINAL RESULT FOR ALL 10 INVOICES")
print("=" * 90)


print(
    f"Model: PP-OCRv6 {MODEL_NAME}"
)


print()
print("CHARACTER LEVEL")
print("-" * 50)

print(
    f"Total GT characters:       "
    f"{total_characters}"
)

print(
    f"Total character errors:    "
    f"{total_character_errors}"
)

print(
    f"Total substitutions:       "
    f"{total_char_substitutions}"
)

print(
    f"Total deletions:           "
    f"{total_char_deletions}"
)

print(
    f"Total insertions:          "
    f"{total_char_insertions}"
)

print(
    f"CER:                       "
    f"{global_cer * 100:.2f}%"
)

print(
    f"Character Accuracy:        "
    f"{global_accuracy:.2f}%"
)


print()
print("WORD LEVEL")
print("-" * 50)

print(
    f"Total GT words:            "
    f"{total_words}"
)

print(
    f"Total word errors:         "
    f"{total_word_errors}"
)

print(
    f"Total substitutions:       "
    f"{total_word_substitutions}"
)

print(
    f"Total deletions:           "
    f"{total_word_deletions}"
)

print(
    f"Total insertions:          "
    f"{total_word_insertions}"
)

print(
    f"WER:                       "
    f"{global_wer * 100:.2f}%"
)


print()
print("=" * 90)
print("DONE")
print("=" * 90)