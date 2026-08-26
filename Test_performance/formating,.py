from paddleocr import PaddleOCR
from datetime import datetime
import json
import os
import re


# ============================================================
# CONFIG
# ============================================================

IMAGE_PATH = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3f.jpg"

OUTPUT_DIR = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\selected_model"

OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "odoo_invoice_6984bad10f763d83586fdd3f.json"
)


# ============================================================
# TINY MODEL
# ============================================================

ocr = PaddleOCR(
    engine="onnxruntime",

    text_detection_model_name="PP-OCRv6_tiny_det",
    text_recognition_model_name="PP-OCRv6_tiny_rec",

    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)


# ============================================================
# HELPERS
# ============================================================

def find_index(lines, starts_with):
    starts_with = starts_with.lower()

    for i, line in enumerate(lines):
        if line.lower().startswith(starts_with):
            return i

    return -1


def extract_after_colon(text):
    if ":" not in text:
        return ""

    return text.split(":", 1)[1].strip()


def parse_number(value):
    """
    Examples:

    25,98       -> 25.98
    1 140,91    -> 1140.91
    $ 312,61    -> 312.61
    34.95       -> 34.95
    """

    value = value.replace("$", "")
    value = value.replace(" ", "")
    value = value.strip()

    if "," in value and "." not in value:
        value = value.replace(",", ".")

    elif "," in value and "." in value:
        # European style: 1.234,56
        if value.rfind(",") > value.rfind("."):
            value = value.replace(".", "")
            value = value.replace(",", ".")

    try:
        return float(value)

    except ValueError:
        return None


def parse_percentage(value):
    value = value.replace("%", "").strip()
    return parse_number(value)


def parse_date(value):
    """
    OCR:
        11/16/2011

    Odoo:
        2011-11-16
    """

    try:
        return datetime.strptime(
            value,
            "%m/%d/%Y"
        ).strftime("%Y-%m-%d")

    except ValueError:
        return value


def is_item_number(value):
    return bool(
        re.fullmatch(
            r"\d+\.?",
            value.strip()
        )
    )


def is_numeric_value(value):
    value = value.strip()

    return bool(
        re.fullmatch(
            r"\$?\s*\d[\d ]*[,.]\d{2}",
            value
        )
    )


# ============================================================
# HEADER PARSER
# ============================================================

def parse_header(lines):

    invoice_index = find_index(
        lines,
        "Invoice no"
    )

    date_index = find_index(
        lines,
        "Date of issue"
    )

    seller_index = find_index(
        lines,
        "Seller"
    )

    client_index = find_index(
        lines,
        "Client"
    )


    # --------------------------------------------------------
    # Invoice number
    # --------------------------------------------------------

    invoice_number = ""

    if invoice_index != -1:
        invoice_number = extract_after_colon(
            lines[invoice_index]
        )


    # --------------------------------------------------------
    # Invoice date
    # --------------------------------------------------------

    invoice_date_raw = ""

    if date_index != -1:

        invoice_date_raw = extract_after_colon(
            lines[date_index]
        )

        if not invoice_date_raw:
            if date_index + 1 < len(lines):
                invoice_date_raw = lines[
                    date_index + 1
                ]


    invoice_date = parse_date(
        invoice_date_raw
    )


    # --------------------------------------------------------
    # Tax IDs
    # --------------------------------------------------------

    tax_lines = [
        line
        for line in lines
        if line.lower().startswith("tax")
    ]

    seller_tax_id = ""
    client_tax_id = ""

    if len(tax_lines) >= 1:
        seller_tax_id = extract_after_colon(
            tax_lines[0]
        )

    if len(tax_lines) >= 2:
        client_tax_id = extract_after_colon(
            tax_lines[1]
        )


    # --------------------------------------------------------
    # IBAN
    # --------------------------------------------------------

    iban = ""

    for line in lines:

        if line.upper().startswith("IBAN"):

            iban = extract_after_colon(
                line
            )

            iban = iban.replace(" ", "")

            break


    # --------------------------------------------------------
    # Seller / Client
    #
    # Layout from this invoice:
    #
    # Seller:
    # Client:
    # seller name
    # client name
    # seller street
    # client street
    # seller city
    # client city
    # --------------------------------------------------------

    seller = {
        "name": "",
        "street": "",
        "city_line": "",
        "tax_id": seller_tax_id,
        "iban": iban,
    }

    client = {
        "name": "",
        "street": "",
        "city_line": "",
        "tax_id": client_tax_id,
    }


    if client_index != -1:

        start = client_index + 1

        if start < len(lines):
            seller["name"] = lines[start]

        if start + 1 < len(lines):
            client["name"] = lines[start + 1]

        if start + 2 < len(lines):
            seller["street"] = lines[start + 2]

        if start + 3 < len(lines):
            client["street"] = lines[start + 3]

        if start + 4 < len(lines):
            seller["city_line"] = lines[start + 4]

        if start + 5 < len(lines):
            client["city_line"] = lines[start + 5]


    return {
        "invoice_number": invoice_number,
        "invoice_date_raw": invoice_date_raw,
        "invoice_date": invoice_date,
        "seller": seller,
        "client": client,
    }


# ============================================================
# ITEM PARSER
# ============================================================

def parse_items(lines):

    try:
        items_start = lines.index("ITEMS")

    except ValueError:
        return []


    try:
        summary_start = lines.index("SUMMARY")

    except ValueError:
        summary_start = len(lines)


    table = lines[
        items_start + 1:
        summary_start
    ]


    # --------------------------------------------------------
    # Find first numbered item
    # --------------------------------------------------------

    start = 0

    while start < len(table):

        if is_item_number(table[start]):
            break

        start += 1


    table = table[start:]

    items = []

    i = 0


    while i < len(table):

        if not is_item_number(
            table[i]
        ):
            i += 1
            continue


        line_number = int(
            table[i].replace(".", "")
        )

        i += 1


        # ----------------------------------------------------
        # Find quantity.
        #
        # Quantity is identified because next token is "each".
        # ----------------------------------------------------

        quantity_index = None


        for j in range(i, len(table) - 1):

            if (
                is_numeric_value(table[j])
                and
                table[j + 1].lower() in
                {"each", "unit", "pcs", "pc"}
            ):

                quantity_index = j
                break


        if quantity_index is None:
            break


        description_before = table[
            i:quantity_index
        ]


        if quantity_index + 5 >= len(table):
            break


        quantity_raw = table[
            quantity_index
        ]

        uom = table[
            quantity_index + 1
        ]

        price_unit_raw = table[
            quantity_index + 2
        ]

        net_worth_raw = table[
            quantity_index + 3
        ]

        vat_raw = table[
            quantity_index + 4
        ]

        gross_worth_raw = table[
            quantity_index + 5
        ]


        next_index = quantity_index + 6


        # ----------------------------------------------------
        # Description may continue after the prices
        # ----------------------------------------------------

        description_after = []


        while next_index < len(table):

            if is_item_number(
                table[next_index]
            ):
                break

            description_after.append(
                table[next_index]
            )

            next_index += 1


        description_parts = (
            description_before
            +
            description_after
        )


        description = " ".join(
            description_parts
        ).strip()


        item = {
            "line_number": line_number,

            "description": description,

            "quantity": parse_number(
                quantity_raw
            ),

            "uom": uom,

            "price_unit": parse_number(
                price_unit_raw
            ),

            "net_worth_ocr": parse_number(
                net_worth_raw
            ),

            "vat_rate": parse_percentage(
                vat_raw
            ),

            "gross_worth_ocr": parse_number(
                gross_worth_raw
            ),

            "raw": {
                "quantity": quantity_raw,
                "price_unit": price_unit_raw,
                "net_worth": net_worth_raw,
                "vat": vat_raw,
                "gross_worth": gross_worth_raw,
            }
        }


        items.append(
            item
        )

        i = next_index


    return items


# ============================================================
# SUMMARY PARSER
# ============================================================

def parse_summary(lines):

    if "SUMMARY" not in lines:

        return {
            "vat_rate": None,
            "untaxed_amount": None,
            "tax_amount": None,
            "total": None,
        }


    start = lines.index(
        "SUMMARY"
    )


    summary_lines = lines[
        start + 1:
    ]


    vat_rate = None
    untaxed = None
    tax_amount = None
    total = None


    # --------------------------------------------------------
    # Find summary VAT %
    # --------------------------------------------------------

    percent_index = None


    for i, line in enumerate(
        summary_lines
    ):

        if re.fullmatch(
            r"\d+[,.]?\d*%",
            line.strip()
        ):

            percent_index = i

            vat_rate = parse_percentage(
                line
            )

            break


    # --------------------------------------------------------
    # Numbers immediately after VAT percentage:
    #
    # Net Worth
    # VAT
    # Gross Worth
    # --------------------------------------------------------

    if percent_index is not None:

        numeric_values = []

        for line in summary_lines[
            percent_index + 1:
        ]:

            if line.lower() == "total":
                break

            if is_numeric_value(
                line
            ):

                numeric_values.append(
                    parse_number(line)
                )


        if len(numeric_values) >= 3:

            untaxed = numeric_values[0]
            tax_amount = numeric_values[1]
            total = numeric_values[2]


    return {
        "vat_rate": vat_rate,
        "untaxed_amount": untaxed,
        "tax_amount": tax_amount,
        "total": total,
    }


# ============================================================
# BUILD STRUCTURED JSON
# ============================================================

def build_invoice_json(
    header,
    items,
    summary,
    rec_texts,
    rec_scores
):

    client = header["client"]
    seller = header["seller"]


    invoice_lines = []


    for item in items:

        invoice_lines.append({

            "line_number":
                item["line_number"],

            # Odoo Product field
            # Must later be resolved to product_id
            "product_lookup": {
                "name":
                    item["description"],

                "product_id":
                    None,
            },

            # Odoo invoice line description
            "name":
                item["description"],

            # Odoo Quantity
            "quantity":
                item["quantity"],

            # OCR unit
            "uom":
                item["uom"],

            # Odoo Price
            "price_unit":
                item["price_unit"],

            # Odoo Disc.%
            "discount":
                0.0,

            # Odoo Taxes
            # Must later resolve this to account.tax ID
            "tax_lookup": {
                "rate":
                    item["vat_rate"],

                "type":
                    "sale",

                "tax_id":
                    None,
            },

            # Account must be resolved by product/account logic
            "account_lookup": {
                "account_id":
                    None,
            },

            # OCR values used for verification
            "ocr_amounts": {
                "net_worth":
                    item["net_worth_ocr"],

                "gross_worth":
                    item["gross_worth_ocr"],
            }
        })


    avg_confidence = None

    if rec_scores:

        avg_confidence = (
            sum(rec_scores)
            /
            len(rec_scores)
        )


    return {

        # ----------------------------------------------------
        # SOURCE
        # ----------------------------------------------------

        "source": {
            "type":
                "ocr",

            "image":
                IMAGE_PATH,

            "ocr_model":
                "PP-OCRv6_tiny",

            "engine":
                "onnxruntime",

            "average_recognition_confidence":
                avg_confidence,
        },


        # ----------------------------------------------------
        # ORIGINAL OCR DOCUMENT
        # ----------------------------------------------------

        "ocr": {
            "rec_texts":
                rec_texts,

            "rec_scores":
                rec_scores,

            "full_text":
                " ".join(rec_texts),
        },


        # ----------------------------------------------------
        # EXTRACTED INVOICE
        # ----------------------------------------------------

        "invoice": {

            "invoice_number":
                header["invoice_number"],

            "invoice_date":
                header["invoice_date"],

            "due_date":
                None,

            "seller":
                seller,

            "client":
                client,

            "items":
                invoice_lines,

            "summary":
                summary,
        },


        # ----------------------------------------------------
        # ODOO FIELD MAPPING
        # ----------------------------------------------------

        "odoo_mapping": {

            "model":
                "account.move",

            # Customer Invoice
            "move_type":
                "out_invoice",


            # ------------------------------------------------
            # Customer
            #
            # UI:
            # Customer
            #
            # Field:
            # partner_id
            #
            # Need Odoo res.partner ID before final API create.
            # ------------------------------------------------

            "partner": {

                "field":
                    "partner_id",

                "partner_id":
                    None,

                "lookup": {
                    "name":
                        client["name"],

                    "vat":
                        client["tax_id"],

                    "street":
                        client["street"],

                    "city_line":
                        client["city_line"],
                }
            },


            # ------------------------------------------------
            # Invoice Date
            # ------------------------------------------------

            "invoice_date":
                header["invoice_date"],


            # ------------------------------------------------
            # Due Date
            #
            # Not available in OCR
            # ------------------------------------------------

            "invoice_date_due":
                None,


            # ------------------------------------------------
            # Journal
            #
            # UI shows "Customer Invoices"
            # Need account.journal ID before final create.
            # ------------------------------------------------

            "journal": {

                "field":
                    "journal_id",

                "journal_id":
                    None,

                "lookup": {
                    "name":
                        "Customer Invoices",

                    "type":
                        "sale",
                }
            },


            # ------------------------------------------------
            # Keep OCR invoice number as source/reference.
            #
            # Odoo's own invoice number can still be generated
            # normally when the invoice is posted.
            # ------------------------------------------------

            "ref":
                header["invoice_number"],


            # ------------------------------------------------
            # Invoice lines
            # ------------------------------------------------

            "invoice_line_ids":
                invoice_lines,


            # ------------------------------------------------
            # OCR totals for checking against Odoo totals
            # ------------------------------------------------

            "expected_totals": {

                "amount_untaxed":
                    summary["untaxed_amount"],

                "amount_tax":
                    summary["tax_amount"],

                "amount_total":
                    summary["total"],
            },
        },


        # ----------------------------------------------------
        # FIELDS THAT STILL NEED ODOO RESOLUTION
        # ----------------------------------------------------

        "resolution_required": [

            "partner_id",

            "journal_id",

            "product_id for each line",

            "account_id for each line",

            "tax_id for each line",
        ],
    }


# ============================================================
# RUN OCR
# ============================================================

results = list(
    ocr.predict(
        IMAGE_PATH
    )
)


# ============================================================
# RAW PADDLEOCR OUTPUT
# ============================================================

print("\n" + "=" * 80)
print("RAW PADDLEOCR OUTPUT")
print("=" * 80)


for result in results:
    result.print()


# ============================================================
# EXTRACT OCR DATA
# ============================================================

rec_texts = []
rec_scores = []


for result in results:

    data = result.json

    if isinstance(data, str):
        data = json.loads(data)

    data = data.get(
        "res",
        data
    )


    rec_texts.extend(
        str(text)
        for text in data.get(
            "rec_texts",
            []
        )
    )


    rec_scores.extend(
        float(score)
        for score in data.get(
            "rec_scores",
            []
        )
    )


# ============================================================
# CLEAN OCR OUTPUT
# ============================================================

print("\n" + "=" * 80)
print("OCR TEXT")
print("=" * 80)


for text in rec_texts:
    print(text)


# ============================================================
# PARSE
# ============================================================

header = parse_header(
    rec_texts
)

items = parse_items(
    rec_texts
)

summary = parse_summary(
    rec_texts
)


# ============================================================
# CREATE ODOO JSON
# ============================================================

invoice_json = build_invoice_json(
    header,
    items,
    summary,
    rec_texts,
    rec_scores
)


# ============================================================
# SAVE JSON
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True)


with open(OUTPUT_JSON,"w",encoding="utf-8") as file:
    json.dump(
        invoice_json,
        file,
        indent=4,
        ensure_ascii=False)


# ============================================================
# SHOW STRUCTURED RESULT
# ============================================================

print("\n" + "=" * 80)
print("STRUCTURED JSON")
print("=" * 80)


print(json.dumps(
        invoice_json,
        indent=4,
        ensure_ascii=False))

print("\n" + "=" * 80)
print("JSON SAVED")
print("=" * 80)

print(OUTPUT_JSON)