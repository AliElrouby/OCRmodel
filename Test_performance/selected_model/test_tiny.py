from paddleocr import PaddleOCR
from arabic_reshaper import reshape
from bidi.algorithm import get_display
import json

IMAGE_PATH = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3f.jpg"
ocr = PaddleOCR(
    engine="onnxruntime",
    text_detection_model_name="PP-OCRv6_tiny_det",
    text_recognition_model_name="PP-OCRv6_tiny_rec",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

results = ocr.predict(IMAGE_PATH)
for result in results:
    # ========================================================
    # 1. RAW PADDLEOCR OUTPUT
    # ========================================================
    print("\n" + "=" * 80)
    print("RAW PADDLEOCR OUTPUT")
    print("=" * 80)
    result.print()
    # ========================================================
    # 2. CLEAN OCR TEXT
    # ========================================================
    data = result.json
    if isinstance(data, str):
        data = json.loads(data)
    data = data.get("res", data)
    texts = data.get("rec_texts", [])
    print("\n" + "=" * 80)
    print("CLEAN OCR TEXT")
    print("=" * 80)

    for text in texts:
        formatted_text = get_display(reshape(str(text)))
        print(formatted_text)