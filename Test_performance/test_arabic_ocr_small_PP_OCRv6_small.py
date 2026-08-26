from paddleocr import PaddleOCR
from arabic_reshaper import reshape
from bidi.algorithm import get_display
import time

image_path = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\image.jpg"

ocr = PaddleOCR(
    lang="ar",
    engine="onnxruntime",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

start = time.perf_counter()

results = ocr.predict(image_path)

for result in results:
    data = result.json

    # Depending on PaddleOCR version, rec_texts may be directly
    # inside the dictionary or inside "res".
    if "rec_texts" in data:
        texts = data["rec_texts"]
    else:
        texts = data.get("res", {}).get("rec_texts", [])

    print("\n--- OCR TEXT ---\n")

    for text in texts:
        # reshape Arabic only for terminal display
        display_text = get_display(reshape(text))
        print(display_text)

elapsed = time.perf_counter() - start

print(f"\nTime: {elapsed:.2f}s")