from paddleocr import PaddleOCR
from arabic_reshaper import reshape
from bidi.algorithm import get_display
import time

image_path = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\6984bad10f763d83586fde06.jpg"

ocr = PaddleOCR(
    engine="onnxruntime"
)

start = time.perf_counter()

results = ocr.predict(image_path)

elapsed = time.perf_counter() - start

for result in results:
    data = result.json

    # Keep the normal PaddleOCR output
    result.print()

    # Extract recognized texts and format Arabic correctly for terminal display
    if "rec_texts" in data:
        texts = data["rec_texts"]
    else:
        texts = data.get("res", {}).get("rec_texts", [])

    print("\n--- FORMATTED OCR TEXT ---\n")

    for text in texts:
        formatted_text = get_display(reshape(text))
        print(formatted_text)

print(f"\nInference time: {elapsed:.2f} seconds")