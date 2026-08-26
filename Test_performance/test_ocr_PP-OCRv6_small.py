from paddleocr import PaddleOCR
import time

image_path = r"C:\Users\Asus\OneDrive\Desktop\PaddleOCR-3.7.0\PaddleOCR-3.7.0\Test_performance\images\6984bad10f763d83586fdd3f.jpg"

ocr = PaddleOCR(
    engine="onnxruntime",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

start = time.perf_counter()

results = ocr.predict(image_path)


for result in results:
    result.print()


print(f"Time: {time.perf_counter() - start:.2f}s")