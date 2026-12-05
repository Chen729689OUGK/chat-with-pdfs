import sys, json, io
import pypdfium2 as pdfium
import Vision
from Foundation import NSData

def ocr_image(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    raw = buf.getvalue()
    data = NSData.dataWithBytes_length_(raw, len(raw))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(["fr-FR", "en-US"])
    request.setUsesLanguageCorrection_(True)
    handler.performRequests_error_([request], None)
    lines = [r.topCandidates_(1)[0].string() for r in (request.results() or [])]
    return "\n".join(lines)

pdf = pdfium.PdfDocument(sys.argv[1])
out_path = sys.argv[2]

try:
    with open(out_path, encoding="utf-8") as f:
        pages = json.load(f)
except FileNotFoundError:
    pages = []

for i in range(len(pages), len(pdf)):
    img = pdf[i].render(scale=2).to_pil().convert("RGB")
    text = ocr_image(img)
    pages.append([i + 1, text])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False)
    print(f"page {i + 1}/{len(pdf)} : {len(text)} caractères")

print("Terminé :", out_path)