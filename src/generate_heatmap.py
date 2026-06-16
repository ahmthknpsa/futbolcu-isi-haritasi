import cv2
import numpy as np
from ultralytics import YOLO
import os

# --- AYARLAR ---
MODEL_PATH = os.path.join("runs", "detect", "train6", "weights", "best.pt")
VIDEO_PATH = os.path.join("data", "mac1.mp4")
OUTPUT_PATH = os.path.join("runs", "detect", "heatmap", "heatmap_output.png")
ROI_FILE = os.path.join("data", "field_roi.txt")

ALPHA = 0.6
CONF_THRESHOLD = 0.35
MIN_BOX_AREA = 400
MAX_BOX_AREA = 20000
ROI_MARGIN = 35   # saha sınırına en az 35 px içeride olsun

def load_roi_polygon():
    if not os.path.exists(ROI_FILE):
        return None

    points = []
    with open(ROI_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) == 2:
                x, y = map(int, parts)
                points.append((x, y))

    if len(points) != 4:
        return None

    return np.array(points, dtype=np.int32)

def generate_heatmap():
    # 1. Modeli yükle
    if not os.path.exists(MODEL_PATH):
        print(f"HATA: Model bulunamadı: {MODEL_PATH}")
        return

    print(f"Model yükleniyor: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # 2. ROI yükle
    roi_cnt = load_roi_polygon()
    if roi_cnt is None:
        print(f"HATA: ROI yüklenemedi: {ROI_FILE}")
        return

    # 3. Videoyu aç
    if not os.path.exists(VIDEO_PATH):
        print(f"HATA: Video bulunamadı: {VIDEO_PATH}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video işleniyor: {VIDEO_PATH} ({width}x{height}, {frame_count} kare)")

    heatmap_matrix = np.zeros((height, width), dtype=np.float32)

    ret, first_frame = cap.read()
    if not ret:
        print("HATA: Video okunamadı.")
        return

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"İşlenen kare: {frame_idx}/{frame_count}")

        results = model(frame, conf=CONF_THRESHOLD, verbose=False)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id != 0:
                    continue

                conf = float(box.conf[0]) if box.conf is not None else 0.0
                if conf < CONF_THRESHOLD:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                w = x2 - x1
                h = y2 - y1
                area = w * h

                # Boyut filtresi
                if area < MIN_BOX_AREA or area > MAX_BOX_AREA:
                    continue

                # Ayak noktası
                foot_x = int((x1 + x2) / 2)
                foot_y = int(y2)

                foot_x = max(0, min(foot_x, width - 1))
                foot_y = max(0, min(foot_y, height - 1))

                # ROI içinde mi ve kenardan yeterince uzakta mı?
                dist = cv2.pointPolygonTest(roi_cnt, (float(foot_x), float(foot_y)), True)

                # dist < 0  => dışarıda
                # dist çok küçük => kenara çok yakın
                if dist < ROI_MARGIN:
                    continue

                heatmap_matrix[foot_y, foot_x] += 1

    cap.release()

    print("Isı haritası oluşturuluyor ve işleniyor...")

    heatmap_blurred = cv2.GaussianBlur(heatmap_matrix, (0, 0), sigmaX=30, sigmaY=30)

    if np.max(heatmap_blurred) > 0:
        heatmap_norm = cv2.normalize(heatmap_blurred, None, 0, 255, cv2.NORM_MINMAX)
    else:
        heatmap_norm = heatmap_blurred

    heatmap_norm = heatmap_norm.astype(np.uint8)

    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(first_frame, 1 - ALPHA, heatmap_color, ALPHA, 0)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    cv2.imwrite(OUTPUT_PATH, overlay)

    print(f"İşlem tamamlandı. Isı haritası kaydedildi: {os.path.abspath(OUTPUT_PATH)}")

if __name__ == "__main__":
    generate_heatmap()