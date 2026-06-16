import cv2
from ultralytics import YOLO
import os
import numpy as np

# --- AYARLAR ---
MODEL_PATH = os.path.join("runs", "detect", "train6", "weights", "best.pt")
SOURCE_PATH = "data/mac1.mp4"
ROI_FILE = os.path.join("data", "field_roi.txt")

# Global değişken: Seçilen noktalar
points = []


def load_roi():
    if os.path.exists(ROI_FILE):
        try:
            with open(ROI_FILE, "r") as f:
                loaded_points = []

                for line in f:
                    parts = line.strip().split(",")

                    if len(parts) == 2:
                        loaded_points.append((int(parts[0]), int(parts[1])))

                if len(loaded_points) == 4:
                    print(f"ROI dosyadan yüklendi: {ROI_FILE}")
                    return loaded_points

        except Exception as e:
            print(f"ROI yüklenirken hata: {e}")

    return None


def save_roi(pts):
    try:
        with open(ROI_FILE, "w") as f:
            for p in pts:
                f.write(f"{p[0]},{p[1]}\n")

        print(f"ROI kaydedildi: {ROI_FILE}")

    except Exception as e:
        print(f"ROI kaydedilirken hata: {e}")


def select_points(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            print(f"Nokta seçildi: {x}, {y}")


def test_model():
    global points

    if not os.path.exists(MODEL_PATH):
        print(f"HATA: Model dosyası bulunamadı: {MODEL_PATH}")
        return

    print(f"Model yükleniyor: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print(f"İşleniyor: {SOURCE_PATH} ...")

    if not os.path.exists(SOURCE_PATH):
        print(f"HATA: Kaynak video dosyası bulunamadı: {SOURCE_PATH}")
        return

    cap = cv2.VideoCapture(SOURCE_PATH)

    ret, first_frame = cap.read()
    if not ret:
        print("HATA: Video okunamadı.")
        return

    # --- ROI KONTROL VE SEÇİM ---
    points = load_roi()

    if points is None:
        points = []

        print("Kayıtlı alan bulunamadı.")
        print("Lütfen açılan pencerede tespit yapılacak alanın köşelerini belirlemek için 4 nokta seçin.")
        print("Seçim tamamlanınca 'q' tuşuna basarak devam edin.")

        window_name = "Alan Secimi"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(window_name, select_points)

        while True:
            temp_frame = first_frame.copy()

            if len(points) > 0:
                for p in points:
                    cv2.circle(temp_frame, p, 8, (0, 0, 255), -1)

            if len(points) > 1:
                pts_array = np.array(points, dtype=np.int32)
                cv2.polylines(temp_frame, [pts_array], False, (0, 255, 0), 3)

            if len(points) == 4:
                cv2.line(temp_frame, points[-1], points[0], (0, 255, 0), 3)

                cv2.putText(
                    temp_frame,
                    "Tamamlamak icin 'q' basin",
                    (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 255, 0),
                    3
                )

            cv2.imshow(window_name, temp_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") and len(points) == 4:
                break

        cv2.destroyWindow(window_name)
        save_roi(points)

    # ROI konturu
    roi_cnt = np.array(points, dtype=np.int32)

    # Videoyu başa sar
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("Video işleniyor...")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    output_dir = os.path.join("runs", "detect", "predict_test_sonuc_refined")
    os.makedirs(output_dir, exist_ok=True)

    out_path = os.path.join(output_dir, "output.mp4")
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            conf=0.25,
            imgsz=1280,
            verbose=False
        )

        annotated_frame = frame.copy()

        # İstersen saha ROI çizgisini görmek için bu satırı açabilirsin
        # cv2.polylines(annotated_frame, [roi_cnt], True, (0, 255, 0), 3)

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Ayak noktası üzerinden ROI kontrolü
                cx = (x1 + x2) // 2
                cy = y2

                in_roi = cv2.pointPolygonTest(
                    roi_cnt,
                    (float(cx), float(cy)),
                    False
                )

                if in_roi < 0:
                    continue

                # Sadece kutu çiz, ID yazma
                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    4
                )

        out.write(annotated_frame)

        frame_count += 1

        if frame_count % 30 == 0:
            print(f"İşlenen kare: {frame_count}/{total_frames}")

    cap.release()
    out.release()

    print("\nİşlem tamamlandı!")
    print(f"Tespit videosu şuraya kaydedildi: {out_path}")


if __name__ == "__main__":
    test_model()