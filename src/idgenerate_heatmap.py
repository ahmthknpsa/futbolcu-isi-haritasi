import cv2
import numpy as np
from ultralytics import YOLO
import os
import math

# --- AYARLAR ---
MODEL_PATH = os.path.join("runs", "detect", "train6", "weights", "best.pt")
VIDEO_PATH = os.path.join("data", "mac1.mp4")
ROI_FILE = os.path.join("data", "field_roi.txt")

OUTPUT_PATH = os.path.join("runs", "detect", "heatmap", "id_heatmap_output.png")

ALPHA = 0.6
CONF_THRESHOLD = 0.35
MIN_BOX_AREA = 400
MAX_BOX_AREA = 20000
ROI_MARGIN = 35

# Takip koparsa en yakın oyuncuya devam edebilmesi için
MAX_DISTANCE_THRESHOLD = 180

# Seçim penceresi boyutu
DISPLAY_WIDTH = 1280


selected_click = None


def mouse_callback(event, x, y, flags, param):
    global selected_click

    if event == cv2.EVENT_LBUTTONDOWN:
        scale_x, scale_y = param
        original_x = int(x / scale_x)
        original_y = int(y / scale_y)
        selected_click = (original_x, original_y)
        print(f"Seçilen nokta: ({original_x}, {original_y})")


def calculate_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def load_roi_polygon():
    if not os.path.exists(ROI_FILE):
        return None

    points = []

    with open(ROI_FILE, "r") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    # Format:
    # 475,168
    # 3402,150
    # 3385,2005
    # 492,1975
    if len(lines) == 4 and "," in lines[0]:
        for line in lines:
            x, y = map(int, line.split(","))
            points.append((x, y))

    # Format:
    # 475 168 3402 2005
    elif len(lines) == 1:
        parts = lines[0].replace(",", " ").split()
        nums = list(map(int, parts))

        if len(nums) == 4:
            left, top, right, bottom = nums
            points = [
                (left, top),
                (right, top),
                (right, bottom),
                (left, bottom)
            ]

    if len(points) != 4:
        return None

    return np.array(points, dtype=np.int32)


def get_players_from_result(result, width, height, roi_cnt):
    players = {}

    if result.boxes is None:
        return players

    for box in result.boxes:
        if box.id is None:
            continue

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

        if area < MIN_BOX_AREA or area > MAX_BOX_AREA:
            continue

        track_id = int(box.id.item())

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        foot_x = int((x1 + x2) / 2)
        foot_y = int(y2)

        foot_x = max(0, min(foot_x, width - 1))
        foot_y = max(0, min(foot_y, height - 1))

        dist_to_roi = cv2.pointPolygonTest(
            roi_cnt,
            (float(foot_x), float(foot_y)),
            True
        )

        if dist_to_roi < ROI_MARGIN:
            continue

        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        players[track_id] = {
            "box": (x1, y1, x2, y2),
            "center": (center_x, center_y),
            "foot": (foot_x, foot_y)
        }

    return players


def select_player_by_click(frame, players):
    global selected_click
    selected_click = None

    if not players:
        print("HATA: Seçim yapılacak futbolcu bulunamadı.")
        return None

    display_frame = frame.copy()

    for track_id, data in players.items():
        x1, y1, x2, y2 = data["box"]

        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 4)
        cv2.circle(display_frame, data["foot"], 8, (0, 0, 255), -1)

    h, w = display_frame.shape[:2]
    display_height = int(h * DISPLAY_WIDTH / w)

    resized = cv2.resize(display_frame, (DISPLAY_WIDTH, display_height))

    scale_x = DISPLAY_WIDTH / w
    scale_y = display_height / h

    window_name = "Oyuncu Secimi - Secmek istedigin futbolcuya tikla"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, resized)
    cv2.setMouseCallback(window_name, mouse_callback, (scale_x, scale_y))

    print("\n--- OYUNCU SEÇİMİ ---")
    print("Açılan pencerede heatmap çıkarılacak futbolcunun üzerine tıkla.")
    print("Tıkladıktan sonra pencere kapanacak.")
    print("----------------------\n")

    while selected_click is None:
        key = cv2.waitKey(20) & 0xFF

        if key == ord("q"):
            cv2.destroyWindow(window_name)
            print("Seçim iptal edildi.")
            return None

    cv2.destroyWindow(window_name)

    click_x, click_y = selected_click

    # Önce tıklanan nokta kutunun içinde mi diye bak
    for track_id, data in players.items():
        x1, y1, x2, y2 = data["box"]

        if x1 <= click_x <= x2 and y1 <= click_y <= y2:
            print(f"Seçilen oyuncu ID: {track_id}")
            return track_id

    # Eğer kutunun içine tıklanmadıysa en yakın merkeze sahip oyuncuyu seç
    nearest_id = None
    nearest_distance = float("inf")

    for track_id, data in players.items():
        dist = calculate_distance((click_x, click_y), data["center"])

        if dist < nearest_distance:
            nearest_distance = dist
            nearest_id = track_id

    print(f"En yakın oyuncu seçildi. ID: {nearest_id}, mesafe: {nearest_distance:.2f}px")
    return nearest_id


def generate_id_heatmap():
    if not os.path.exists(MODEL_PATH):
        print(f"HATA: Model bulunamadı: {MODEL_PATH}")
        return

    if not os.path.exists(VIDEO_PATH):
        print(f"HATA: Video bulunamadı: {VIDEO_PATH}")
        return

    roi_cnt = load_roi_polygon()
    if roi_cnt is None:
        print(f"HATA: ROI okunamadı: {ROI_FILE}")
        return

    print(f"Model yükleniyor: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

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

    # İlk karede tracking başlat
    first_results = model.track(
        first_frame,
        persist=True,
        conf=CONF_THRESHOLD,
        imgsz=1280,
        verbose=False
    )

    first_players = get_players_from_result(
        first_results[0],
        width,
        height,
        roi_cnt
    )

    current_target_id = select_player_by_click(first_frame, first_players)

    if current_target_id is None:
        cap.release()
        return

    last_known_pos = None

    # İlk karede seçilen oyuncuyu heatmap'e ekle
    if current_target_id in first_players:
        last_known_pos = first_players[current_target_id]["foot"]
        heatmap_matrix[last_known_pos[1], last_known_pos[0]] += 1

    frame_idx = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        if frame_idx % 100 == 0:
            print(f"İşlenen kare: {frame_idx}/{frame_count}")

        results = model.track(
            frame,
            persist=True,
            conf=CONF_THRESHOLD,
            imgsz=1280,
            verbose=False
        )

        current_frame_players = get_players_from_result(
            results[0],
            width,
            height,
            roi_cnt
        )

        # Seçilen ID bu karede varsa direkt onu kullan
        if current_target_id in current_frame_players:
            last_known_pos = current_frame_players[current_target_id]["foot"]
            heatmap_matrix[last_known_pos[1], last_known_pos[0]] += 1

        # Seçilen ID kaybolursa en yakın oyuncuya devret
        else:
            if last_known_pos is not None and len(current_frame_players) > 0:
                best_match_id = None
                min_dist = float("inf")

                for player_id, data in current_frame_players.items():
                    pos = data["foot"]
                    dist = calculate_distance(last_known_pos, pos)

                    if dist < min_dist:
                        min_dist = dist
                        best_match_id = player_id

                if min_dist < MAX_DISTANCE_THRESHOLD:
                    print(
                        f"Takip devredildi: ID {current_target_id} -> ID {best_match_id} "
                        f"(Mesafe: {min_dist:.2f}px)"
                    )

                    current_target_id = best_match_id
                    last_known_pos = current_frame_players[current_target_id]["foot"]
                    heatmap_matrix[last_known_pos[1], last_known_pos[0]] += 1

    cap.release()

    print("Seçilen oyuncu için ısı haritası oluşturuluyor...")

    heatmap_blurred = cv2.GaussianBlur(
        heatmap_matrix,
        (0, 0),
        sigmaX=30,
        sigmaY=30
    )

    if np.max(heatmap_blurred) > 0:
        heatmap_norm = cv2.normalize(
            heatmap_blurred,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )
    else:
        heatmap_norm = heatmap_blurred

    heatmap_norm = heatmap_norm.astype(np.uint8)

    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(
        first_frame,
        1 - ALPHA,
        heatmap_color,
        ALPHA,
        0
    )

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    cv2.imwrite(OUTPUT_PATH, overlay)

    print("İşlem tamamlandı.")
    print(f"Seçilen oyuncu heatmap kaydedildi: {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    generate_id_heatmap()