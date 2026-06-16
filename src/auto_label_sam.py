import os
import cv2
import torch
import numpy as np
from ultralytics import SAM

# --- AYARLAR ---
INPUT_DIR = os.path.join("data", "annotated_frames")
OUTPUT_DIR = os.path.join("data", "labels")
ROI_FILE = os.path.join("data", "field_roi.txt")

# Model (İndirilecek)
MODEL_NAME = "sam2.1_b.pt" # Küçük model (hızlı), daha iyisi için 'sam2.1_l.pt'

def load_field_roi():
    if not os.path.exists(ROI_FILE):
        return None
    with open(ROI_FILE, "r") as f:
        line = f.readline().strip()
        if not line:
            return None
        return list(map(int, line.split()))

def convert_to_yolo_format(x, y, w, h, img_w, img_h):
    x_center = (x + w / 2.0) / img_w
    y_center = (y + h / 2.0) / img_h
    width = w / img_w
    height = h / img_h
    return 0, x_center, y_center, width, height

def auto_label_with_sam():
    if not os.path.exists(INPUT_DIR):
        print(f"HATA: {INPUT_DIR} bulunamadı.")
        return

    # ROI Kontrolü
    roi_coords = load_field_roi()
    if not roi_coords:
        print("HATA: Saha ROI bilgisi yok. Lütfen 'src/pick_field_corners.py' çalıştırın.")
        return
    
    field_x, field_y, field_right, field_bottom = roi_coords
    
    print("SAM Modeli Yükleniyor... (İlk seferde indirecektir)")
    model = SAM(MODEL_NAME)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"Toplam {len(files)} görüntü işlenecek. Bu işlem biraz sürebilir...")

    for i, filename in enumerate(files):
        file_path = os.path.join(INPUT_DIR, filename)
        img = cv2.imread(file_path)
        if img is None: continue
        
        img_h, img_w = img.shape[:2]
        
        # SAM ile segmentasyon yap (Tüm resim üzerinde)
        # conf=0.4: Orta seviye güven
        # iou=0.8: Örtüşme eşiği
        results = model(file_path, conf=0.4, iou=0.8, verbose=False)
        
        yolo_lines = []
        
        if results[0].masks is not None:
            # Maskelerden bounding box çıkar
            # xyxy formatında kutular: [x1, y1, x2, y2]
            boxes = results[0].boxes.xyxy.cpu().numpy()
            
            for box in boxes:
                x1, y1, x2, y2 = box
                w = x2 - x1
                h = y2 - y1
                
                # 1. SAHA İÇİNDE Mİ?
                # Kutunun merkezi ROI içinde olmalı
                cx = x1 + w/2
                cy = y1 + h/2
                
                if not (field_x < cx < field_right and field_y < cy < field_bottom):
                    continue
                
                # 2. BOYUT KONTROLÜ (Futbolcu etiketleri genelde küçüktür)
                area = w * h
                # Çok küçük gürültüleri ve devasa alanları (saha çizgileri) at
                if area < 100 or area > 5000:
                    continue
                
                # 3. ŞEKİL KONTROLÜ (Kareye yakınlık)
                aspect = w / h
                if 0.4 < aspect < 2.5:
                    cls, xc, yc, yw, yh = convert_to_yolo_format(x1, y1, w, h, img_w, img_h)
                    yolo_lines.append(f"{cls} {xc:.6f} {yc:.6f} {yw:.6f} {yh:.6f}")

        # Kaydet
        if yolo_lines:
            txt_filename = os.path.splitext(filename)[0] + ".txt"
            with open(os.path.join(OUTPUT_DIR, txt_filename), "w") as f:
                f.write("\n".join(yolo_lines))
            print(f"[{i+1}/{len(files)}] {filename}: {len(yolo_lines)} etiket oluşturuldu.")
        else:
            print(f"[{i+1}/{len(files)}] {filename}: Etiket bulunamadı.")

    print("\nİşlem Tamamlandı.")

if __name__ == "__main__":
    auto_label_with_sam()