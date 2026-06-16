import cv2
import os
import random

# --- AYARLAR ---
IMAGES_DIR = os.path.join("data", "raw_frames")
LABELS_DIR = os.path.join("data", "labels")
OUTPUT_DIR = os.path.join("data", "visualization_check")

def yolo_to_pixel(x_center, y_center, width, height, img_w, img_h):
    """
    YOLO formatındaki (0-1) koordinatları piksel değerlerine çevirir.
    """
    w_pixel = int(width * img_w)
    h_pixel = int(height * img_h)
    x_pixel = int(x_center * img_w - w_pixel / 2)
    y_pixel = int(y_center * img_h - h_pixel / 2)
    return x_pixel, y_pixel, w_pixel, h_pixel

def visualize():
    if not os.path.exists(IMAGES_DIR) or not os.path.exists(LABELS_DIR):
        print("HATA: 'data/annotated_frames' veya 'data/labels' klasörü eksik.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Label dosyalarını bul
    label_files = [f for f in os.listdir(LABELS_DIR) if f.endswith(".txt")]
    
    if not label_files:
        print("HATA: Hiç etiket (.txt) dosyası bulunamadı.")
        return

    # Rastgele 5 tanesini seçip kontrol edelim
    sample_files = random.sample(label_files, min(5, len(label_files)))

    print(f"Toplam {len(label_files)} etiket bulundu. {len(sample_files)} tanesi görselleştiriliyor...")

    for label_file in sample_files:
        # İlgili görüntü dosyasını bul (uzantısı jpg, png vs olabilir)
        base_name = os.path.splitext(label_file)[0]
        image_file = None
        for ext in [".jpg", ".jpeg", ".png"]:
            temp_path = os.path.join(IMAGES_DIR, base_name + ext)
            if os.path.exists(temp_path):
                image_file = base_name + ext
                break
        
        if not image_file:
            print(f"UYARI: '{label_file}' için görüntü bulunamadı, geçiliyor.")
            continue

        # Görüntüyü yükle
        img_path = os.path.join(IMAGES_DIR, image_file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        
        # Label dosyasını oku
        with open(os.path.join(LABELS_DIR, label_file), "r") as f:
            lines = f.readlines()

        # Kutuları çiz
        box_count = 0
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            
            cls_id = int(parts[0])
            xc, yc, yw, yh = map(float, parts[1:])
            
            x, y, box_w, box_h = yolo_to_pixel(xc, yc, yw, yh, w, h)

            # Mavi renkte kalın bir kutu çiz
            cv2.rectangle(img, (x, y), (x + box_w, y + box_h), (255, 0, 0), 2)
            # Koordinatları yaz (debug için)
            cv2.putText(img, f"y:{yc:.2f}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            box_count += 1

        # Sonucu kaydet
        out_path = os.path.join(OUTPUT_DIR, f"vis_{image_file}")
        cv2.imwrite(out_path, img)
        print(f"Kaydedildi: {out_path} ({box_count} kutu)")

    print(f"\nİşlem tamam. Lütfen '{OUTPUT_DIR}' klasöründeki görüntüleri kontrol edin.")

if __name__ == "__main__":
    visualize()