import cv2
import numpy as np
import os

# --- AYARLAR ---
INPUT_DIR = os.path.join("data", "raw_frames")
OUTPUT_DIR = os.path.join("data", "labels")
ROI_FILE = os.path.join("data", "field_roi.txt")

def load_field_roi():
    """field_roi.txt dosyasından koordinatları okur."""
    if not os.path.exists(ROI_FILE):
        return None
    with open(ROI_FILE, "r") as f:
        line = f.readline().strip()
        if not line:
            return None
        return list(map(int, line.split()))

def convert_to_yolo_format(x, y, w, h, img_w, img_h):
    """
    Piksel koordinatlarını YOLO formatına (0-1 arası normalize) çevirir.
    Format: class_id x_center y_center width height
    """
    x_center = (x + w / 2.0) / img_w
    y_center = (y + h / 2.0) / img_h
    width = w / img_w
    height = h / img_h
    return 0, x_center, y_center, width, height  # 0: 'player' sınıfı

def process_images():
    if not os.path.exists(INPUT_DIR):
        print(f"HATA: '{INPUT_DIR}' klasörü bulunamadı.")
        return

    # ROI dosyasını oku
    roi_coords = load_field_roi()
    if not roi_coords:
        print(f"HATA: '{ROI_FILE}' dosyası bulunamadı veya boş!")
        print("Lütfen önce 'python src/pick_field_corners.py' ile sahayı seçin.")
        return
    
    field_x, field_y, field_right, field_bottom = roi_coords
    field_w = field_right - field_x
    field_h = field_bottom - field_y
    
    print(f"Saha ROI kullanılıyor: Sol-Ust({field_x}, {field_y}), Genislik({field_w}), Yukseklik({field_h})")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not files:
        print(f"UYARI: '{INPUT_DIR}' içinde hiç görüntü bulunamadı!")
        return

    print(f"Toplam {len(files)} görüntü işlenecek...")

    for filename in files:
        file_path = os.path.join(INPUT_DIR, filename)
        img = cv2.imread(file_path)
        
        if img is None:
            continue

        img_h, img_w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 2. ROI (MANUEL SEÇİLEN ALAN)
        # Sadece bu alanı kesip işleyeceğiz
        # Koordinatların resim sınırlarını aşmadığından emin ol
        fy = max(0, field_y)
        fx = max(0, field_x)
        fh = min(img_h - fy, field_h)
        fw = min(img_w - fx, field_w)
        
        roi = img[fy:fy+fh, fx:fx+fw]
        roi_hsv = hsv[fy:fy+fh, fx:fx+fw]

        # 3. ŞEKİL TESPİTİ (GEOMETRİK YAKLAŞIM)
        # Renk maskeleriyle uğraşmak yerine, doğrudan "KUTU ŞEKLİ"ni arayacağız.
        
        # Gri tonlamaya çevir
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Kenarları keskinleştir (Daha iyi kontur için)
        # Bilateral filter kenarları korur, gürültüyü azaltır
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Canny Kenar Tespiti
        # Eşik değerlerini (50, 150) duruma göre ayarlayabiliriz
        edges = cv2.Canny(gray, 50, 150)
        
        # Kenarları birleştir (Daha kapalı kutular elde etmek için)
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        # Konturları bul
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        yolo_lines = []
        for cnt in contours:
            # Konturu basitleştir (Köşe sayısını azalt)
            epsilon = 0.04 * cv2.arcLength(cnt, True) # 0.02 - 0.05 arası iyidir
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            
            # Kutu olması için 4 köşesi olmalı (veya dikdörtgene benzemeli)
            # Ancak bazen köşeler yuvarlanmış olabilir, bu yüzden 4-8 köşe arası kabul edelim.
            if 4 <= len(approx) <= 8:
                
                # Dikdörtgen sınırlarını al
                rx, ry, rw, rh = cv2.boundingRect(approx)
                area = rw * rh # Bounding box alanı (Kontur alanı yerine bunu kullanalım)
                
                # Alan Filtresi: Çok küçük ve çok büyükleri at
                # Penaltı noktası gibi küçük şeyleri elemek için alt limiti artırdık (100 -> 250)
                if 250 < area < 4000:
                    
                    # Şekil Filtresi: Kare veya Dikdörtgen (Aşırı ince uzun olmamalı)
                    aspect = float(rw) / rh
                    if 0.5 < aspect < 2.0:
                        
                        # --- RENK VE DOKU DOĞRULAMASI ---
                        # Bulduğumuz bu "Kutu" gerçekten bir oyuncu mu?
                        # ROI içindeki kutu bölgesini al
                        box_roi = roi_hsv[ry:ry+rh, rx:rx+rw]
                        box_roi_gray = gray[ry:ry+rh, rx:rx+rw]
                        
                        # 1. Renk Analizi
                        mean_sat = np.mean(box_roi[:, :, 1])
                        mean_val = np.mean(box_roi[:, :, 2])
                        mean_hue = np.mean(box_roi[:, :, 0])
                        
                        # 2. Doku Analizi (Standart Sapma)
                        # Futbolcular formaları, şortları, tenleri ile bir doku oluşturur (yüksek varyans).
                        # Penaltı/Korner noktaları ise düz renktir (düşük varyans).
                        std_dev = np.std(box_roi_gray)
                        
                        # Kriterler:
                        # a) Renkli Nesneler: Doygunluk yüksek (>50)
                        is_colorful = mean_sat > 50
                        
                        # b) Parlak/Beyaz Nesneler: Parlaklık yüksek (>160) VE Doku var (>10)
                        # Beyaz forma ile beyaz noktayı ayıran kritik nokta dokudur.
                        is_white_player = (mean_val > 160) and (std_dev > 10)
                        
                        # c) Çim Olmayan: Hue değeri yeşil aralığında değilse veya doygunluk çok düşükse
                        # Çim genellikle Hue 35-85 arasındadır.
                        is_grass = (35 < mean_hue < 85) and (mean_sat < 150)

                        if (is_colorful or is_white_player) and not is_grass:
                            # ROI koordinatlarını globale çevir
                            final_x = rx + fx

                    final_x = rx + fx
                    final_y = ry + fy
                    
                    cls, xc, yc, yw, yh = convert_to_yolo_format(final_x, final_y, rw, rh, img_w, img_h)
                    yolo_lines.append(f"{cls} {xc:.6f} {yc:.6f} {yw:.6f} {yh:.6f}")

        # Eğer nesne bulduysak dosyayı kaydet
        if yolo_lines:
            txt_filename = os.path.splitext(filename)[0] + ".txt"
            txt_path = os.path.join(OUTPUT_DIR, txt_filename)
            
            with open(txt_path, "w") as f:
                f.write("\n".join(yolo_lines))
            
            print(f"Oluşturuldu: {txt_filename} ({len(yolo_lines)} nesne)")
        else:
            print(f"Nesne bulunamadı: {filename}")

    print("\nİşlem tamamlandı.")
    print(f"Etiket dosyaları '{OUTPUT_DIR}' klasöründe.")

if __name__ == "__main__":
    process_images()