import cv2
import os
import glob

# AYARLAR
VIDEO_PATH = os.path.join("data", "hamvideo.mp4")
LABELS_DIR = os.path.join("data", "labels")
# Yeni temiz resimleri buraya kaydedelim (karışmasın diye yeni klasör)
OUTPUT_DIR = os.path.join("data", "clean_images")

def extract_frames():
    if not os.path.exists(VIDEO_PATH):
        print(f"HATA: Video bulunamadı: {VIDEO_PATH}")
        return

    if not os.path.exists(LABELS_DIR):
        print(f"HATA: Etiket klasörü bulunamadı: {LABELS_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Temizlik: Klasördeki eski dosyaları sil
    for f in os.listdir(OUTPUT_DIR):
        file_path = os.path.join(OUTPUT_DIR, f)
        if os.path.isfile(file_path):
            os.remove(file_path)

    # 1. Hangi karelere ihtiyacımız var? (Label dosyalarından öğreniyoruz)
    # Dosya formatı: frame_000123.txt -> 123
    needed_frames = []
    txt_files = glob.glob(os.path.join(LABELS_DIR, "*.txt"))
    
    print(f"Toplam {len(txt_files)} etiket dosyası bulundu.")
    
    for txt_file in txt_files:
        filename = os.path.basename(txt_file)
        try:
            # "frame_" ve ".txt" kısımlarını atıp sayıyı alıyoruz
            frame_num_str = filename.replace("frame_", "").replace(".txt", "")
            frame_num = int(frame_num_str)
            needed_frames.append(frame_num)
        except ValueError:
            print(f"Uyarı: {filename} isminden kare numarası çıkarılamadı.")

    # Kare numaralarını sırala (videoyu ileri sarmak daha hızlıdır)
    needed_frames.sort()
    
    if not needed_frames:
        print("Çıkarılacak kare bulunamadı.")
        return

    print(f"Video işleniyor... Toplam {len(needed_frames)} kare çıkarılacak.")

    # 2. Videoyu aç ve ilgili kareleri kaydet
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    current_frame = 0
    saved_count = 0
    
    # En son hangi kareye ihtiyacımız var?
    last_needed_frame = needed_frames[-1]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Eğer bu kare listemizde varsa kaydet
        if current_frame in needed_frames:
            # Dosya adını label ile aynı formatta yap: frame_000123.jpg
            out_name = f"frame_{current_frame:06d}.jpg"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            cv2.imwrite(out_path, frame)
            saved_count += 1
            
            if saved_count % 10 == 0:
                print(f"Kaydedildi: {saved_count}/{len(needed_frames)}")

        current_frame += 1
        
        # İhtiyacımız olan son kareyi geçtiksek döngüyü bitir (boşa okuma)
        if current_frame > last_needed_frame:
            break

    cap.release()
    print(f"\nİşlem tamam! {saved_count} temiz kare '{OUTPUT_DIR}' klasörüne kaydedildi.")

if __name__ == "__main__":
    extract_frames()