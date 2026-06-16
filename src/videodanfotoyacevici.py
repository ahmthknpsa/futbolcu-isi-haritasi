import cv2
import os
import random

def extract_frames(video_path, output_folder, num_frames=250):
    """
    Videodan rastgele/farklı zamanlarda kareler alır ve kaydeder.
    """
    if not os.path.exists(video_path):
        print(f"HATA: Video bulunamadı: {video_path}")
        return

    # Klasör yoksa oluştur
    os.makedirs(output_folder, exist_ok=True)
    
    # Mevcut dosyaları temizle (isteğe bağlı, karışmasın diye)
    for f in os.listdir(output_folder):
        os.remove(os.path.join(output_folder, f))

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Video: {video_path}")
    print(f"Toplam Kare Sayısı: {total_frames}")
    
    if total_frames < num_frames:
        print("Uyarı: Video kare sayısı istenen sayıdan az. Tüm kareler alınacak.")
        frame_indices = list(range(total_frames))
    else:
        # Kareleri videonun geneline yaymak için
        # Rastgele ama sıralı ve birbirinden uzak kareler seçelim
        # 1. Yöntem: Eşit aralıklarla al (daha mantıklı)
        step = total_frames // num_frames
        frame_indices = [i * step for i in range(num_frames)]
        
        # Hafif rastgelelik ekle ki hep aynı saniyeye denk gelmesin
        frame_indices = [min(idx + random.randint(0, step // 2), total_frames - 1) for idx in frame_indices]

    saved_count = 0
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = cap.read()
        if success:
            output_path = os.path.join(output_folder, f"frame_{idx:06d}.jpg")
            cv2.imwrite(output_path, frame)
            saved_count += 1
            print(f"Kaydedildi: {output_path}")
        else:
            print(f"Okuma hatası: Kare {idx}")

    cap.release()
    print(f"\nİşlem tamam. Toplam {saved_count} kare '{output_folder}' klasörüne kaydedildi.")

if __name__ == "__main__":
    # Video dosyasının yolu (Buraya kendi videonuzun adını yazın)
    # Varsayılan olarak data/mac.mp4 kullanıyoruz.
    VIDEO_FILE = os.path.join("data", "mac.mp4")
    
    # Çıktı klasörü (ayrı, temiz bir klasör)
    OUTPUT_FOLDER = os.path.join("data", "raw_frames")
    
    extract_frames(VIDEO_FILE, OUTPUT_FOLDER, num_frames=250)