import cv2
from ultralytics import YOLO
import os

def process_video(video_path, model_path='yolo11m.pt'):
    # Model yükleme (yolo11m - medium model daha iyi tespit yapar)
    print(f"Model yükleniyor: {model_path}")
    model = YOLO(model_path)

    # Video dosyasını kontrol et
    if not os.path.exists(video_path):
        print(f"HATA: Video dosyası bulunamadı: {video_path}")
        return

    # Video kaynağını aç
    cap = cv2.VideoCapture(video_path)
    
    # Video bilgilerini al
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Çıktı videosu için hazırlık
    output_path = os.path.join('output', 'processed_video.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print("İşlem başlıyor... Çıkmak için 'q' tuşuna basınız.")

    frame_count = 0
    while cap.isOpened():
        success, frame = cap.read()
        
        if success:
            frame_count += 1
            # YOLO ile takip (tracking) işlemi
            # persist=True: Takip için gerekli
            # conf=0.25: Güven eşiği (düşürdük ki daha hassas olsun)
            # classes=[0]: Sadece 'person' (insan) sınıfını tespit et
            results = model.track(frame, persist=True, verbose=False, conf=0.25, classes=[0])

            # Tespit sayısını yazdır (Debug için)
            if frame_count % 30 == 0: # Her 30 karede bir bilgi ver
                num_persons = len(results[0].boxes)
                print(f"Kare {frame_count}: {num_persons} futbolcu tespit edildi.")

            # Sonuçları görselleştir
            annotated_frame = results[0].plot()

            # İşlenmiş kareyi kaydet
            out.write(annotated_frame)

            # Ekranda göster
            cv2.imshow("Futbolcu Takip Sistemi", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            break

    # Kaynakları serbest bırak
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"İşlem tamamlandı. Video kaydedildi: {output_path}")

if __name__ == "__main__":
    # Kullanılacak video dosyası (Buraya kendi dosya adınızı yazın)
    video_file = os.path.join("data", "videos", "mac.mp4")
    
    # Videonun var olup olmadığını kontrol et, yoksa uyarı ver
    if not os.path.exists(video_file):
        print("!!! DİKKAT !!!")
        print(f"Lütfen '{video_file}' yoluna bir futbol maçı videosu koyunuz.")
        # Örnek olarak test etmek isterseniz burayı değiştirebilirsiniz.
    else:
        process_video(video_file)