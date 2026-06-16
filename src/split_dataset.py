import os
import shutil
import random
from pathlib import Path

# Ayarlar
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "clean_images"
LABELS_DIR = DATA_DIR / "labels"
DATASET_DIR = DATA_DIR / "dataset"
TRAIN_RATIO = 0.8  # %80 Eğitim, %20 Doğrulama

def split_dataset():
    if not IMAGES_DIR.exists() or not LABELS_DIR.exists():
        print("Hata: Kaynak klasörler bulunamadı.")
        print(f"Kontrol edilen resim yolu: {IMAGES_DIR}")
        print(f"Kontrol edilen etiket yolu: {LABELS_DIR}")
        return

    # Klasörleri oluştur (Varsa temizle ve yeniden oluştur)
    if DATASET_DIR.exists():
        print(f"Mevcut dataset klasörü temizleniyor: {DATASET_DIR}")
        shutil.rmtree(DATASET_DIR)
        
    for split in ["train", "val"]:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Tüm etiket dosyalarını al
    label_files = [f for f in os.listdir(LABELS_DIR) if f.endswith(".txt")]
    
    if not label_files:
        print("Hata: Hiç etiket (.txt) dosyası bulunamadı!")
        return

    # Karıştır
    random.seed(42)
    random.shuffle(label_files)
    
    train_count = int(len(label_files) * TRAIN_RATIO)
    train_files = label_files[:train_count]
    val_files = label_files[train_count:]
    
    print(f"Toplam dosya: {len(label_files)}")
    print(f"Eğitim (Train): {len(train_files)}")
    print(f"Doğrulama (Val): {len(val_files)}")
    
    def copy_files(files, split):
        count = 0
        for label_file in files:
            # Kaynak yolları
            src_label = LABELS_DIR / label_file
            base_name = os.path.splitext(label_file)[0]
            
            # İlgili resmi bul
            image_file = None
            for ext in [".jpg", ".jpeg", ".png"]:
                if (IMAGES_DIR / (base_name + ext)).exists():
                    image_file = base_name + ext
                    break
            
            if not image_file:
                print(f"Uyarı: {label_file} için resim bulunamadı. Atlanıyor.")
                continue
                
            src_image = IMAGES_DIR / image_file
            
            # Hedef yolları
            dst_label = DATASET_DIR / "labels" / split / label_file
            dst_image = DATASET_DIR / "images" / split / image_file
            
            # Kopyala
            shutil.copy2(src_label, dst_label)
            shutil.copy2(src_image, dst_image)
            count += 1
        return count

    print("Eğitim dosyaları kopyalanıyor...")
    t_count = copy_files(train_files, "train")
    
    print("Doğrulama dosyaları kopyalanıyor...")
    v_count = copy_files(val_files, "val")
    
    print(f"Tamamlandı! Toplam {t_count + v_count} çift dosya şurada hazırlandı: {DATASET_DIR.absolute()}")

    # data.yaml oluştur
    # Not: YOLO mutlak yolları (absolute paths) sever.
    yaml_content = f"""path: {DATASET_DIR.absolute().as_posix()}
train: images/train
val: images/val

names:
  0: player
"""
    yaml_path = DATA_DIR / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"Konfigürasyon dosyası oluşturuldu: {yaml_path}")

if __name__ == "__main__":
    split_dataset()