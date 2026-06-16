# Futbolcu Isı Haritası

Bu proje, YOLO ve OpenCV kullanılarak futbol maç videosu üzerinde futbolcu tespiti yapılmasını ve oyuncuların saha üzerindeki hareket yoğunluklarının ısı haritası ile görselleştirilmesini amaçlayan bir görüntü işleme bitirme projesidir.

## Proje Özeti

Projede üstten çekilmiş futbol maçı videosu üzerinde futbolcular tespit edilmektedir. Tespit edilen futbolcuların saha üzerindeki konumları kullanılarak iki farklı çıktı üretilmektedir:

* Tüm futbolcular için genel ısı haritası
* Kullanıcı tarafından seçilen tek bir futbolcu için özel ısı haritası

Yanlış tespitleri azaltmak için saha alanı ROI yöntemiyle sınırlandırılmıştır. Isı haritası oluşturulurken futbolcuların kutu merkezi yerine ayak noktası dikkate alınmıştır.

## Kullanılan Teknolojiler

* Python
* OpenCV
* NumPy
* Ultralytics YOLO
* YOLO Tracking
* Gaussian Blur
* Heatmap Visualization

## Proje Yapısı

```txt
futbolcu-isi-haritasi
│
├── data
│   ├── data.yaml
│   └── field_roi.txt
│
├── src
│   ├── test_model.py
│   ├── generate_heatmap.py
│   ├── idgenerate_heatmap.py
│   ├── train_yolo.py
│   ├── split_dataset.py
│   ├── auto_label_sam.py
│   ├── extract_clean_frames.py
│   └── visualize_labels.py
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Ana Dosyalar

### `src/test_model.py`

Eğitilmiş YOLO modeli ile futbolcuları video üzerinde tespit eder ve tespit edilen futbolcuların üzerine kutu çizer.

Çıktı:

```txt
runs/detect/predict_test_sonuc_refined/output.mp4
```

### `src/generate_heatmap.py`

Videodaki tüm futbolcuların konumlarını kullanarak genel futbolcu ısı haritası oluşturur.

Çıktı:

```txt
runs/detect/heatmap/heatmap_output.png
```

### `src/idgenerate_heatmap.py`

Kullanıcının fareyle seçtiği futbolcuyu takip ederek yalnızca seçilen oyuncuya ait özel ısı haritası oluşturur.

Çıktı:

```txt
runs/detect/heatmap/id_heatmap_output.png
```

## Kurulum

Gerekli kütüphaneleri yüklemek için:

```bash
pip install -r requirements.txt
```

## Çalıştırma

Futbolcu tespit videosu oluşturmak için:

```bash
python src/test_model.py
```

Genel futbolcu ısı haritası oluşturmak için:

```bash
python src/generate_heatmap.py
```

Seçilen oyuncuya ait ısı haritası oluşturmak için:

```bash
python src/idgenerate_heatmap.py
```

## Önemli Not

Video dosyaları, veri seti klasörleri, eğitim çıktıları ve model ağırlık dosyaları boyut nedeniyle GitHub reposuna eklenmemiştir.

Projeyi çalıştırmak için gerekli dosyalar aşağıdaki konumlara eklenmelidir:

```txt
data/mac1.mp4
runs/detect/train6/weights/best.pt
```

## Proje Çıktıları

* Futbolcu tespit videosu
* Tüm futbolcular için genel ısı haritası
* Kullanıcı tarafından seçilen futbolcu için özel ısı haritası

## Geliştirici

Ahmet Hakan PUSA
