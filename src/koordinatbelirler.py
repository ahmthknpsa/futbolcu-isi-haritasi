import os
import cv2

IMAGES_DIR = os.path.join("data", "annotated_frames")
OUTPUT_TXT = os.path.join("data", "field_roi.txt")

points = []  # tıkladığın noktalar (x, y)

def mouse_callback(event, x, y, flags, param):
    global points, img_display

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 2:
            points.append((x, y))
            cv2.circle(img_display, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(
                img_display,
                f"({x},{y})",
                (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )
            cv2.imshow("Saha Kose Secimi", img_display)

def main():
    global img_display

    if not os.path.exists(IMAGES_DIR):
        print(f"HATA: {IMAGES_DIR} klasoru bulunamadi.")
        return

    image_files = [
        f
        for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    if not image_files:
        print(f"HATA: {IMAGES_DIR} icinde hic resim yok.")
        return

    # İlk resmi al
    image_path = os.path.join(IMAGES_DIR, sorted(image_files)[0])
    print(f"Kullanilan ornek resim: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        print("Gorsel okunamadi.")
        return

    img_display = img.copy()

    # Pencereyi ayarla
    cv2.namedWindow("Saha Kose Secimi", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Saha Kose Secimi", 1280, 720)
    cv2.setMouseCallback("Saha Kose Secimi", mouse_callback)

    print("\n--- NASIL KULLANILIR ---")
    print("1. Farenin sol tusuyla sahanin SOL UST kosesine tikla.")
    print("2. Farenin sol tusuyla sahanin SAG ALT kosesine tikla.")
    print("3. Herhangi bir tusa basarak kaydet ve cik.")
    print("------------------------\n")

    while True:
        cv2.imshow("Saha Kose Secimi", img_display)
        key = cv2.waitKey(20) & 0xFF
        if key != 255: # Bir tuşa basıldıysa
            break

    cv2.destroyAllWindows()

    if len(points) < 2:
        print("UYARI: Yeterli nokta secilmedi (En az 2 nokta lazim). Islem iptal.")
        return

    (x1, y1), (x2, y2) = points[:2] # Sadece ilk 2 noktayı al
    left = min(x1, x2)
    top = min(y1, y2)
    right = max(x1, x2)
    bottom = max(y1, y2)

    print(f"\nSecilen Saha Alani (ROI):")
    print(f"Sol-Ust: ({left}, {top})")
    print(f"Sag-Alt: ({right}, {bottom})")

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write(f"{left} {top} {right} {bottom}\n")

    print(f"\nKoordinatlar basariyla kaydedildi: {OUTPUT_TXT}")
    print("Simdi 'convert_boxes_to_yolo.py' bu dosyayi okuyarak islem yapacak.")

if __name__ == "__main__":
    main()