from ultralytics import YOLO

def train():
    # Load a model
    model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

    # Train the model
    print("Eğitim başlıyor...")
    results = model.train(data="data/data.yaml", epochs=100, imgsz=640)
    print("Eğitim tamamlandı!")

if __name__ == "__main__":
    train()