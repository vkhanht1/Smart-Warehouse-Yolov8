from ultralytics import YOLO


def main():
  model = YOLO("yolov8n.pt")
  results = model.train(
      data="warehouse_dataset/data.yaml",
      epochs=70,
      imgsz=640,
      batch=8,
      val=True,
      name="warehouse_custom_model_v2",
  )


if __name__ == "__main__":
  main()