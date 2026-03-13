import torch
from ultralytics import YOLO


def main():

    # check GPU
    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(0))
        device = 0
    else:
        print("Using CPU")
        device = "cpu"

    # load pretrained YOLOv8 model
    model = YOLO("yolov8n.pt")

    # train model
    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=device,
        workers=8
    )

    # validation
    model.val()

    print("Training finished")


if __name__ == "__main__":
    main()