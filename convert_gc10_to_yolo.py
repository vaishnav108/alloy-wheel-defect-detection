import os
import shutil
from sklearn.model_selection import train_test_split

dataset_path = "dataset"
output_path = "yolo_dataset"

train_img = os.path.join(output_path, "images/train")
val_img = os.path.join(output_path, "images/val")
train_lbl = os.path.join(output_path, "labels/train")
val_lbl = os.path.join(output_path, "labels/val")

os.makedirs(train_img, exist_ok=True)
os.makedirs(val_img, exist_ok=True)
os.makedirs(train_lbl, exist_ok=True)
os.makedirs(val_lbl, exist_ok=True)

all_images = []

# folders 1–10
for class_folder in os.listdir(dataset_path):

    class_path = os.path.join(dataset_path, class_folder)

    if not os.path.isdir(class_path):
        continue

    class_id = int(class_folder) - 1

    for img in os.listdir(class_path):

        if img.endswith(".jpg"):

            img_path = os.path.join(class_path, img)
            all_images.append((img_path, class_id))


train, val = train_test_split(all_images, test_size=0.2, random_state=42)


def process(data, img_out, lbl_out):

    for img_path, class_id in data:

        img_name = os.path.basename(img_path)

        shutil.copy(img_path, os.path.join(img_out, img_name))

        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(lbl_out, label_name)

        # full image bounding box
        with open(label_path, "w") as f:
            f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")


process(train, train_img, train_lbl)
process(val, val_img, val_lbl)

print("GC10 dataset converted to YOLO format successfully")