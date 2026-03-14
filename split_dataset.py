import os
import random
import shutil

# ==============================
# DATASET PATHS
# ==============================

binary_dataset = r"D:\breast_cancer_project\Dataset\classificacao_binaria"
multi_dataset = r"D:\breast_cancer_project\Dataset\classificacao_multiclasse"

binary_output = r"D:\breast_cancer_project\Dataset\binary_split"
multi_output = r"D:\breast_cancer_project\Dataset\multiclass_split"

magnifications = ["40X", "100X", "200X", "400X"]

# Binary classes
binary_classes = ["benign", "malignant"]


# ==============================
# SPLIT FUNCTION
# ==============================

def split_images(source_folder, train_folder, val_folder, test_folder):

    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)
    os.makedirs(test_folder, exist_ok=True)

    images = os.listdir(source_folder)

    random.shuffle(images)

    total = len(images)

    train_size = int(0.7 * total)
    val_size = int(0.15 * total)

    train_images = images[:train_size]
    val_images = images[train_size:train_size + val_size]
    test_images = images[train_size + val_size:]

    for img in train_images:
        shutil.copy(os.path.join(source_folder, img), os.path.join(train_folder, img))

    for img in val_images:
        shutil.copy(os.path.join(source_folder, img), os.path.join(val_folder, img))

    for img in test_images:
        shutil.copy(os.path.join(source_folder, img), os.path.join(test_folder, img))


# ==============================
# SPLIT BINARY DATASET
# ==============================

print("Splitting Binary Dataset...")

for mag in magnifications:
    for cls in binary_classes:

        source = os.path.join(binary_dataset, mag, cls)

        if not os.path.exists(source):
            print("Skipping:", source)
            continue

        train_dest = os.path.join(binary_output, "train", cls)
        val_dest = os.path.join(binary_output, "val", cls)
        test_dest = os.path.join(binary_output, "test", cls)

        split_images(source, train_dest, val_dest, test_dest)

print("Binary Dataset Split Completed")


# ==============================
# SPLIT MULTICLASS DATASET
# ==============================

print("Splitting Multiclass Dataset...")

# Auto detect class folders
sample_path = os.path.join(multi_dataset, "40X")
multi_classes = os.listdir(sample_path)

print("Detected Classes:", multi_classes)

for mag in magnifications:
    for cls in multi_classes:

        source = os.path.join(multi_dataset, mag, cls)

        if not os.path.exists(source):
            print("Skipping:", source)
            continue

        train_dest = os.path.join(multi_output, "train", cls)
        val_dest = os.path.join(multi_output, "val", cls)
        test_dest = os.path.join(multi_output, "test", cls)

        split_images(source, train_dest, val_dest, test_dest)

print("Multiclass Dataset Split Completed")


print("ALL DATASETS SPLIT SUCCESSFULLY")