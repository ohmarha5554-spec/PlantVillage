import kagglehub

# Download latest version
path = kagglehub.dataset_download("emmarex/plantdisease")

print("Path to dataset files:", path)

import os

print(os.listdir(path))

for root, dirs, files in os.walk(path):
    print("Folder:", root)
    print("Number of subfolders:", len(dirs))
    print("Number of files:", len(files))
    print("-" * 40)

    # Show only the first few levels
    if root.count(os.sep) - path.count(os.sep) >= 2:
        dirs[:] = []

import os
import pandas as pd

data_dir = "/kaggle/input/plantdisease/PlantVillage"

print("Dataset folder exists:", os.path.exists(data_dir))

class_names = []
image_counts = []

for class_name in os.listdir(data_dir):
    class_path = os.path.join(data_dir, class_name)

    if os.path.isdir(class_path):
        images = [
            file for file in os.listdir(class_path)
            if file.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        class_names.append(class_name)
        image_counts.append(len(images))

df = pd.DataFrame({
    "Class": class_names,
    "Number of Images": image_counts
})

df = df.sort_values("Number of Images", ascending=False)

print("Number of classes:", len(df))
print("Total images:", df["Number of Images"].sum())

df

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 7))

plt.barh(
    df["Class"],
    df["Number of Images"]
)

plt.xlabel("Number of Images")
plt.ylabel("Class")
plt.title("PlantVillage - Class Distribution")

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("Largest class:")
print(df.loc[df["Number of Images"].idxmax()])

print("\nSmallest class:")
print(df.loc[df["Number of Images"].idxmin()])

import os
import random
from PIL import Image
import matplotlib.pyplot as plt

data_dir = "/kaggle/input/plantdisease/PlantVillage"

class_folders = sorted([
    folder for folder in os.listdir(data_dir)
    if os.path.isdir(os.path.join(data_dir, folder))
])

plt.figure(figsize=(15, 12))

for i, class_name in enumerate(class_folders):
    class_path = os.path.join(data_dir, class_name)

    images = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if len(images) == 0:
        continue

    image_name = random.choice(images)
    image_path = os.path.join(class_path, image_name)

    image = Image.open(image_path).convert("RGB")

    plt.subplot(3, 5, i + 1)
    plt.imshow(image)
    plt.title(class_name, fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.show()

from collections import Counter

corrupted_classes = Counter()

for image_path in corrupted_images:
    class_name = os.path.basename(
        os.path.dirname(image_path)
    )

    corrupted_classes[class_name] += 1

print("Corrupted images per class:")

for class_name, count in corrupted_classes.items():
    print(class_name, ":", count)

import hashlib
from collections import defaultdict

image_hashes = defaultdict(list)

for class_name in os.listdir(data_dir):
    class_path = os.path.join(data_dir, class_name)

    if not os.path.isdir(class_path):
        continue

    for image_name in os.listdir(class_path):
        image_path = os.path.join(class_path, image_name)

        if not image_name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        with open(image_path, "rb") as image_file:
            image_hash = hashlib.md5(
                image_file.read()
            ).hexdigest()

        image_hashes[image_hash].append(image_path)

duplicates = {
    image_hash: paths
    for image_hash, paths in image_hashes.items()
    if len(paths) > 1
}

print("Duplicate groups:", len(duplicates))
print(
    "Images involved in duplicates:",
    sum(len(paths) for paths in duplicates.values())
)

for group_num, (image_hash, paths) in enumerate(
    duplicates.items(), start=1
):
    print(f"\nDuplicate Group {group_num}")

    for image_path in paths:
        class_name = os.path.basename(
            os.path.dirname(image_path)
        )

        print("Class:", class_name)
        print("Path:", image_path)

same_class_groups = 0
cross_class_groups = 0

for image_hash, paths in duplicates.items():

    classes = set(
        os.path.basename(os.path.dirname(p))
        for p in paths
    )

    if len(classes) == 1:
        same_class_groups += 1
    else:
        cross_class_groups += 1

print("Total duplicate groups:", len(duplicates))
print("Duplicates within same class:", same_class_groups)
print("Duplicates across different classes:", cross_class_groups)

duplicate_paths_to_skip = set()

for image_hash, paths in duplicates.items():

    # Keep the first image and skip the remaining copies
    for duplicate_path in paths[1:]:
        duplicate_paths_to_skip.add(duplicate_path)

print("Images to skip:", len(duplicate_paths_to_skip))

image_paths = []
labels = []

class_names = sorted([
    folder for folder in os.listdir(data_dir)
    if os.path.isdir(os.path.join(data_dir, folder))
])

label_to_id = {
    class_name: label_id
    for label_id, class_name in enumerate(class_names)
}

for class_name in class_names:
    class_path = os.path.join(data_dir, class_name)

    for image_name in os.listdir(class_path):
        image_path = os.path.join(class_path, image_name)

        if not image_name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        # Skip corrupted images
        if image_path in corrupted_images:
            continue

        # Skip extra duplicate copies
        if image_path in duplicate_paths_to_skip:
            continue

        image_paths.append(image_path)
        labels.append(class_name)

df_final = pd.DataFrame({
    "image_path": image_paths,
    "label": labels
})

df_final["label_id"] = df_final["label"].map(label_to_id)

print("Final number of images:", len(df_final))
print("Number of classes:", df_final["label"].nunique())

df_final.head()

from sklearn.model_selection import train_test_split

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df_final,
    test_size=0.30,
    random_state=42,
    stratify=df_final["label"]
)

# Second split: 15% validation, 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("Training class distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nValidation class distribution:")
print(val_df["label"].value_counts().sort_index())

print("\nTesting class distribution:")
print(test_df["label"].value_counts().sort_index())

train_paths = set(train_df["image_path"])
val_paths = set(val_df["image_path"])
test_paths = set(test_df["image_path"])

print("Train and Validation overlap:", len(train_paths & val_paths))
print("Train and Test overlap:", len(train_paths & test_paths))
print("Validation and Test overlap:", len(val_paths & test_paths))

import tensorflow as tf
import numpy as np

IMG_SIZE = 224
BATCH_SIZE = 32

def preprocess_image(image_path, label):
    # Read image file
    image = tf.io.read_file(image_path)

    # Decode image as RGB
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    # Resize image
    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    # Scale pixel values from 0-255 to 0-1
    image = image / 255.0

    return image, label

def create_dataset(dataframe, training=False):

    paths = dataframe["image_path"].values
    labels = dataframe["label_id"].values.astype("int32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=42
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

print("Datasets created successfully!")

images, labels = next(iter(train_ds))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Minimum pixel value:", tf.reduce_min(images).numpy())
print("Maximum pixel value:", tf.reduce_max(images).numpy())

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

classes = np.unique(train_df["label_id"])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["label_id"]
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

print(class_weights)

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(
        factor=0.08
    ),

    tf.keras.layers.RandomZoom(
        height_factor=0.10,
        width_factor=0.10
    )
])

print("Data augmentation pipeline created!")

import matplotlib.pyplot as plt

images, labels = next(iter(train_ds))

original_image = images[0]

augmented_image = data_augmentation(
    tf.expand_dims(original_image, axis=0),
    training=True
)[0]

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(original_image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(augmented_image)
plt.title("Augmented Image")
plt.axis("off")

plt.show()

import os

output_dir = "/kaggle/working/data"

os.makedirs(output_dir, exist_ok=True)

train_df.to_csv(
    os.path.join(output_dir, "train.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(output_dir, "validation.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(output_dir, "test.csv"),
    index=False
)

print("Split files saved successfully!")

# Check dataset sizes
print("Train batches:", tf.data.experimental.cardinality(train_ds).numpy())
print("Validation batches:", tf.data.experimental.cardinality(val_ds).numpy())
print("Test batches:", tf.data.experimental.cardinality(test_ds).numpy())

# Check one batch
images, labels = next(iter(train_ds))

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Pixel range:", tf.reduce_min(images).numpy(),
      "to", tf.reduce_max(images).numpy())

%%writefile /kaggle/working/data.py

import os
import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


def build_dataframe(data_dir, corrupted_images=None,
                   duplicate_paths_to_skip=None):

    corrupted_images = set(corrupted_images or [])
    duplicate_paths_to_skip = set(
        duplicate_paths_to_skip or []
    )

    image_paths = []
    labels = []

    class_names = sorted([
        folder for folder in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, folder))
    ])

    label_to_id = {
        name: index
        for index, name in enumerate(class_names)
    }

    for class_name in class_names:

        class_path = os.path.join(data_dir, class_name)

        for image_name in os.listdir(class_path):

            image_path = os.path.join(
                class_path, image_name
            )

            if not image_name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                continue

            if image_path in corrupted_images:
                continue

            if image_path in duplicate_paths_to_skip:
                continue

            image_paths.append(image_path)
            labels.append(class_name)

    dataframe = pd.DataFrame({
        "image_path": image_paths,
        "label": labels
    })

    dataframe["label_id"] = dataframe["label"].map(
        label_to_id
    )

    return dataframe, class_names, label_to_id


def split_dataframe(dataframe, random_state=42):

    train_df, temp_df = train_test_split(
        dataframe,
        test_size=0.30,
        random_state=random_state,
        stratify=dataframe["label"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_df["label"]
    )

    return train_df, val_df, test_df


def get_class_weights(train_df):

    classes = np.unique(train_df["label_id"])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label_id"]
    )

    return {
        int(class_id): float(weight)
        for class_id, weight in zip(classes, weights)
    }


def preprocess_image(image_path, label,
                    num_classes, img_size=224):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [img_size, img_size]
    )

    image = image / 255.0

    label = tf.one_hot(
        label,
        depth=num_classes
    )

    return image, label


def create_dataset(dataframe, num_classes,
                  img_size=224, batch_size=32,
                  training=False):

    paths = dataframe["image_path"].values
    labels = dataframe["label_id"].values.astype(
        "int32"
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=42
        )

    dataset = dataset.map(
        lambda path, label: preprocess_image(
            path, label, num_classes, img_size
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(batch_size)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


def create_augmentation():

    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10)
    ])

import os

print(os.path.exists("/kaggle/working/data.py"))

import sys

sys.path.insert(0, "/kaggle/working")

import data

print("data.py imported successfully!")

df_module, class_names_module, label_to_id_module = data.build_dataframe(
    data_dir,
    corrupted_images,
    duplicate_paths_to_skip
)

print("Images:", len(df_module))
print("Classes:", len(class_names_module))

df_module.head()

train_module, val_module, test_module = data.split_dataframe(
    df_module
)

print("Train:", len(train_module))
print("Validation:", len(val_module))
print("Test:", len(test_module))

train_paths = set(train_module["image_path"])
val_paths = set(val_module["image_path"])
test_paths = set(test_module["image_path"])

print("Train-Val:", len(train_paths & val_paths))
print("Train-Test:", len(train_paths & test_paths))
print("Val-Test:", len(val_paths & test_paths))

class_weights_module = data.get_class_weights(
    train_module
)

print(class_weights_module)

train_ds_module = data.create_dataset(
    train_module,
    num_classes=len(class_names_module),
    training=True
)

val_ds_module = data.create_dataset(
    val_module,
    num_classes=len(class_names_module)
)

test_ds_module = data.create_dataset(
    test_module,
    num_classes=len(class_names_module)
)

images, labels = next(iter(train_ds_module))

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
