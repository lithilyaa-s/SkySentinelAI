from pathlib import Path
from PIL import Image
import random

# ======================================================
# Dataset Paths
# ======================================================

DATASET_PATH = Path("data/classification_dataset")

TRAIN_PATH = DATASET_PATH / "train"
VALID_PATH = DATASET_PATH / "valid"
TEST_PATH = DATASET_PATH / "test"


# ======================================================
# Count Images
# ======================================================

def count_images(folder):

    bird = list((folder / "bird").glob("*"))
    drone = list((folder / "drone").glob("*"))

    return bird, drone


train_bird, train_drone = count_images(TRAIN_PATH)
valid_bird, valid_drone = count_images(VALID_PATH)
test_bird, test_drone = count_images(TEST_PATH)

print("\n========== DATASET SUMMARY ==========\n")

print(f"Training Bird Images : {len(train_bird)}")
print(f"Training Drone Images: {len(train_drone)}\n")

print(f"Validation Bird Images : {len(valid_bird)}")
print(f"Validation Drone Images: {len(valid_drone)}\n")

print(f"Testing Bird Images : {len(test_bird)}")
print(f"Testing Drone Images: {len(test_drone)}")


# ======================================================
# Check Image Size
# ======================================================

sample = random.choice(train_bird)

img = Image.open(sample)

print("\nSample Image")

print("Filename :", sample.name)
print("Size     :", img.size)
print("Mode     :", img.mode)

print("\n===================================")