
from pathlib import Path

# Dataset location
dataset_root = Path("dataset/images")

# Find the actual category folder
category_folders = list(
    dataset_root.rglob("101_ObjectCategories")
)

if not category_folders:
    print("ERROR: Dataset folder not found!")
    print("Please check your dataset location.")

else:
    dataset_path = category_folders[0]

    print("DATASET FOUND SUCCESSFULLY!")
    print("-" * 40)

    total_images = 0
    total_categories = 0

    image_extensions = {".jpg", ".jpeg", ".png"}

    for category in sorted(dataset_path.iterdir()):

        if category.is_dir():

            images = [
                file for file in category.iterdir()
                if file.suffix.lower() in image_extensions
            ]

            if images:
                total_categories += 1
                total_images += len(images)

                print(
                    f"{category.name}: {len(images)} images"
                )

    print("-" * 40)
    print("Total categories:", total_categories)
    print("Total images:", total_images)
    print("Dataset inspection completed!")
