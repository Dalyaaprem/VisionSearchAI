
import numpy as np
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array

# 1. Load saved image features
print("Loading saved image features...")

data = np.load("image_features.npz")

features = data["features"]
image_paths = data["image_paths"]

print("Features loaded:", features.shape)
print("Images available:", len(image_paths))

# 2. Load MobileNetV2
print("\nLoading MobileNetV2...")

model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

print("Model loaded successfully!")

# 3. Select a test image
query_image_path = Path(str(image_paths[0]))

print("\nTest image:", query_image_path)

# 4. Extract features from the test image
image = load_img(
    query_image_path,
    target_size=(224, 224)
)

image_array = img_to_array(image)
image_array = preprocess_input(image_array)
image_array = np.expand_dims(image_array, axis=0)

query_features = model.predict(
    image_array,
    verbose=0
)

# 5. Calculate cosine similarity
print("\nCalculating cosine similarity...")

similarities = cosine_similarity(
    query_features,
    features
)[0]

# Exclude the query image itself
query_resolved = query_image_path.resolve()

for i, path in enumerate(image_paths):
    if Path(str(path)).resolve() == query_resolved:
        similarities[i] = -1

# 6. Find the top 5 similar images
top_indices = np.argsort(similarities)[::-1][:5]

print("\n" + "=" * 45)
print("TOP 5 SIMILAR IMAGES")
print("=" * 45)

for rank, index in enumerate(top_indices, start=1):

    print(f"\nRank: {rank}")
    print("Image:", image_paths[index])
    print("Similarity:", round(float(similarities[index]), 4))

print("\nSimilarity search completed successfully!")
