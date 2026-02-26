import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import AveragePooling2D, Flatten, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

INIT_LR = 1e-4
EPOCHS = 15
BS = 32

train_dir = "dataset"

# 🔥 Strong Augmentation (helps with glasses, lighting, angles)
aug = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    zoom_range=0.25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.2
)

train_data = aug.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=BS,
    class_mode="binary",
    subset="training"
)

val_data = aug.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=BS,
    class_mode="binary",
    subset="validation"
)

# 🔥 Load MobileNetV2 base model
baseModel = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# 🔥 Freeze most layers but allow last 20 to train (better feature learning)
for layer in baseModel.layers[:-20]:
    layer.trainable = False

# Build custom head
headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten()(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(1, activation="sigmoid")(headModel)

model = Model(inputs=baseModel.input, outputs=headModel)

opt = Adam(learning_rate=INIT_LR)

model.compile(
    loss="binary_crossentropy",
    optimizer=opt,
    metrics=["accuracy"]
)

# 🔥 Train
H = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# Save model
os.makedirs("model", exist_ok=True)
model.save("model/mask_detector.keras")

print("✅ Training Complete & Model Saved!")