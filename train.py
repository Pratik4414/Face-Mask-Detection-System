from pathlib import Path

from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import AveragePooling2D, Dense, Dropout, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = Path(__file__).resolve().parent
INIT_LR = 1e-4
EPOCHS = 15
BS = 32
SEED = 42

train_dir = BASE_DIR / "dataset"

# Data augmentation for training split only
train_aug = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    zoom_range=0.25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.2,
)

# Clean preprocessing (no augmentation) for validation split
val_aug = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
)

train_data = train_aug.flow_from_directory(
    str(train_dir),
    target_size=(224, 224),
    batch_size=BS,
    class_mode="binary",
    subset="training",
    seed=SEED,
)

val_data = val_aug.flow_from_directory(
    str(train_dir),
    target_size=(224, 224),
    batch_size=BS,
    class_mode="binary",
    subset="validation",
    shuffle=False,
    seed=SEED,
)

# Load MobileNetV2 base model
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3),
)

# Freeze most layers; fine-tune the last 20 layers
for layer in base_model.layers[:-20]:
    layer.trainable = False

head_model = base_model.output
head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
head_model = Flatten()(head_model)
head_model = Dense(128, activation="relu")(head_model)
head_model = Dropout(0.5)(head_model)
head_model = Dense(1, activation="sigmoid")(head_model)

model = Model(inputs=base_model.input, outputs=head_model)
opt = Adam(learning_rate=INIT_LR)

model.compile(
    loss="binary_crossentropy",
    optimizer=opt,
    metrics=["accuracy"],
)

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
)

final_val_acc = history.history.get("val_accuracy", [None])[-1]
if final_val_acc is not None:
    print(f"Final validation accuracy: {final_val_acc:.4f}")

model_dir = BASE_DIR / "model"
model_dir.mkdir(parents=True, exist_ok=True)
model.save(str(model_dir / "mask_detector.keras"))

print("Training complete & model saved!")
