"""
Master Trash 2026 - train_model.py

Treinamento otimizado para Raspberry Pi 5
TensorFlow 2.21 / Keras 3
"""

from pathlib import Path
import tensorflow as tf
import keras
import matplotlib.pyplot as plt

IMAGE_SIZE=(224,224)
BATCH_SIZE=8
INITIAL_EPOCHS=10
FINE_TUNE_EPOCHS=10
INITIAL_LR=1e-4
FINE_TUNE_LR=1e-5
SEED=42

CLASSES=["metal","organic","paper","plastic"]

ROOT=Path(__file__).resolve().parent.parent
TRAIN_DIR=ROOT/"dataset"/"train"
VAL_DIR=ROOT/"dataset"/"val"
MODEL_DIR=ROOT/"models"
MODEL_DIR.mkdir(exist_ok=True)
PLOTS_DIR=ROOT/"plots"
PLOTS_DIR.mkdir(exist_ok=True)

KERAS_MODEL=MODEL_DIR/"model.keras"
SAVED_MODEL=MODEL_DIR/"saved_model"

AUTOTUNE=tf.data.AUTOTUNE

try:
    import tensorboard  # noqa
    TB=True
except Exception:
    TB=False

def augmentation():
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.15),
        keras.layers.RandomZoom(0.15),
        keras.layers.RandomTranslation(0.1,0.1),
        keras.layers.RandomContrast(0.15)
    ])

def load_dataset(path,shuffle):
    ds=keras.utils.image_dataset_from_directory(
        path,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASSES,
        shuffle=shuffle,
        seed=SEED,
    )
    return ds.prefetch(AUTOTUNE)

def build_model():
    base=keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(224,224,3)
    )
    base.trainable=False

    inp=keras.Input(shape=(224,224,3))
    x=augmentation()(inp)
    x=keras.applications.mobilenet_v2.preprocess_input(x)
    x=base(x,training=False)
    x=keras.layers.GlobalAveragePooling2D()(x)
    x=keras.layers.Dropout(0.3)(x)
    out=keras.layers.Dense(len(CLASSES),activation="softmax",dtype="float32")(x)

    return keras.Model(inp,out),base

def build_callbacks():
    cb=[
        keras.callbacks.ModelCheckpoint(
            KERAS_MODEL,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            verbose=1
        )
    ]
    if TB:
        cb.append(
            keras.callbacks.TensorBoard(log_dir=str(ROOT/"logs"))
        )
    return cb

def save_plots(hist):
    plt.figure(figsize=(8,5))
    plt.plot(hist["accuracy"],label="train")
    plt.plot(hist["val_accuracy"],label="val")
    plt.legend()
    plt.title("Accuracy")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR/"accuracy.png")
    plt.close()

    plt.figure(figsize=(8,5))
    plt.plot(hist["loss"],label="train")
    plt.plot(hist["val_loss"],label="val")
    plt.legend()
    plt.title("Loss")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR/"loss.png")
    plt.close()

def merge_history(h1,h2):
    d={}
    for k in h1.history:
        d[k]=h1.history[k]+h2.history[k]
    return d

def main():
    print("=== MASTER TRASH TRAINING ===")
    train=load_dataset(TRAIN_DIR,True)
    val=load_dataset(VAL_DIR,False)

    model,base=build_model()

    model.compile(
        optimizer=keras.optimizers.Adam(INITIAL_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    h1=model.fit(
        train,
        validation_data=val,
        epochs=INITIAL_EPOCHS,
        callbacks=build_callbacks()
    )

    print("Iniciando Fine Tuning...")

    base.trainable=True
    for l in base.layers[:-40]:
        l.trainable=False

    model.compile(
        optimizer=keras.optimizers.Adam(FINE_TUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    h2=model.fit(
        train,
        validation_data=val,
        initial_epoch=INITIAL_EPOCHS,
        epochs=INITIAL_EPOCHS+FINE_TUNE_EPOCHS,
        callbacks=build_callbacks()
    )

    model.save(KERAS_MODEL)
    model.export(str(SAVED_MODEL))

    save_plots(merge_history(h1,h2))

    print("Treinamento concluído.")
    print(KERAS_MODEL)

if __name__=="__main__":
    main()