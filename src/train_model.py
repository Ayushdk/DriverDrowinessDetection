from __future__ import annotations

from pathlib import Path

from sklearn.metrics import classification_report
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator


MODEL_PATH = Path("models/mobilenetv2_eye.keras")


def build_model() -> keras.Model:
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def get_data_generators(batch_size: int = 32):
    train_datagen = ImageDataGenerator(rescale=1.0 / 255, horizontal_flip=True, brightness_range=[0.8, 1.2], zoom_range=0.1)
    eval_datagen = ImageDataGenerator(rescale=1.0 / 255)
    train_gen = train_datagen.flow_from_directory("data/train", target_size=(224, 224), batch_size=batch_size, class_mode="binary")
    val_gen = eval_datagen.flow_from_directory("data/val", target_size=(224, 224), batch_size=batch_size, class_mode="binary")
    test_gen = eval_datagen.flow_from_directory("data/test", target_size=(224, 224), batch_size=batch_size, class_mode="binary", shuffle=False)
    return train_gen, val_gen, test_gen


def train(epochs_head: int = 10, epochs_finetune: int = 10) -> keras.callbacks.History:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_gen, val_gen, _ = get_data_generators()
    model = build_model()
    history = model.fit(train_gen, validation_data=val_gen, epochs=epochs_head)
    base = model.layers[1]
    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="binary_crossentropy", metrics=["accuracy"])
    history_ft = model.fit(train_gen, validation_data=val_gen, epochs=epochs_finetune)
    model.save(MODEL_PATH)
    _plot_history(history, history_ft)
    return history_ft


def evaluate(model_path: str | Path = MODEL_PATH) -> None:
    _, _, test_gen = get_data_generators()
    model = keras.models.load_model(model_path)
    loss, accuracy = model.evaluate(test_gen)
    preds = (model.predict(test_gen).reshape(-1) >= 0.5).astype(int)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(classification_report(test_gen.classes, preds, target_names=list(test_gen.class_indices.keys())))


def _plot_history(*histories: keras.callbacks.History) -> None:
    import matplotlib.pyplot as plt

    acc, val_acc, loss, val_loss = [], [], [], []
    for history in histories:
        acc.extend(history.history.get("accuracy", []))
        val_acc.extend(history.history.get("val_accuracy", []))
        loss.extend(history.history.get("loss", []))
        val_loss.extend(history.history.get("val_loss", []))
    Path("reports").mkdir(exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(acc, label="train accuracy")
    plt.plot(val_acc, label="validation accuracy")
    plt.plot(loss, label="train loss")
    plt.plot(val_loss, label="validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/training_curves.png")
    plt.close()


if __name__ == "__main__":
    train()
    evaluate()
