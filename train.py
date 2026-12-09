"""FER-2013: data pipeline, models, run configs and training.

    python train.py baseline_cnn              # one run (names in RUNS below)
    python train.py all                       # every run, in order (~5 h on an M1 CPU)

Each run writes checkpoints/<run>.keras (best epoch by val macro-F1), logs/<run>.csv
(per-epoch history) and results/runs/<run>.json (val/test metrics).
"""
import functools
import glob
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from components import (FocalLossMulticlass, LabelSmoothingCrossEntropy, MacroF1, ResidualConv,
                        SqueezeExcite2D, TopKAccuracy, get_activation)

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

# Every CNN run shares seed, split, optimizer (AdamW + cosine decay), batch size and epochs,
# so each ablation changes exactly one factor. 15 epochs is what an M1 CPU allows (~2 min/epoch).
COMMON = dict(epochs=15, batch_size=128, lr=1e-3, loss="ce", augment=True, transfer=False)
RUNS = {
    # Section 3 baselines: identical plain CNN, with and without augmentation
    "baseline_cnn":       dict(act="relu", res_se=False, augment=False),
    "augmented_cnn":      dict(act="relu", res_se=False),
    # CustomNet (ResidualConv + SE). Activation ablation: ReLU vs Swish vs HardSwish
    "custom_relu_ce":     dict(act="relu", res_se=True),
    "custom_swish_ce":    dict(act="swish", res_se=True),
    "custom_hswish_ce":   dict(act="hswish", res_se=True),
    # Loss ablation (vs custom_swish_ce): label smoothing eps=0.1, focal gamma=2
    "custom_swish_ls":    dict(act="swish", res_se=True, loss="ls"),
    "custom_swish_focal": dict(act="swish", res_se=True, loss="focal"),
    # Layer ablation (vs custom_swish_ce): same depth, plain Conv-BN-Act instead of ResidualConv + SE
    "plain_swish_ce":     dict(act="swish", res_se=False),
    # Transfer learning: MobileNetV2 on 224x224 RGB, frozen head training then fine-tuning
    "transfer_frozen":    dict(transfer=True, epochs=3, batch_size=64),
    "transfer_finetune":  dict(transfer=True, epochs=3, batch_size=64, lr=1e-4, finetune=True),
}


# ------------------------------------------------------------------ reproducibility
def set_seed(seed=SEED):
    """Seed Python, NumPy and TensorFlow and force deterministic TF ops."""
    keras.backend.clear_session()
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)  # also seeds Keras' initializer / dropout RNG
    tf.config.experimental.enable_op_determinism()


# ------------------------------------------------------------------ data
@functools.cache
def load_data(root="data/fer2013"):
    """Kaggle folder version (<root>/{train,test}/<class>/*.jpg) -> uint8 (N,48,48,1) arrays.

    The official test split is kept as is; validation is a stratified 10% of the official train split.
    """
    def read(split):
        files = [(f, c) for c, name in enumerate(CLASSES) for f in sorted(glob.glob(f"{root}/{split}/{name}/*"))]
        x = np.stack([tf.io.decode_image(tf.io.read_file(f), channels=1).numpy() for f, _ in files])
        return x, np.array([c for _, c in files])

    (x, y), test = read("train"), read("test")
    x_tr, x_va, y_tr, y_va = train_test_split(x, y, test_size=0.1, stratify=y, random_state=SEED)
    return (x_tr, y_tr), (x_va, y_va), test


def make_augmenter():
    """Train-only augmentation with Keras preprocessing layers."""
    return keras.Sequential([layers.RandomFlip("horizontal", seed=SEED),
                             layers.RandomRotation(0.05, fill_mode="nearest", seed=SEED + 1),  # +-18 deg
                             layers.RandomZoom(0.1, fill_mode="nearest", seed=SEED + 2),
                             layers.RandomContrast(0.2, value_range=(0, 1), seed=SEED + 3)])


def to_rgb(x, size=224):
    """Grayscale (B,48,48,1) -> RGB (B,size,size,3) for ImageNet backbones."""
    return tf.image.resize(tf.image.grayscale_to_rgb(x), (size, size))


def make_dataset(x, y, batch_size, training=False, augmenter=None, rgb_size=None):
    """uint8 images -> [0,1] floats + one-hot labels; cache, shuffle (train), batch, augment, prefetch.

    Standardization (train mean/std) is the model's first layer, so exported models take [0,1] pixels.
    """
    ds = tf.data.Dataset.from_tensor_slices((x, y)).map(
        lambda a, b: (tf.cast(a, tf.float32) / 255.0, tf.one_hot(b, len(CLASSES))), num_parallel_calls=AUTOTUNE)
    ds = ds.cache()
    if training:
        ds = ds.shuffle(len(x), seed=SEED)
    ds = ds.batch(batch_size)
    if augmenter:
        ds = ds.map(lambda a, b: (augmenter(a, training=True), b), num_parallel_calls=AUTOTUNE)
    if rgb_size:  # 224x224 batches are too big to cache, so this comes after cache()
        ds = ds.map(lambda a, b: (to_rgb(a, rgb_size), b), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


# ------------------------------------------------------------------ models
def conv_bn_act(x, filters, act):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    return get_activation(act)(x)


def build_cnn(act="relu", res_se=False, mean=0.0, std=1.0, widths=(24, 48, 96, 192)):
    """Baseline CNN (res_se=False) or CustomNet (res_se=True) on 48x48x1 inputs.

    Per stage: Conv-BN-Act, then either a second Conv-BN-Act (plain) or ResidualConv + SE,
    then MaxPool + Dropout. Head: GAP -> Dropout -> Dense(7) logits. Both variants have the same
    depth and nearly the same parameter count, which makes the layer ablation fair.
    """
    inp = keras.Input((48, 48, 1))
    x = layers.Normalization(mean=mean, variance=std ** 2)(inp)
    for w in widths:
        x = conv_bn_act(x, w, act)
        if res_se:
            x = ResidualConv(act, dropout=0.1)(x)
            x = SqueezeExcite2D(16, act)(x)
        else:
            x = conv_bn_act(x, w, act)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.1)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(len(CLASSES))(x))


def build_transfer(size=224, weights="imagenet"):
    """Frozen ImageNet MobileNetV2 on (size,size,3) inputs in [0,1] -> GAP -> Dropout -> Dense(7)."""
    inp = keras.Input((size, size, 3))
    x = layers.Rescaling(2.0, offset=-1.0)(inp)  # MobileNetV2 expects [-1, 1]
    base = keras.applications.MobileNetV2(include_top=False, weights=weights, input_shape=(size, size, 3),
                                          name="backbone")
    base.trainable = False
    x = base(x, training=False)  # BatchNorm stays in inference mode, also while fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(len(CLASSES))(x))


def unfreeze_top(model, n=40):
    """Fine-tuning: make the last n backbone layers trainable, except BatchNorm."""
    base = model.get_layer("backbone")
    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= len(base.layers) - n and not isinstance(layer, layers.BatchNormalization)


# ------------------------------------------------------------------ training
def metrics(logits, y):
    """Accuracy, macro-F1 and top-5 accuracy from logits (scikit-learn as the reference)."""
    pred = logits.argmax(1)
    return {"accuracy": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "top5": float((np.argsort(-logits, 1)[:, :5] == y[:, None]).any(1).mean())}


def train(name, epochs=None):
    cfg = {**COMMON, **RUNS[name]}
    cfg["epochs"] = epochs or cfg["epochs"]
    set_seed()
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = load_data()
    print(pd.DataFrame({s: np.bincount(y, minlength=7) for s, y in
                        [("train", y_tr), ("val", y_va), ("test", y_te)]}, index=CLASSES), "\n")

    rgb = 224 if cfg["transfer"] else None
    augmenter = make_augmenter() if cfg["augment"] else None
    train_ds = make_dataset(x_tr, y_tr, cfg["batch_size"], training=True, augmenter=augmenter, rgb_size=rgb)
    val_ds = make_dataset(x_va, y_va, 256, rgb_size=rgb)
    test_ds = make_dataset(x_te, y_te, 256, rgb_size=rgb)

    if cfg.get("finetune"):
        model = keras.models.load_model("checkpoints/transfer_frozen.keras", compile=False)
        unfreeze_top(model)
    elif cfg["transfer"]:
        model = build_transfer()
    else:
        xf = x_tr.astype(np.float32) / 255.0
        model = build_cnn(cfg["act"], cfg["res_se"], float(xf.mean()), float(xf.std()))

    loss = {"ce": keras.losses.CategoricalCrossentropy(from_logits=True),
            "ls": LabelSmoothingCrossEntropy(0.1),
            "focal": FocalLossMulticlass(gamma=2.0)}[cfg["loss"]]
    steps = int(np.ceil(len(x_tr) / cfg["batch_size"])) * cfg["epochs"]
    lr = keras.optimizers.schedules.CosineDecay(cfg["lr"], decay_steps=steps, alpha=0.01)
    model.compile(keras.optimizers.AdamW(lr, weight_decay=1e-4), loss,
                  metrics=[TopKAccuracy(1), TopKAccuracy(5), MacroF1()])
    print(f"{name}: {model.count_params():,} params")

    for d in ("checkpoints", "logs", "results/runs"):
        os.makedirs(d, exist_ok=True)
    ckpt = f"checkpoints/{name}.keras"
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=cfg["epochs"], verbose=2, callbacks=[
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_macro_f1", mode="max", save_best_only=True),
        keras.callbacks.CSVLogger(f"logs/{name}.csv")])

    best = keras.models.load_model(ckpt, compile=False)
    res = {"run": name, "config": cfg, "params": best.count_params(), "train_min": (time.time() - t0) / 60,
           "best_epoch": int(np.argmax(hist.history["val_macro_f1"])) + 1,
           "val": metrics(best.predict(val_ds, verbose=0), y_va),
           "test": metrics(best.predict(test_ds, verbose=0), y_te)}
    with open(f"results/runs/{name}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"[{name}] val {res['val']} | test {res['test']}")


if __name__ == "__main__":
    for run in (RUNS if sys.argv[1:] == ["all"] else sys.argv[1:]):
        train(run)
