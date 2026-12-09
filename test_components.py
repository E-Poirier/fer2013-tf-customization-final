"""Unit + smoke tests (no dataset needed): shapes, numerical sanity and gradient flow."""
import numpy as np
import tensorflow as tf
import keras
from sklearn.metrics import f1_score

from components import (FocalLossMulticlass, HardSwish, LabelSmoothingCrossEntropy, MacroF1, ResidualConv,
                        SqueezeExcite2D, Swish, TopKAccuracy, hard_swish)
from train import build_cnn, build_transfer, make_augmenter, make_dataset, set_seed, to_rgb


def grads(layer, x):
    """Gradients of sum(layer(x)) w.r.t. the input and the layer's trainable weights."""
    x = tf.Variable(x)
    with tf.GradientTape() as tape:
        y = layer(x, training=True)
        total = tf.reduce_sum(y)
    return y, tape.gradient(total, [x, *(w.value for w in layer.trainable_weights)])


def test_swish_forward_and_learnable_beta_grad():
    x = tf.random.normal((4, 8, 8, 3))
    np.testing.assert_allclose(Swish()(x), tf.nn.silu(x), atol=1e-6)
    y, g = grads(Swish(learnable_beta=True), x)
    assert y.shape == x.shape and len(g) == 2 and all(np.isfinite(t).all() for t in g)


def test_hard_swish_custom_gradient_matches_autodiff():
    x = tf.constant(np.linspace(-5, 5, 101, dtype=np.float32))
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x)
        y_custom = hard_swish(x)
        y_ref = x * tf.nn.relu6(x + 3) / 6
    np.testing.assert_allclose(y_custom, y_ref, atol=1e-6)
    # skip the kinks at +-3 where the derivative is not unique
    away = np.abs(np.abs(x.numpy()) - 3) > 1e-3
    np.testing.assert_allclose(tape.gradient(y_custom, x).numpy()[away], tape.gradient(y_ref, x).numpy()[away],
                               atol=1e-6)
    assert HardSwish()(x).shape == x.shape


def test_residual_conv_and_se_shapes_and_grads():
    x = tf.random.normal((2, 12, 12, 32))
    for layer in (ResidualConv("swish"), ResidualConv("hswish"), SqueezeExcite2D(16, "swish")):
        y, g = grads(layer, x)
        assert y.shape == x.shape
        assert all(t is not None and np.isfinite(t).all() for t in g)


def test_residual_conv_mixed_precision():
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        y = ResidualConv()(tf.random.normal((2, 8, 8, 16)))
        assert y.dtype == tf.float16 and np.isfinite(y.numpy()).all()
    finally:
        keras.mixed_precision.set_global_policy("float32")


def test_losses_match_reference_and_are_stable():
    logits = tf.random.normal((16, 7)) * 3
    y = tf.one_hot(np.random.randint(0, 7, 16), 7)
    ce = keras.losses.CategoricalCrossentropy(from_logits=True)
    ls = keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)
    np.testing.assert_allclose(LabelSmoothingCrossEntropy(0.1)(y, logits), ls(y, logits), rtol=1e-5)
    np.testing.assert_allclose(FocalLossMulticlass(gamma=0)(y, logits), ce(y, logits), rtol=1e-5)
    assert FocalLossMulticlass(2)(y, logits) < ce(y, logits)  # focal down-weights easy examples
    huge = tf.constant([[1e4, -1e4, 0, 0, 0, 0, 0]])
    for loss in (LabelSmoothingCrossEntropy(0.1), FocalLossMulticlass(2)):
        with tf.GradientTape() as tape:
            tape.watch(huge)
            value = loss(tf.one_hot([1], 7), huge)
        assert np.isfinite(value) and np.isfinite(tape.gradient(value, huge)).all()


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, logits = rng.integers(0, 7, 300), rng.normal(size=(300, 7)).astype(np.float32)
    f1, top1, top5 = MacroF1(), TopKAccuracy(1), TopKAccuracy(5)
    for i in range(0, 300, 64):  # streaming over batches
        for m in (f1, top1, top5):
            m.update_state(tf.one_hot(y[i:i + 64], 7), logits[i:i + 64])
    np.testing.assert_allclose(f1.result(), f1_score(y, logits.argmax(1), average="macro"), atol=1e-6)
    np.testing.assert_allclose(top1.result(), (logits.argmax(1) == y).mean(), atol=1e-6)
    np.testing.assert_allclose(top5.result(), (np.argsort(-logits, 1)[:, :5] == y[:, None]).any(1).mean(), atol=1e-6)


def test_smoke_pipeline_and_train_step():
    set_seed(0)
    x, y = np.random.randint(0, 256, (64, 48, 48, 1), dtype=np.uint8), np.random.randint(0, 7, 64)
    ds = make_dataset(x, y, 16, training=True, augmenter=make_augmenter())
    xb, yb = next(iter(ds))
    assert xb.shape == (16, 48, 48, 1) and yb.shape == (16, 7) and 0 <= xb.numpy().min() <= xb.numpy().max() <= 1
    for act, res_se in [("relu", False), ("swish", True), ("hswish", True)]:
        model = build_cnn(act, res_se, 0.5, 0.25, widths=(8, 16))
        model.compile("adam", LabelSmoothingCrossEntropy(0.1), metrics=[TopKAccuracy(1), MacroF1()])
        assert np.isfinite(model.fit(ds, epochs=1, verbose=0).history["loss"][0])
    # layer ablation is matched: ResidualConv + SE adds about 1% parameters
    assert abs(build_cnn(res_se=True).count_params() / build_cnn(res_se=False).count_params() - 1) < 0.05
    assert to_rgb(xb, 96).shape == (16, 96, 96, 3)
    assert build_transfer(96, weights=None).output_shape == (None, 7)
