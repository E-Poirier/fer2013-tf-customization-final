"""Custom Keras components: activations, layers, losses and metrics.

Layers are registered so saved .keras checkpoints reload without extra arguments.
"""
import math

import tensorflow as tf
import keras
from keras import layers

register = keras.utils.register_keras_serializable(package="fer")


# ------------------------------------------------------------------ activations
@register
class Swish(layers.Layer):
    """y = x * sigmoid(beta * x). Fixed beta = 1, or learnable beta = exp(log_beta) (always > 0)."""

    def __init__(self, learnable_beta=False, **kwargs):
        super().__init__(**kwargs)
        self.learnable_beta = learnable_beta

    def build(self, input_shape):
        if self.learnable_beta:
            self.log_beta = self.add_weight(name="log_beta", shape=(), initializer="zeros")  # beta = 1

    def call(self, x):
        beta = tf.exp(tf.cast(self.log_beta, x.dtype)) if self.learnable_beta else 1.0
        return x * tf.sigmoid(beta * x)

    def get_config(self):
        return {**super().get_config(), "learnable_beta": self.learnable_beta}


@tf.custom_gradient
def hard_swish(x):
    """y = x * relu6(x + 3) / 6 with a hand-written backward pass."""
    def grad(dy):
        # dy/dx = 0 for x <= -3, (2x + 3) / 6 for -3 < x < 3, 1 for x >= 3
        return dy * tf.where(x <= -3.0, tf.zeros_like(x),
                             tf.where(x >= 3.0, tf.ones_like(x), (2.0 * x + 3.0) / 6.0))
    return x * tf.nn.relu6(x + 3.0) / 6.0, grad


@register
class HardSwish(layers.Layer):
    """Keras wrapper around hard_swish (custom gradient)."""

    def call(self, x):
        return hard_swish(x)


def get_activation(kind, **kwargs):
    """'relu' | 'swish' | 'swish_learn' | 'hswish' -> Keras layer."""
    return {"relu": layers.ReLU, "swish": Swish, "hswish": HardSwish,
            "swish_learn": lambda **kw: Swish(learnable_beta=True, **kw)}[kind](**kwargs)


# ------------------------------------------------------------------ layers
@register
class ResidualConv(layers.Layer):
    """Channel-preserving block: y = x + alpha * Dropout(BN(Act(Conv(x)))), alpha = exp(log_alpha).

    Sub-layers inherit the layer's dtype policy, so the block also works under mixed_float16.
    """

    def __init__(self, activation="swish", dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.activation, self.dropout = activation, dropout

    def build(self, input_shape):
        p = self.dtype_policy
        self.conv = layers.Conv2D(input_shape[-1], 3, padding="same", use_bias=False,
                                  kernel_initializer="he_normal", dtype=p)  # He init suits ReLU-like acts
        self.act = get_activation(self.activation, dtype=p)
        self.bn = layers.BatchNormalization(dtype=p)
        self.drop = layers.Dropout(self.dropout, dtype=p)
        for layer in (self.conv, self.act, self.bn):
            layer.build(input_shape)
        self.log_alpha = self.add_weight(name="log_alpha", shape=(),
                                         initializer=keras.initializers.Constant(math.log(0.5)))

    def call(self, x, training=None):
        h = self.drop(self.bn(self.act(self.conv(x)), training=training), training=training)
        return x + tf.cast(tf.exp(self.log_alpha), h.dtype) * h

    def get_config(self):
        return {**super().get_config(), "activation": self.activation, "dropout": self.dropout}


@register
class SqueezeExcite2D(layers.Layer):
    """Channel attention: GAP -> Dense(C/r) -> Act -> Dense(C) -> sigmoid gate, times the input."""

    def __init__(self, ratio=16, activation="swish", **kwargs):
        super().__init__(**kwargs)
        self.ratio, self.activation = ratio, activation

    def build(self, input_shape):
        c, p = input_shape[-1], self.dtype_policy
        hidden = max(c // self.ratio, 4)  # keep a usable bottleneck for thin layers
        self.fc1 = layers.Dense(hidden, kernel_initializer="he_normal", dtype=p)
        self.act = get_activation(self.activation, dtype=p)
        self.fc2 = layers.Dense(c, dtype=p)
        self.fc1.build((None, c))
        self.act.build((None, hidden))
        self.fc2.build((None, hidden))

    def call(self, x):
        gate = tf.sigmoid(self.fc2(self.act(self.fc1(tf.reduce_mean(x, axis=[1, 2])))))  # (B, C)
        return x * gate[:, None, None, :]

    def get_config(self):
        return {**super().get_config(), "ratio": self.ratio, "activation": self.activation}


# ------------------------------------------------------------------ losses (on logits, one-hot targets)
# log_softmax subtracts the max logit internally, so neither loss ever takes log(0).
class LabelSmoothingCrossEntropy(keras.losses.Loss):
    """Cross-entropy against smoothed targets (1 - eps) * y + eps / C."""

    def __init__(self, epsilon=0.1, **kwargs):
        assert 0.0 <= epsilon <= 0.2
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def call(self, y_true, logits):
        logits = tf.cast(logits, tf.float32)
        y = tf.cast(y_true, tf.float32) * (1.0 - self.epsilon) + self.epsilon / logits.shape[-1]
        return -tf.reduce_sum(y * tf.nn.log_softmax(logits), axis=-1)


class FocalLossMulticlass(keras.losses.Loss):
    """FL = -sum_c alpha_c * (1 - p_c)^gamma * y_c * log p_c. gamma = 0, alpha = None gives plain CE."""

    def __init__(self, gamma=2.0, alpha=None, **kwargs):
        super().__init__(**kwargs)
        self.gamma, self.alpha = gamma, alpha

    def call(self, y_true, logits):
        logp = tf.nn.log_softmax(tf.cast(logits, tf.float32))
        one_minus_p = tf.maximum(-tf.math.expm1(logp), 1e-12)  # expm1 stays accurate as p -> 1
        loss = -tf.cast(y_true, tf.float32) * one_minus_p ** self.gamma * logp
        if self.alpha is not None:
            loss *= tf.constant(self.alpha, tf.float32)  # scalar or per-class weights
        return tf.reduce_sum(loss, axis=-1)


# ------------------------------------------------------------------ metrics (streaming)
class MacroF1(keras.metrics.Metric):
    """Accumulates a confusion matrix over batches; result is the unweighted mean of per-class F1."""

    def __init__(self, num_classes=7, name="macro_f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.cm = self.add_weight(name="cm", shape=(num_classes, num_classes), initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        self.cm.assign_add(tf.math.confusion_matrix(tf.argmax(y_true, -1), tf.argmax(y_pred, -1),
                                                    self.num_classes, dtype=tf.float32))

    def result(self):
        tp = tf.linalg.diag_part(self.cm)
        precision = tf.math.divide_no_nan(tp, tf.reduce_sum(self.cm, axis=0))
        recall = tf.math.divide_no_nan(tp, tf.reduce_sum(self.cm, axis=1))
        return tf.reduce_mean(tf.math.divide_no_nan(2 * precision * recall, precision + recall))

    def reset_state(self):
        self.cm.assign(tf.zeros_like(self.cm))


class TopKAccuracy(keras.metrics.Mean):
    """Fraction of samples whose true class is among the k highest scores."""

    def __init__(self, k=1, name=None, **kwargs):
        super().__init__(name=name or f"top{k}", **kwargs)
        self.k = k

    def update_state(self, y_true, y_pred, sample_weight=None):
        hit = tf.math.in_top_k(tf.argmax(y_true, -1, output_type=tf.int32), tf.cast(y_pred, tf.float32), self.k)
        super().update_state(tf.cast(hit, tf.float32), sample_weight)
