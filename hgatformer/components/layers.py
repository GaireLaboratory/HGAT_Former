"""
Custom Keras layers used by HGAT-Former.

- CustomGroupNormalization: per-sample channel-group normalization, so the
  network does not depend on batch statistics (small batches of 512 x 512
  patches).
- GCT: Gated Channel Transformation (Yang et al., CVPR 2020).
- LearnablePositionEmbedding: trainable positional embedding for the
  Transformer bottleneck tokens.

Layer names and weight shapes are kept identical to the training code so the
released HDF5 checkpoints load without conversion.
"""

import tensorflow as tf
from tensorflow.keras import layers

# --------------------------------------------------------------------------
# Custom Group Normalization
# --------------------------------------------------------------------------
class CustomGroupNormalization(layers.Layer):
    def __init__(self, groups=8, axis=-1, epsilon=1e-5, center=True, scale=True, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups
        self.axis = axis
        self.epsilon = epsilon
        self.center = center
        self.scale = scale

    def build(self, input_shape):
        dim = input_shape[self.axis]
        if dim is None:
            raise ValueError("Channel dimension must be defined.")

        self.channels = int(dim)
        self.groups = min(self.groups, self.channels)

        while self.channels % self.groups != 0 and self.groups > 1:
            self.groups -= 1

        if self.scale:
            self.gamma = self.add_weight(
                name="gamma",
                shape=(self.channels,),
                initializer="ones",
                trainable=True
            )
        else:
            self.gamma = None

        if self.center:
            self.beta = self.add_weight(
                name="beta",
                shape=(self.channels,),
                initializer="zeros",
                trainable=True
            )
        else:
            self.beta = None

        super().build(input_shape)

    def call(self, inputs):
        shape = tf.shape(inputs)
        n, h, w, c = shape[0], shape[1], shape[2], shape[3]
        g = self.groups

        x = tf.reshape(inputs, [n, h, w, g, c // g])
        mean, var = tf.nn.moments(x, axes=[1, 2, 4], keepdims=True)
        x = (x - mean) / tf.sqrt(var + self.epsilon)
        x = tf.reshape(x, [n, h, w, c])

        if self.scale:
            gamma = tf.reshape(self.gamma, [1, 1, 1, c])
            x = x * gamma
        if self.center:
            beta = tf.reshape(self.beta, [1, 1, 1, c])
            x = x + beta
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "groups": self.groups,
            "axis": self.axis,
            "epsilon": self.epsilon,
            "center": self.center,
            "scale": self.scale,
        })
        return config


# --------------------------------------------------------------------------
# Custom GCT Attention
# Based on Gated Channel Transformation
# --------------------------------------------------------------------------
class GCT(layers.Layer):
    def __init__(self, epsilon=1e-5, mode="l2", after_relu=False, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
        self.mode = mode
        self.after_relu = after_relu

    def build(self, input_shape):
        channels = int(input_shape[-1])

        self.alpha = self.add_weight(
            name="alpha",
            shape=(1, 1, 1, channels),
            initializer="ones",
            trainable=True
        )
        self.gamma = self.add_weight(
            name="gamma",
            shape=(1, 1, 1, channels),
            initializer="zeros",
            trainable=True
        )
        self.beta = self.add_weight(
            name="beta",
            shape=(1, 1, 1, channels),
            initializer="zeros",
            trainable=True
        )
        super().build(input_shape)

    def call(self, x):
        if self.mode == "l2":
            embedding = tf.sqrt(
                tf.reduce_sum(tf.square(x), axis=[1, 2], keepdims=True) + self.epsilon
            ) * self.alpha
            norm = self.gamma / tf.sqrt(
                tf.reduce_mean(tf.square(embedding), axis=-1, keepdims=True) + self.epsilon
            )
        else:
            if self.after_relu:
                embedding = tf.reduce_sum(x, axis=[1, 2], keepdims=True) * self.alpha
            else:
                embedding = tf.reduce_sum(tf.abs(x), axis=[1, 2], keepdims=True) * self.alpha

            norm = self.gamma / (
                tf.reduce_mean(tf.abs(embedding), axis=-1, keepdims=True) + self.epsilon
            )

        gate = 1.0 + tf.tanh(embedding * norm + self.beta)
        return x * gate

    def get_config(self):
        config = super().get_config()
        config.update({
            "epsilon": self.epsilon,
            "mode": self.mode,
            "after_relu": self.after_relu
        })
        return config


# --------------------------------------------------------------------------
# Learnable positional embedding
# --------------------------------------------------------------------------
class LearnablePositionEmbedding(layers.Layer):
    def build(self, input_shape):
        seq_len = input_shape[1]
        dim = input_shape[2]

        if seq_len is None or dim is None:
            raise ValueError("Sequence length and channel dimension must be defined.")

        self.pos_embedding = self.add_weight(
            name="pos_embedding",
            shape=(1, seq_len, dim),
            initializer="zeros",
            trainable=True
        )
        super().build(input_shape)

    def call(self, x):
        return x + self.pos_embedding
