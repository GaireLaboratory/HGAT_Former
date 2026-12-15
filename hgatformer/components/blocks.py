"""
Building blocks of HGAT-Former: convolution + GN + GCT blocks, multi-scale
dilated convolutions, hybrid (sequential + parallel) channel-spatial
attention, the Transformer bottleneck and deep-supervision heads.
"""

import tensorflow as tf
from tensorflow.keras import layers

from .layers import CustomGroupNormalization, GCT, LearnablePositionEmbedding


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def gn(x, groups=8, name=None):
    return CustomGroupNormalization(groups=groups, axis=-1, epsilon=1e-5, name=name)(x)


def act(x, name=None):
    return layers.Activation("swish", name=name)(x)


# --------------------------------------------------------------------------
# Plain conv block + GCT
# --------------------------------------------------------------------------
def conv_gn_gct_block(x, filters, groups=8, name="convblk"):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    x = gn(x, groups=groups, name=f"{name}_gn1")
    x = act(x, name=f"{name}_act1")
    x = GCT(name=f"{name}_gct1")(x)

    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(x)
    x = gn(x, groups=groups, name=f"{name}_gn2")
    x = act(x, name=f"{name}_act2")
    x = GCT(name=f"{name}_gct2")(x)
    return x


# --------------------------------------------------------------------------
# Multi-scale dilated block
# --------------------------------------------------------------------------
def multiscale_dilated_block(x, filters, groups=8, name="msd"):
    branches = []
    for rate in [1, 2, 4, 8]:
        b = layers.Conv2D(
            filters // 4,
            3,
            padding="same",
            dilation_rate=rate,
            use_bias=False,
            name=f"{name}_dilate{rate}"
        )(x)
        b = gn(b, groups=groups, name=f"{name}_dilate{rate}_gn")
        b = act(b, name=f"{name}_dilate{rate}_act")
        branches.append(b)

    merged = layers.Concatenate(name=f"{name}_concat")(branches)
    merged = layers.Conv2D(filters, 1, padding="same", name=f"{name}_proj")(merged)
    merged = gn(merged, groups=groups, name=f"{name}_gn")
    merged = act(merged, name=f"{name}_act")
    merged = GCT(name=f"{name}_gct")(merged)
    return merged


# --------------------------------------------------------------------------
# Channel attention
# --------------------------------------------------------------------------
def channel_attention(x, reduction_ratio=8, name="ch_attn"):
    channels = x.shape[-1]
    reduced = max(channels // reduction_ratio, 1)

    fc1 = layers.Dense(reduced, activation="swish", name=f"{name}_fc1")
    fc2 = layers.Dense(channels, activation=None, name=f"{name}_fc2")

    avg_out = fc2(fc1(layers.GlobalAveragePooling2D(name=f"{name}_avgpool")(x)))
    max_out = fc2(fc1(layers.GlobalMaxPooling2D(name=f"{name}_maxpool")(x)))

    gate = layers.Add(name=f"{name}_add")([avg_out, max_out])
    gate = layers.Activation("sigmoid", name=f"{name}_sigmoid")(gate)
    gate = layers.Reshape((1, 1, channels), name=f"{name}_reshape")(gate)
    return layers.Multiply(name=f"{name}_scale")([x, gate])


# --------------------------------------------------------------------------
# Spatial attention
# --------------------------------------------------------------------------
def spatial_attention(x, kernel_size=7, name="sp_attn"):
    avg_pool = layers.Lambda(lambda t: tf.reduce_mean(t, axis=-1, keepdims=True), name=f"{name}_avg")(x)
    max_pool = layers.Lambda(lambda t: tf.reduce_max(t, axis=-1, keepdims=True), name=f"{name}_max")(x)
    concat = layers.Concatenate(axis=-1, name=f"{name}_concat")([avg_pool, max_pool])

    gate = layers.Conv2D(
        1, kernel_size, padding="same", activation="sigmoid",
        use_bias=False, name=f"{name}_conv"
    )(concat)

    return layers.Multiply(name=f"{name}_scale")([x, gate])


# --------------------------------------------------------------------------
# Sequential and parallel attention
# --------------------------------------------------------------------------
def sequential_attention(x, reduction_ratio=8, name="seq_attn"):
    out = channel_attention(x, reduction_ratio=reduction_ratio, name=f"{name}_ch")
    out = spatial_attention(out, name=f"{name}_sp")
    return out


def parallel_attention(x, reduction_ratio=8, groups=8, name="par_attn"):
    ch_out = channel_attention(x, reduction_ratio=reduction_ratio, name=f"{name}_ch")
    sp_out = spatial_attention(x, name=f"{name}_sp")

    fused = layers.Add(name=f"{name}_add")([ch_out, sp_out])
    fused = layers.Conv2D(x.shape[-1], 1, padding="same", name=f"{name}_proj")(fused)
    fused = gn(fused, groups=groups, name=f"{name}_gn")
    fused = act(fused, name=f"{name}_act")
    fused = GCT(name=f"{name}_gct")(fused)
    return fused


# --------------------------------------------------------------------------
# Hybrid attention
# --------------------------------------------------------------------------
def hybrid_attention_block(x, reduction_ratio=8, groups=8, name="hybrid_attn"):
    seq_out = sequential_attention(x, reduction_ratio=reduction_ratio, name=f"{name}_sequential")
    par_out = parallel_attention(x, reduction_ratio=reduction_ratio, groups=groups, name=f"{name}_parallel")

    merged = layers.Concatenate(axis=-1, name=f"{name}_concat")([seq_out, par_out])
    merged = layers.Conv2D(x.shape[-1], 1, padding="same", name=f"{name}_fuse_proj")(merged)
    merged = gn(merged, groups=groups, name=f"{name}_fuse_gn")
    merged = GCT(name=f"{name}_fuse_gct")(merged)

    out = layers.Add(name=f"{name}_residual")([x, merged])
    out = act(out, name=f"{name}_out_act")
    return out


# --------------------------------------------------------------------------
# Transformer bottleneck
# --------------------------------------------------------------------------
def transformer_bottleneck(x, num_heads=12, mlp_ratio=2, name="trans"):
    h = x.shape[1]
    w = x.shape[2]
    c = x.shape[3]

    if h is None or w is None or c is None:
        raise ValueError("Transformer bottleneck requires static spatial/channel dimensions.")

    seq_len = h * w

    tokens = layers.Reshape((seq_len, c), name=f"{name}_flatten")(x)
    tokens = LearnablePositionEmbedding(name=f"{name}_pos_embed")(tokens)

    h1 = layers.LayerNormalization(axis=-1, epsilon=1e-6, name=f"{name}_ln1")(tokens)
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=max(c // num_heads, 1),
        name=f"{name}_mhsa"
    )(h1, h1)
    tokens = layers.Add(name=f"{name}_res1")([tokens, attn_out])

    h2 = layers.LayerNormalization(axis=-1, epsilon=1e-6, name=f"{name}_ln2")(tokens)
    h2 = layers.Dense(c * mlp_ratio, activation="swish", name=f"{name}_ffn1")(h2)
    h2 = layers.Dense(c, name=f"{name}_ffn2")(h2)
    tokens = layers.Add(name=f"{name}_res2")([tokens, h2])

    out = layers.Reshape((h, w, c), name=f"{name}_unflatten")(tokens)
    return out


# --------------------------------------------------------------------------
# Deep supervision head
# --------------------------------------------------------------------------
def supervision_head(x, num_classes, target_size, name):
    act_fn = "sigmoid" if num_classes == 1 else "softmax"
    out = layers.Conv2D(num_classes, 1, padding="same", name=f"{name}_logits")(x)

    scale = target_size // x.shape[1]
    if scale > 1:
        out = layers.UpSampling2D(size=scale, interpolation="bilinear", name=f"{name}_upsample")(out)

    out = layers.Activation(act_fn, name=f"{name}_out")(out)
    return out
