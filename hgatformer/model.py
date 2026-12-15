"""
HGAT-Former: hybrid CNN-Transformer network for nuclei segmentation in
label-free csPWS microscopy images.

Architecture (512 x 512 x 1 input):
    Encoder   4 stages of Conv-GN-GCT blocks; stages 1-3 add a multi-scale
              dilated block (rates 1, 2, 4, 8); every stage ends with a
              hybrid channel-spatial attention block.
    Bottleneck Conv-GN-GCT -> Transformer encoder layer (learnable positional
              embedding, multi-head self-attention, MLP) -> hybrid attention
              -> GCT.
    Decoder   4 transposed-convolution stages with skip connections,
              Conv-GN-GCT and hybrid attention.
    Outputs   'nuclei_mask' (main head) and, with deep supervision,
              'aux2_out' and 'aux1_out' heads upsampled to full resolution.
"""

from tensorflow.keras import layers, Model

from .components.layers import GCT
from .components.blocks import (
    conv_gn_gct_block,
    multiscale_dilated_block,
    hybrid_attention_block,
    transformer_bottleneck,
    supervision_head,
)

# Default configuration of the released checkpoints.
DEFAULT_CONFIG = {
    "input_shape": (512, 512, 1),
    "num_classes": 1,
    "base_filters": 32,
    "reduction_ratio": 8,
    "groups": 8,
    "num_heads": 12,
    "deep_supervision": True,
}

MAIN_OUTPUT = "nuclei_mask"


def build_advanced_hybrid_unet(
    input_shape=(512, 512, 1),
    num_classes=1,
    base_filters=32,
    reduction_ratio=8,
    groups=8,
    num_heads=12,
    deep_supervision=True
):
    inputs = layers.Input(shape=input_shape, name="csPWS_input")
    f1, f2, f3, f4, f5 = (base_filters * 2 ** i for i in range(5))

    # Encoder
    e1 = conv_gn_gct_block(inputs, f1, groups, "enc1_conv")
    e1 = multiscale_dilated_block(e1, f1, groups, "enc1_msd")
    e1_att = hybrid_attention_block(e1, reduction_ratio, groups, "enc1_attn")
    p1 = layers.MaxPooling2D(2, name="pool1")(e1_att)

    e2 = conv_gn_gct_block(p1, f2, groups, "enc2_conv")
    e2 = multiscale_dilated_block(e2, f2, groups, "enc2_msd")
    e2_att = hybrid_attention_block(e2, reduction_ratio, groups, "enc2_attn")
    p2 = layers.MaxPooling2D(2, name="pool2")(e2_att)

    e3 = conv_gn_gct_block(p2, f3, groups, "enc3_conv")
    e3 = multiscale_dilated_block(e3, f3, groups, "enc3_msd")
    e3_att = hybrid_attention_block(e3, reduction_ratio, groups, "enc3_attn")
    p3 = layers.MaxPooling2D(2, name="pool3")(e3_att)

    e4 = conv_gn_gct_block(p3, f4, groups, "enc4_conv")
    e4_att = hybrid_attention_block(e4, reduction_ratio, groups, "enc4_attn")
    p4 = layers.MaxPooling2D(2, name="pool4")(e4_att)

    # Bottleneck
    b = conv_gn_gct_block(p4, f5, groups, "bottleneck_conv")
    b = transformer_bottleneck(b, num_heads=num_heads, name="bottleneck_transformer")
    b = hybrid_attention_block(b, reduction_ratio, groups, "bottleneck_attn")
    b = GCT(name="bottleneck_gct")(b)

    # Decoder
    d4 = layers.Conv2DTranspose(f4, 2, strides=2, padding="same", name="up4")(b)
    d4 = layers.Concatenate(name="concat4")([d4, e4_att])
    d4 = conv_gn_gct_block(d4, f4, groups, "dec4_conv")
    d4 = hybrid_attention_block(d4, reduction_ratio, groups, "dec4_attn")

    d3 = layers.Conv2DTranspose(f3, 2, strides=2, padding="same", name="up3")(d4)
    d3 = layers.Concatenate(name="concat3")([d3, e3_att])
    d3 = conv_gn_gct_block(d3, f3, groups, "dec3_conv")
    d3 = hybrid_attention_block(d3, reduction_ratio, groups, "dec3_attn")
    aux1 = supervision_head(d3, num_classes, input_shape[0], "aux1")

    d2 = layers.Conv2DTranspose(f2, 2, strides=2, padding="same", name="up2")(d3)
    d2 = layers.Concatenate(name="concat2")([d2, e2_att])
    d2 = conv_gn_gct_block(d2, f2, groups, "dec2_conv")
    d2 = hybrid_attention_block(d2, reduction_ratio, groups, "dec2_attn")
    aux2 = supervision_head(d2, num_classes, input_shape[0], "aux2")

    d1 = layers.Conv2DTranspose(f1, 2, strides=2, padding="same", name="up1")(d2)
    d1 = layers.Concatenate(name="concat1")([d1, e1_att])
    d1 = conv_gn_gct_block(d1, f1, groups, "dec1_conv")
    d1 = hybrid_attention_block(d1, reduction_ratio, groups, "dec1_attn")

    act_fn = "sigmoid" if num_classes == 1 else "softmax"
    main_out = layers.Conv2D(num_classes, 1, activation=act_fn, name="nuclei_mask")(d1)

    if deep_supervision:
        model = Model(
            inputs,
            [main_out, aux2, aux1],
            name="csPWS_Advanced_HybridAttention_UNet_512_CustomGN_GCT"
        )
    else:
        model = Model(
            inputs,
            main_out,
            name="csPWS_Advanced_HybridAttention_UNet_512_CustomGN_GCT"
        )

    return model


def build_hgatformer(**overrides):
    """Build HGAT-Former with the default configuration, optionally overridden.

    Example:
        model = build_hgatformer()                       # training graph
        model = build_hgatformer(deep_supervision=False) # main head only
    """
    config = {**DEFAULT_CONFIG, **overrides}
    return build_advanced_hybrid_unet(**config)
