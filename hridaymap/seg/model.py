"""3D U-Net variants (MONAI)."""
from monai.networks.nets import UNet

ARCHS = {
    # Appendix B starter model
    "unet": dict(channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2),
    # week 3: wider residual U-Net
    "resunet": dict(channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2), num_res_units=3),
    # tiny model for CPU smoke tests
    "tiny": dict(channels=(8, 16, 32), strides=(2, 2), num_res_units=1),
}


def build_model(arch="unet"):
    return UNet(spatial_dims=3, in_channels=1, out_channels=2, **ARCHS[arch])
