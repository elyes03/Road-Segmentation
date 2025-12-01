"""
Models package for road segmentation.

This package defines multiple deep architectures:
- UNetBaseline
- UNetResNet34
- DinkNet34
- ResUNetPP
- UNetEfficientNetB3

It also exposes a `get_model(name, **kwargs)` factory to build
a model from its string name, used in train.py.
"""

from .unet_baseline import UNetBaseline
from .unet_resnet34 import UNetResNet34
from .dinknet34 import DinkNet34
from .resunet_pp import ResUNetPP
from .unet_efficientnet_b3 import UNetEfficientNetB3


__all__ = [
    "UNetBaseline",
    "UNetResNet34",
    "DinkNet34",
    "ResUNetPP",
    "UNetEfficientNetB3",
    "get_model",
]


def get_model(name: str, **kwargs):
    """
    Factory function to create a model by name.

    Parameters
    ----------
    name : str
        One of:
        - "unet_baseline"
        - "unet_resnet34"
        - "dinknet34"
        - "resunet_pp"
        - "unet_efficientnet_b3"

    kwargs : dict
        Additional keyword arguments forwarded to the model constructor.

    Returns
    -------
    torch.nn.Module
    """
    name = name.lower()
    if name == "unet_baseline":
        return UNetBaseline(**kwargs)
    elif name == "unet_resnet34":
        return UNetResNet34(**kwargs)
    elif name == "dinknet34":
        return DinkNet34(**kwargs)
    elif name == "resunet_pp":
        return ResUNetPP(**kwargs)
    elif name == "unet_efficientnet_b3":
        return UNetEfficientNetB3(**kwargs)
    else:
        raise ValueError(f"Unknown model name: {name}")
