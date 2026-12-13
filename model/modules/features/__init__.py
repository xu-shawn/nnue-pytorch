import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Annotated

import tyro

from .full_threats import FullThreats
from .input_feature import InputFeature
from .k32h3 import K32H3
from .pp_3wide import PP3Wide

_FEATURE_COMPONENTS: dict[str, type[InputFeature]] = {
    "K32H3": K32H3,
    "Full_Threats": FullThreats,
    "PP_3Wide": PP3Wide,
}

DEFAULT_FEATURES = "Full_Threats^+PP_3Wide^+K32H3^"

_FEATURES_HELP = (
    "The feature set to use. Available: "
    + ", ".join(_FEATURE_COMPONENTS)
    + ". Combine with +. A ^ after a name trains that feature with factor tables, which are"
    " folded into its weights at export, e.g. " + DEFAULT_FEATURES
)


def get_feature_cls(name: str) -> list[Callable[[int], InputFeature]]:
    return [
        partial(_FEATURE_COMPONENTS[p.removesuffix("^")], factors=p.endswith("^"))
        for p in name.split("+")
    ]


def get_available_features() -> list[str]:
    return list(_FEATURE_COMPONENTS.keys())


@dataclass(kw_only=True)
class FeatureConfig:
    features: Annotated[str, tyro.conf.arg(help=_FEATURES_HELP)] = DEFAULT_FEATURES


def add_feature_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--features",
        dest="features",
        default=DEFAULT_FEATURES,
        help=_FEATURES_HELP,
    )


__all__ = [
    "K32H3",
    "FeatureConfig",
    "FullThreats",
    "InputFeature",
    "PP3Wide",
    "add_feature_args",
    "get_available_features",
    "get_feature_cls",
]
