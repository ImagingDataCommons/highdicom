"""Base classes for vendor-specific legacy conversion configuration."""
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from highdicom.legacy.config import HarmonizationRule


@dataclass(frozen=True)
class _BaseVendorConfig:

    """Base class for modality-specific vendor configurations.

    Parameters
    ----------
    name: str
        Name of the vendor (used in error messages).
    harmonization_rules: Sequence[highdicom.legacy.HarmonizationRule]
        Harmonization rules for this vendor. Rule names must be unique across
        all vendor configurations of a modality.

    """

    name: str
    harmonization_rules: Sequence[HarmonizationRule] = field(
        default_factory=tuple
    )


@dataclass(frozen=True)
class MRVendorConfig(_BaseVendorConfig):

    """Vendor-specific configuration for legacy MR conversion.

    Parameters
    ----------
    name: str
        Name of the vendor (used in error messages).
    harmonization_rules: Sequence[highdicom.legacy.HarmonizationRule]
        Harmonization rules for this vendor. Rule names must be unique across
        all MR vendor configurations.

    """


_VendorConfigT = TypeVar("_VendorConfigT", bound=_BaseVendorConfig)


def combine_vendor_configs(
    configs: Sequence[_VendorConfigT],
    name: str = "combined",
) -> _VendorConfigT:
    """Combine multiple configurations of the same type into one.

    Parameters
    ----------
    configs: Sequence[highdicom.legacy._vendors_mr.base._BaseVendorConfig]
        Configurations to combine. All must be of the same type (e.g.
        :class:`highdicom.legacy._vendors_mr.base.MRVendorConfig`).
    name: str, optional
        Name of the combined configuration.

    Returns
    -------
    highdicom.legacy._vendors_mr.base._BaseVendorConfig:
        Configuration of the same type as the inputs, containing the rules of
        all input configurations, in order.

    Raises
    ------
    ValueError:
        If ``configs`` is empty, or if rule names are not unique across the
        configurations.
    TypeError:
        If the configurations are not all of the same type.

    """
    if len(configs) == 0:
        raise ValueError("At least one configuration must be provided.")

    config_type = type(configs[0])
    if not all(type(c) is config_type for c in configs):
        raise TypeError("All configurations must be of the same type.")

    rules: list[HarmonizationRule] = []
    sources: dict[str, str] = {}
    for config in configs:
        for rule in config.harmonization_rules:
            if rule.name in sources:
                raise ValueError(
                    f"Duplicate harmonization rule name '{rule.name}' in "
                    f"configurations '{sources[rule.name]}' and "
                    f"'{config.name}'."
                )
            sources[rule.name] = config.name
            rules.append(rule)

    return config_type(name=name, harmonization_rules=tuple(rules))
