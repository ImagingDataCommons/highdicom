"""Default harmonization rules for legacy MR conversion.

Rules based only on values defined by the standard are in the ``standard``
module, and each vendor has its own module for vendor-specific rules. Each
module defines a ``CONFIG`` object of type
:class:`highdicom.legacy._vendors_mr.base.MRVendorConfig`. The configurations
are combined (in the order of ``MR_VENDOR_CONFIGS``) and applied to all legacy
datasets, regardless of their manufacturer. To add a vendor, create a new
module and add its ``CONFIG`` to ``MR_VENDOR_CONFIGS`` below.

"""
from highdicom.legacy._vendors_mr import canon, ge, philips, siemens, standard
from highdicom.legacy._vendors_mr.base import (
    MRVendorConfig,
    combine_vendor_configs,
)


MR_VENDOR_CONFIGS: list[MRVendorConfig] = [
    standard.CONFIG,
    canon.CONFIG,
    ge.CONFIG,
    philips.CONFIG,
    siemens.CONFIG,
]

# Combined at import time so that duplicate rule names are detected early
MR_DEFAULT_CONFIG = combine_vendor_configs(MR_VENDOR_CONFIGS, name="default")


__all__ = [
    'MR_DEFAULT_CONFIG',
    'MR_VENDOR_CONFIGS',
    'MRVendorConfig',
    'combine_vendor_configs',
]
