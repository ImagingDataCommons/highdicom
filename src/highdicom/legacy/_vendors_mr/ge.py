"""Legacy MR harmonization rules specific to GE HealthCare."""
from typing import Any

from highdicom.legacy._vendors_mr.base import MRVendorConfig
from highdicom.legacy.config import HarmonizationRule, _code_string_values


def _spatial_presaturation(scan_options: Any) -> str | None:
    if "SAT_GEMS" in _code_string_values(scan_options):
        return "SLAB"
    return None


# Note that these rules have not yet been verified on a large sample of data
CONFIG = MRVendorConfig(
    name="GE",
    harmonization_rules=(
        HarmonizationRule(
            name="ge-spatial-presaturation",
            destination_keyword="SpatialPresaturation",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=["ScanOptions"],
            mapping=_spatial_presaturation,
            description=(
                "Spatial presaturation (SLAB) from the GE-specific Scan "
                "Options value SAT_GEMS (unverified)."
            ),
        ),
    ),
)
