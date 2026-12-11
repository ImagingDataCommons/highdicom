"""Legacy MR harmonization rules specific to Siemens Healthineers."""
from typing import Any

from highdicom.legacy._vendors_mr.base import MRVendorConfig
from highdicom.legacy.config import HarmonizationRule, _code_string_values


def _spatial_presaturation(scan_options: Any) -> str | None:
    if _code_string_values(scan_options) & {"SAT1", "SAT2", "SAT3"}:
        return "SLAB"
    return None


# Note that these rules have not yet been verified on a large sample of data
CONFIG = MRVendorConfig(
    name="Siemens",
    harmonization_rules=(
        HarmonizationRule(
            name="siemens-spatial-presaturation",
            destination_keyword="SpatialPresaturation",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=["ScanOptions"],
            mapping=_spatial_presaturation,
            description=(
                "Spatial presaturation (SLAB) from the Siemens-specific Scan "
                "Options values SAT1, SAT2 or SAT3 (unverified)."
            ),
        ),
    ),
)
