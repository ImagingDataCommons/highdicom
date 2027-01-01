"""Legacy MR harmonization rules specific to GE HealthCare."""
from typing import Any

from pydicom.tag import Tag

from highdicom.legacy._vendors_mr.base import MRVendorConfig
from highdicom.legacy.config import HarmonizationRule, _code_string_values


_PARM_PRIVATE_CREATOR = "GEMS_PARM_01"

# Inverse of the parallel imaging reduction factors in the (in-plane) phase
# encoding and slice directions respectively, e.g. [0.5, 1] for a reduction
# factor of 2 in the phase encoding direction only
_ASSET_R_FACTORS_TAG = Tag(0x0043, 0x1083)

# Multi-valued string. In data from recent software versions, the sixth value
# indicates whether parallel imaging was used (YES/NO) and the seventh value
# the technique (ASSET or ARC). Data from older software versions have fewer
# values
_ADDITIONAL_ASSET_DATA_TAG = Tag(0x0043, 0x1084)

# Parallel imaging techniques. ASSET is an image domain (SENSE-like)
# technique. ARC is a k-space based, auto-calibrating technique, which has no
# corresponding Defined Term
_PARALLEL_ACQUISITION_TECHNIQUES = {
    "ASSET": "SENSE",
    "ARC": "OTHER",
}


def _to_strings(value: Any) -> list[str]:
    # Private attributes may be read with VR UN if the dataset uses implicit
    # VR and the private dictionary is not used
    if isinstance(value, bytes):
        value = value.decode("latin-1").strip("\x00 ").split("\\")
    elif isinstance(value, str):
        value = value.split("\\")
    return [str(v).strip() for v in value]


def _to_floats(value: Any) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)]
    return [float(v) for v in _to_strings(value) if v != ""]


def _inverse_reduction_factors(asset_r_factors: Any) -> list[float] | None:
    """Get the inverse reduction factors, if parallel imaging was used."""
    factors = _to_floats(asset_r_factors)
    if len(factors) == 0 or any(f <= 0.0 for f in factors):
        return None
    if all(f >= 1.0 for f in factors):
        return None
    return factors


def _parallel_acquisition(asset_r_factors: Any) -> str | None:
    factors = _to_floats(asset_r_factors)
    if len(factors) == 0 or any(f <= 0.0 for f in factors):
        return None
    if any(f < 1.0 for f in factors):
        return "YES"
    return "NO"


def _parallel_reduction_factor_in_plane(asset_r_factors: Any) -> float | None:
    factors = _inverse_reduction_factors(asset_r_factors)
    if factors is None:
        return None
    return 1.0 / factors[0]


def _parallel_reduction_factor_out_of_plane(
    asset_r_factors: Any,
) -> float | None:
    factors = _inverse_reduction_factors(asset_r_factors)
    if factors is None or len(factors) < 2:
        return None
    return 1.0 / factors[1]


def _parallel_acquisition_technique(
    asset_r_factors: Any,
    additional_asset_data: Any,
) -> str | None:
    if _inverse_reduction_factors(asset_r_factors) is None:
        return None
    values = _to_strings(additional_asset_data)
    if len(values) < 7 or values[5].upper() != "YES":
        return None
    return _PARALLEL_ACQUISITION_TECHNIQUES.get(values[6].upper())


def _flow_compensation_direction(scan_options: Any) -> str | None:
    values = _code_string_values(scan_options)
    slice_select = "FC_SLICE_AX_GEMS" in values
    frequency = "FC_FREQ_AX_GEMS" in values
    if slice_select and frequency:
        return "SLICE_AND_FREQ"
    if slice_select:
        return "SLICE_SELECT"
    if frequency:
        return "FREQUENCY"
    return None


def _spatial_presaturation(scan_options: Any) -> str | None:
    if "SAT_GEMS" in _code_string_values(scan_options):
        return "SLAB"
    return None


CONFIG = MRVendorConfig(
    name="GE",
    harmonization_rules=(
        # Note that this rule has not yet been verified on a large sample of
        # data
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
        HarmonizationRule(
            name="ge-flow-compensation-direction",
            destination_keyword="FlowCompensationDirection",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=["ScanOptions"],
            mapping=_flow_compensation_direction,
            description=(
                "Flow compensation direction from the GE-specific Scan "
                "Options values FC_SLICE_AX_GEMS (SLICE_SELECT) and "
                "FC_FREQ_AX_GEMS (FREQUENCY)."
            ),
        ),
        HarmonizationRule(
            name="ge-parallel-acquisition",
            destination_keyword="ParallelAcquisition",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_ASSET_R_FACTORS_TAG],
            private_creator_name=_PARM_PRIVATE_CREATOR,
            mapping=_parallel_acquisition,
            description=(
                "Parallel acquisition from the GE ASSET R factors "
                "(0043,xx83): YES if any factor is less than 1."
            ),
        ),
        HarmonizationRule(
            name="ge-parallel-reduction-factor-in-plane",
            destination_keyword="ParallelReductionFactorInPlane",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_ASSET_R_FACTORS_TAG],
            private_creator_name=_PARM_PRIVATE_CREATOR,
            mapping=_parallel_reduction_factor_in_plane,
            description=(
                "In-plane parallel reduction factor as the inverse of the "
                "first GE ASSET R factor (0043,xx83)."
            ),
        ),
        HarmonizationRule(
            name="ge-parallel-reduction-factor-out-of-plane",
            destination_keyword="ParallelReductionFactorOutOfPlane",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_ASSET_R_FACTORS_TAG],
            private_creator_name=_PARM_PRIVATE_CREATOR,
            mapping=_parallel_reduction_factor_out_of_plane,
            description=(
                "Out-of-plane parallel reduction factor as the inverse of "
                "the second GE ASSET R factor (0043,xx83)."
            ),
        ),
        HarmonizationRule(
            name="ge-parallel-acquisition-technique",
            destination_keyword="ParallelAcquisitionTechnique",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_ASSET_R_FACTORS_TAG, _ADDITIONAL_ASSET_DATA_TAG],
            private_creator_name=_PARM_PRIVATE_CREATOR,
            mapping=_parallel_acquisition_technique,
            description=(
                "Parallel acquisition technique from the GE additional ASSET "
                "data (0043,xx84): ASSET (SENSE) or ARC (OTHER)."
            ),
        ),
    ),
)
