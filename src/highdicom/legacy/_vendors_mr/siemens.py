"""Legacy MR harmonization rules specific to Siemens Healthineers."""
import re
from typing import Any

from pydicom.tag import Tag

from highdicom.legacy._vendors_mr.base import MRVendorConfig
from highdicom.legacy.config import HarmonizationRule, _code_string_values


# Parallel imaging (PAT) mode text of the image, e.g. "p2" for GRAPPA with a
# reduction factor of 2. This is present in data from XA software versions
# only. The equivalent attribute in data from earlier software versions,
# (0051,xx11) of the "SIEMENS MR HEADER" private creator, is removed by some
# de-identification procedures, and has not been verified
_SDI_PRIVATE_CREATOR = "SIEMENS MR SDI 02"
_IMA_PAT_MODE_TEXT_TAG = Tag(0x0021, 0x1056)

# Only GRAPPA ("p") is mapped. In 3D acquisitions, the reduction factor may be
# split between the phase and partition encoding directions, so the
# reduction factors are only used for 2D acquisitions
_GRAPPA_PATTERN = re.compile(r"^P(\d+)$")

# Flow compensation, e.g. "No", "Yes", "Read" or "Slice&Read". This is present
# in data from software versions before XA
_HEADER_PRIVATE_CREATOR = "SIEMENS MR HEADER"
_FLOW_COMPENSATION_TAG = Tag(0x0019, 0x1011)

_FLOW_COMPENSATION_DIRECTIONS = {
    frozenset({"READ"}): "FREQUENCY",
    frozenset({"SLICE"}): "SLICE_SELECT",
    frozenset({"PHASE"}): "PHASE",
    frozenset({"SLICE", "READ"}): "SLICE_AND_FREQ",
    frozenset({"PHASE", "READ"}): "PHASE_AND_FREQ",
    frozenset({"SLICE", "PHASE"}): "SLICE_AND_PHASE",
    frozenset({"SLICE", "READ", "PHASE"}): "SLICE_FREQ_PHASE",
}


def _to_str(value: Any) -> str:
    # Private attributes may be read with VR UN if the dataset uses implicit
    # VR and the private dictionary is not used
    if isinstance(value, bytes):
        value = value.decode("latin-1")
    return str(value).strip("\x00 ").upper()


def _grappa_reduction_factor(pat_mode_text: Any) -> int | None:
    match = _GRAPPA_PATTERN.match(_to_str(pat_mode_text))
    if match is None:
        return None
    factor = int(match.group(1))
    if factor < 2:
        return None
    return factor


def _parallel_acquisition(pat_mode_text: Any) -> str | None:
    if _grappa_reduction_factor(pat_mode_text) is None:
        return None
    return "YES"


def _parallel_acquisition_technique(pat_mode_text: Any) -> str | None:
    if _grappa_reduction_factor(pat_mode_text) is None:
        return None
    # GRAPPA has no corresponding Defined Term
    return "OTHER"


def _parallel_reduction_factor_in_plane(
    pat_mode_text: Any,
    mr_acquisition_type: Any,
) -> float | None:
    if _code_string_values(mr_acquisition_type) != {"2D"}:
        return None
    factor = _grappa_reduction_factor(pat_mode_text)
    if factor is None:
        return None
    return float(factor)


def _flow_compensation(flow_compensation: Any) -> str | None:
    # For other values, the type of flow compensation (e.g. velocity or
    # acceleration) is not known
    if _to_str(flow_compensation) == "NO":
        return "NONE"
    return None


def _flow_compensation_direction(flow_compensation: Any) -> str | None:
    components = frozenset(
        c.strip() for c in _to_str(flow_compensation).split("&")
    )
    return _FLOW_COMPENSATION_DIRECTIONS.get(components)


def _spatial_presaturation(scan_options: Any) -> str | None:
    if _code_string_values(scan_options) & {"SAT1", "SAT2", "SAT3"}:
        return "SLAB"
    return None


CONFIG = MRVendorConfig(
    name="Siemens",
    harmonization_rules=(
        # Note that this rule has not yet been verified on a large sample of
        # data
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
        HarmonizationRule(
            name="siemens-parallel-acquisition",
            destination_keyword="ParallelAcquisition",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_IMA_PAT_MODE_TEXT_TAG],
            private_creator_name=_SDI_PRIVATE_CREATOR,
            mapping=_parallel_acquisition,
            description=(
                "Parallel acquisition (YES) from the Siemens PAT mode text "
                "(0021,xx56) for GRAPPA (e.g. p2)."
            ),
        ),
        HarmonizationRule(
            name="siemens-parallel-acquisition-technique",
            destination_keyword="ParallelAcquisitionTechnique",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_IMA_PAT_MODE_TEXT_TAG],
            private_creator_name=_SDI_PRIVATE_CREATOR,
            mapping=_parallel_acquisition_technique,
            description=(
                "Parallel acquisition technique (OTHER, for GRAPPA) from the "
                "Siemens PAT mode text (0021,xx56)."
            ),
        ),
        HarmonizationRule(
            name="siemens-parallel-reduction-factor-in-plane",
            destination_keyword="ParallelReductionFactorInPlane",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_IMA_PAT_MODE_TEXT_TAG, "MRAcquisitionType"],
            private_creator_name=_SDI_PRIVATE_CREATOR,
            mapping=_parallel_reduction_factor_in_plane,
            description=(
                "In-plane parallel reduction factor from the Siemens PAT "
                "mode text (0021,xx56) for GRAPPA in 2D acquisitions."
            ),
        ),
        HarmonizationRule(
            name="siemens-flow-compensation",
            destination_keyword="FlowCompensation",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_FLOW_COMPENSATION_TAG],
            private_creator_name=_HEADER_PRIVATE_CREATOR,
            mapping=_flow_compensation,
            description=(
                "Flow compensation (NONE only) from the Siemens flow "
                "compensation (0019,xx11) value No."
            ),
        ),
        HarmonizationRule(
            name="siemens-flow-compensation-direction",
            destination_keyword="FlowCompensationDirection",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_FLOW_COMPENSATION_TAG],
            private_creator_name=_HEADER_PRIVATE_CREATOR,
            mapping=_flow_compensation_direction,
            description=(
                "Flow compensation direction from the Siemens flow "
                "compensation (0019,xx11), e.g. Read (FREQUENCY) or "
                "Slice&Read (SLICE_AND_FREQ)."
            ),
        ),
    ),
)
