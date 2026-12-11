"""Legacy MR harmonization rules based on values defined by the standard.

These rules interpret values of standard legacy attributes, such as Scan
Options (0018,0022), Sequence Variant (0018,0021) and Scanning Sequence
(0018,0020), using the Defined Terms in the standard. Only positive inference
is performed: the absence of a value does not imply that the corresponding
feature was not used.

"""
from typing import Any

from highdicom.legacy._vendors_mr.base import MRVendorConfig
from highdicom.legacy.config import HarmonizationRule, _code_string_values


def _partial_fourier(scan_options: Any) -> str | None:
    values = _code_string_values(scan_options)
    if "PFP" in values or "PFF" in values:
        return "YES"
    return None


def _partial_fourier_direction(scan_options: Any) -> str | None:
    values = _code_string_values(scan_options)
    phase = "PFP" in values
    frequency = "PFF" in values
    if phase and frequency:
        return "COMBINATION"
    if phase:
        return "PHASE"
    if frequency:
        return "FREQUENCY"
    return None


def _spatial_presaturation(scan_options: Any) -> str | None:
    if "SP" in _code_string_values(scan_options):
        return "SLAB"
    return None


def _inversion_recovery(scanning_sequence: Any) -> str | None:
    if "IR" in _code_string_values(scanning_sequence):
        return "YES"
    return None


def _fat_suppression(scan_options: Any) -> str | None:
    if "FS" in _code_string_values(scan_options):
        return "FAT"
    return None


def _time_reversed_steady_state(sequence_variant: Any) -> str | None:
    if "TRSS" in _code_string_values(sequence_variant):
        return "TIME_REVERSED"
    return None


def _oversampling_phase(
    sequence_variant: Any,
    mr_acquisition_type: Any,
) -> str | None:
    # For a 2D acquisition, the only possible oversampling direction is the
    # (in-plane) phase direction. For 3D acquisitions it is ambiguous whether
    # oversampling was in-plane, out-of-plane, or both
    if (
        "OSP" in _code_string_values(sequence_variant) and
        _code_string_values(mr_acquisition_type) == {"2D"}
    ):
        return "2D"
    return None


def _echo_pulse_sequence(scanning_sequence: Any) -> str | None:
    # Other values of Scanning Sequence (IR, EP, RM) do not determine the
    # echo category by themselves
    values = _code_string_values(scanning_sequence)
    spin = "SE" in values
    gradient = "GR" in values
    if spin and gradient:
        return "BOTH"
    if spin:
        return "SPIN"
    if gradient:
        return "GRADIENT"
    return None


def _echo_planar_pulse_sequence(scanning_sequence: Any) -> str | None:
    if "EP" in _code_string_values(scanning_sequence):
        return "YES"
    return None


CONFIG = MRVendorConfig(
    name="DICOM standard",
    harmonization_rules=(
        HarmonizationRule(
            name="partial-fourier",
            destination_keyword="PartialFourier",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=["ScanOptions"],
            mapping=_partial_fourier,
            description="Partial Fourier from Scan Options PFP or PFF.",
        ),
        HarmonizationRule(
            name="partial-fourier-direction",
            destination_keyword="PartialFourierDirection",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=["ScanOptions"],
            mapping=_partial_fourier_direction,
            description=(
                "Partial Fourier direction from Scan Options PFP (phase), "
                "PFF (frequency), or both (combination)."
            ),
        ),
        HarmonizationRule(
            name="spatial-presaturation",
            destination_keyword="SpatialPresaturation",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=["ScanOptions"],
            mapping=_spatial_presaturation,
            description="Spatial presaturation (SLAB) from Scan Options SP.",
        ),
        HarmonizationRule(
            name="inversion-recovery",
            destination_keyword="InversionRecovery",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=["ScanningSequence"],
            mapping=_inversion_recovery,
            description="Inversion recovery from Scanning Sequence IR.",
        ),
        HarmonizationRule(
            name="fat-suppression",
            destination_keyword="SpectrallySelectedSuppression",
            destination_sequence_keyword=None,
            source_tags=["ScanOptions"],
            mapping=_fat_suppression,
            description=(
                "Spectrally selected suppression (FAT) from Scan Options FS."
            ),
        ),
        HarmonizationRule(
            name="time-reversed-steady-state",
            destination_keyword="SteadyStatePulseSequence",
            destination_sequence_keyword=None,
            source_tags=["SequenceVariant"],
            mapping=_time_reversed_steady_state,
            description=(
                "Steady state pulse sequence (TIME_REVERSED) from Sequence "
                "Variant TRSS."
            ),
        ),
        HarmonizationRule(
            name="oversampling-phase-2d",
            destination_keyword="OversamplingPhase",
            destination_sequence_keyword=None,
            source_tags=["SequenceVariant", "MRAcquisitionType"],
            mapping=_oversampling_phase,
            description=(
                "Oversampling phase (2D) from Sequence Variant OSP in 2D "
                "acquisitions."
            ),
        ),
        HarmonizationRule(
            name="echo-pulse-sequence",
            destination_keyword="EchoPulseSequence",
            destination_sequence_keyword=None,
            source_tags=["ScanningSequence"],
            mapping=_echo_pulse_sequence,
            description=(
                "Echo pulse sequence from Scanning Sequence SE (SPIN), GR "
                "(GRADIENT) or both (BOTH)."
            ),
        ),
        HarmonizationRule(
            name="echo-planar-pulse-sequence",
            destination_keyword="EchoPlanarPulseSequence",
            destination_sequence_keyword=None,
            source_tags=["ScanningSequence"],
            mapping=_echo_planar_pulse_sequence,
            description="Echo planar pulse sequence from Scanning Sequence EP.",
        ),
    ),
)
