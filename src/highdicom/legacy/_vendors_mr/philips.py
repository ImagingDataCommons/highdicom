"""Legacy MR harmonization rules specific to Philips.

Rules for the MR Modifier Sequence use the private Y/N flags of the "Philips
MR Imaging DD 001" private creator.

The RF and gradient echo train lengths cannot be determined from standard
legacy attributes, since Philips populates Echo Train Length (0018,0091) with
the EPI factor, TSE factor or TFE factor depending on the sequence type. They
are therefore derived from the private scanning technique (2001,xx20) together
with the private echo train length (2001,xx82) or EPI factor (2001,xx13).

Only scanning technique values that have been observed in real data (and whose
interpretation was checked against the other attributes) are mapped. Further
values may be added once verified.

"""
from typing import Any

from pydicom.tag import Tag

from highdicom.legacy._vendors_mr.base import MRVendorConfig
from highdicom.legacy.config import HarmonizationRule


_PRIVATE_CREATOR = "Philips Imaging DD 001"
_SCANNING_TECHNIQUE_TAG = Tag(0x2001, 0x1020)
_EPI_FACTOR_TAG = Tag(0x2001, 0x1013)
_ECHO_TRAIN_LENGTH_TAG = Tag(0x2001, 0x1082)

# Y/N flags describing the acquisition
_MR_PRIVATE_CREATOR = "Philips MR Imaging DD 001"
_PARTIAL_FOURIER_FREQUENCY_TAG = Tag(0x2005, 0x1028)
_PARTIAL_FOURIER_PHASE_TAG = Tag(0x2005, 0x1029)
_SPATIAL_PRESATURATION_TAG = Tag(0x2005, 0x102F)
_SPOILED_TAG = Tag(0x2005, 0x1038)

# Turbo spin echo (including turbo inversion recovery): one excitation
# produces a train of RF (spin) echoes, whose length is given by (2001,xx82)
_TURBO_SPIN_ECHO_TECHNIQUES = {"TSE", "TIR"}

# Spin echo: a single RF echo per excitation. Only single echo series have
# been observed, so (2001,xx82) is not used, since it is unclear how it is
# populated for multi-echo sequences
_SPIN_ECHO_TECHNIQUES = {"SE"}

# Spin echo EPI (e.g. diffusion): one RF echo, read out with a train of
# gradient echoes
_SPIN_ECHO_EPI_TECHNIQUES = {"DWISE"}

# Gradient echo, including fast field echo (FFE), turbo field echo (TFE),
# balanced variants and gradient echo EPI (FEEPI): no RF echoes, and a train
# of gradient echoes (per frame) equal to the EPI factor. For multi-echo FFE,
# each echo contributes to a different frame, so the EPI factor (1) is still
# correct
_GRADIENT_ECHO_TECHNIQUES = {
    "FFE", "T1FFE", "B-FFE", "T1TFE", "B-TFE", "FEEPI",
}

# Gradient and spin echo (GraSE): a train of RF echoes, each read out with a
# train of gradient echoes equal to the EPI factor. The RF echo train length
# is not set, since it has not been verified how it may be derived
_GRADIENT_AND_SPIN_ECHO_TECHNIQUES = {"GRASE"}


def _to_str(value: Any) -> str:
    # Private attributes may be read with VR UN if the dataset uses implicit
    # VR and the private dictionary is not used
    if isinstance(value, bytes):
        value = value.decode("latin-1")
    return str(value).strip("\x00 ").upper()


def _to_int(value: Any) -> int:
    if isinstance(value, bytes):
        value = value.decode("latin-1").strip("\x00 ")
    return int(float(value))


def _rf_echo_train_length(scanning_technique: Any) -> int | None:
    technique = _to_str(scanning_technique)
    if (
        technique in _SPIN_ECHO_TECHNIQUES or
        technique in _SPIN_ECHO_EPI_TECHNIQUES
    ):
        return 1
    if technique in _GRADIENT_ECHO_TECHNIQUES:
        # A value of zero corresponds to a pure gradient echo frame
        return 0
    return None


def _tse_rf_echo_train_length(
    scanning_technique: Any,
    echo_train_length: Any,
) -> int | None:
    if _to_str(scanning_technique) in _TURBO_SPIN_ECHO_TECHNIQUES:
        return _to_int(echo_train_length)
    return None


def _gradient_echo_train_length(
    scanning_technique: Any,
    epi_factor: Any,
) -> int | None:
    technique = _to_str(scanning_technique)
    if (
        technique in _TURBO_SPIN_ECHO_TECHNIQUES or
        technique in _SPIN_ECHO_TECHNIQUES
    ):
        # A value of zero corresponds to a pure RF echo frame
        return 0
    if (
        technique in _SPIN_ECHO_EPI_TECHNIQUES or
        technique in _GRADIENT_ECHO_TECHNIQUES or
        technique in _GRADIENT_AND_SPIN_ECHO_TECHNIQUES
    ):
        # Number of gradient echoes per excitation. This is 1 for non-EPI
        # gradient echo sequences
        return _to_int(epi_factor)
    return None


def _yes_no(value: Any) -> bool | None:
    flag = _to_str(value)
    if flag == "Y":
        return True
    if flag == "N":
        return False
    return None


def _partial_fourier(frequency: Any, phase: Any) -> str | None:
    flags = [_yes_no(frequency), _yes_no(phase)]
    if any(f is True for f in flags):
        return "YES"
    if all(f is False for f in flags):
        return "NO"
    return None


def _partial_fourier_direction(frequency: Any, phase: Any) -> str | None:
    in_frequency = _yes_no(frequency) is True
    in_phase = _yes_no(phase) is True
    if in_frequency and in_phase:
        return "COMBINATION"
    if in_phase:
        return "PHASE"
    if in_frequency:
        return "FREQUENCY"
    return None


def _spatial_presaturation(presaturation: Any) -> str | None:
    return {True: "SLAB", False: "NONE", None: None}[_yes_no(presaturation)]


def _spoiling(spoiled: Any) -> str | None:
    # The type of spoiling (RF and/or gradient) is not known, so only the
    # absence of spoiling is mapped
    if _yes_no(spoiled) is False:
        return "NONE"
    return None


CONFIG = MRVendorConfig(
    name="Philips",
    harmonization_rules=(
        HarmonizationRule(
            name="philips-rf-echo-train-length",
            destination_keyword="RFEchoTrainLength",
            destination_sequence_keyword=(
                "MRTimingAndRelatedParametersSequence"
            ),
            source_tags=[_SCANNING_TECHNIQUE_TAG],
            private_creator_name=_PRIVATE_CREATOR,
            mapping=_rf_echo_train_length,
            description=(
                "RF echo train length from the Philips scanning technique "
                "(2001,xx20): 1 for spin echo (SE) and spin echo EPI "
                "(DwiSE), and 0 for gradient echo (FFE, T1FFE, B-FFE, "
                "T1TFE, B-TFE, FEEPI)."
            ),
        ),
        HarmonizationRule(
            name="philips-tse-rf-echo-train-length",
            destination_keyword="RFEchoTrainLength",
            destination_sequence_keyword=(
                "MRTimingAndRelatedParametersSequence"
            ),
            source_tags=[_SCANNING_TECHNIQUE_TAG, _ECHO_TRAIN_LENGTH_TAG],
            private_creator_name=_PRIVATE_CREATOR,
            mapping=_tse_rf_echo_train_length,
            description=(
                "RF echo train length of turbo spin echo (TSE, TIR) "
                "sequences from the Philips private echo train length "
                "(2001,xx82)."
            ),
        ),
        HarmonizationRule(
            name="philips-gradient-echo-train-length",
            destination_keyword="GradientEchoTrainLength",
            destination_sequence_keyword=(
                "MRTimingAndRelatedParametersSequence"
            ),
            source_tags=[_SCANNING_TECHNIQUE_TAG, _EPI_FACTOR_TAG],
            private_creator_name=_PRIVATE_CREATOR,
            mapping=_gradient_echo_train_length,
            description=(
                "Gradient echo train length from the Philips scanning "
                "technique (2001,xx20) and EPI factor (2001,xx13): 0 for "
                "spin echo (SE, TSE, TIR), and the EPI factor for spin echo "
                "EPI (DwiSE), gradient echo (FFE, T1FFE, B-FFE, T1TFE, "
                "B-TFE, FEEPI) and GraSE."
            ),
        ),
        HarmonizationRule(
            name="philips-partial-fourier",
            destination_keyword="PartialFourier",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[
                _PARTIAL_FOURIER_FREQUENCY_TAG,
                _PARTIAL_FOURIER_PHASE_TAG,
            ],
            private_creator_name=_MR_PRIVATE_CREATOR,
            mapping=_partial_fourier,
            description=(
                "Partial Fourier from the Philips partial Fourier frequency "
                "(2005,xx28) and phase (2005,xx29) flags."
            ),
        ),
        HarmonizationRule(
            name="philips-partial-fourier-direction",
            destination_keyword="PartialFourierDirection",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[
                _PARTIAL_FOURIER_FREQUENCY_TAG,
                _PARTIAL_FOURIER_PHASE_TAG,
            ],
            private_creator_name=_MR_PRIVATE_CREATOR,
            mapping=_partial_fourier_direction,
            description=(
                "Partial Fourier direction from the Philips partial Fourier "
                "frequency (2005,xx28) and phase (2005,xx29) flags."
            ),
        ),
        HarmonizationRule(
            name="philips-spatial-presaturation",
            destination_keyword="SpatialPresaturation",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_SPATIAL_PRESATURATION_TAG],
            private_creator_name=_MR_PRIVATE_CREATOR,
            mapping=_spatial_presaturation,
            description=(
                "Spatial presaturation (SLAB or NONE) from the Philips "
                "spatial presaturation flag (2005,xx2F)."
            ),
        ),
        HarmonizationRule(
            name="philips-spoiling",
            destination_keyword="Spoiling",
            destination_sequence_keyword="MRModifierSequence",
            source_tags=[_SPOILED_TAG],
            private_creator_name=_MR_PRIVATE_CREATOR,
            mapping=_spoiling,
            description=(
                "Spoiling (NONE only) from the Philips spoiled flag "
                "(2005,xx38)."
            ),
        ),
    ),
)
