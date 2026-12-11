"""Module for SOP Classes of Legacy Converted Enhanced Image IODs."""

from collections import Counter, defaultdict
from concurrent.futures import Executor, ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging
from os import PathLike
from typing import (
    Any,
    BinaryIO,
    Callable,
    Generator,
    Sequence,
    Tuple,
    cast,
)
from typing_extensions import Self

import numpy as np
from pydicom.datadict import keyword_for_tag
from pydicom.dataset import Dataset
from pydicom.encaps import encapsulate, encapsulate_extended, get_frame
from pydicom.multival import MultiValue
from pydicom.tag import BaseTag
from pydicom.sr.coding import Code
from pydicom.uid import (
    LegacyConvertedEnhancedCTImageStorage,
    LegacyConvertedEnhancedMRImageStorage,
    LegacyConvertedEnhancedPETImageStorage,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEG2000,
    JPEG2000Lossless,
    JPEGBaseline8Bit,
    JPEGLSLossless,
    RLELossless,
    UID,
)
from pydicom.valuerep import DT, DA, TM, format_number_as_ds

from highdicom._standard_utils import get_anatomic_region_map
from highdicom.base_content import ContributingEquipment
from highdicom.content import VOILUTTransformation
from highdicom.enum import PhotometricInterpretationValues
from highdicom.frame import encode_frame, get_lossy_compression_attributes
from highdicom.image import Image, _Image
from highdicom.legacy.config import (
    HarmonizationRule,
    get_default_harmonization_rules,
)
from highdicom.spatial import get_series_volume_positions
from highdicom.sr import CodedConcept
from highdicom.uid import UID as hd_UID

from highdicom._standard_utils import (
    AttributeTypeValues,
    ModuleUsageValues,
    construct_module_tree,
    get_iod_module_map,
    get_module_attribute_map,
    get_module_usage,
    get_sop_class_iod_map,
)


logger = logging.getLogger(__name__)


LEGACY_ENHANCED_SOP_CLASS_UID_MAP = {
    # CT Image Storage
    "1.2.840.10008.5.1.4.1.1.2": "1.2.840.10008.5.1.4.1.1.2.2",
    # MR Image Storage
    "1.2.840.10008.5.1.4.1.1.4": "1.2.840.10008.5.1.4.1.1.4.4",
    # PET Image Storage
    "1.2.840.10008.5.1.4.1.1.128": "1.2.840.10008.5.1.4.1.1.128.1",
}


_SOP_CLASS_UID_IOD_KEY_MAP = {
    "1.2.840.10008.5.1.4.1.1.2.2": "legacy-converted-enhanced-ct-image",
    "1.2.840.10008.5.1.4.1.1.4.4": "legacy-converted-enhanced-mr-image",
    "1.2.840.10008.5.1.4.1.1.128.1": "legacy-converted-enhanced-pet-image",
}


_FARTHEST_FUTURE_DATE_TIME = cast(DT, DT("99991231235959"))


# List of attributes required to be consistent between each frame for the
# conversion to be valid
_CONSISTENT_KEYWORDS = [
    # Technical requirements
    "FrameOfReferenceUID",
    "StudyInstanceUID",
    "PixelPaddingValue",
    "PixelPaddingRangeLimit",
    "Modality",
    "SOPClassUID",
    "Rows",
    "Columns",
    "BitsStored",
    "BitsAllocated",
    "HighBit",
    "PixelRepresentation",
    "PhotometricInterpretation",
    "PlanarConfiguration",
    "SamplesPerPixel",
    "SpecificCharacterSet",

    # Opinionated requirements
    "PatientID",
    "PatientName",
    "Manufacturer",
    "InstitutionName",
    "InstitutionAddress",
    "StationName",
    "InstitutionalDepartmentName",
    "ManufacturerModelName",
    "DeviceSerialNumber",
    "SoftwareVersions",
    "GantryID",
]


def _istag_file_meta_information_group(t: BaseTag) -> bool:
    """Determine whether a tag represents a file meta element.

    Parameters
    ----------
    t: pydicom.tag.BaseTag
        The tag in question

    Returns
    -------
    bool:
        True if this tag sits in the file meta information group (group 2),
        False otherwise.

    """
    return t.group == 0x0002


def _istag_repeating_group(t: BaseTag) -> bool:
    """Determine whether a tag lies in a repeating group.

    Parameters
    ----------
    t: pydicom.tag.BaseTag
        The tag in question

    Returns
    -------
    bool:
        True if this tag sits in a repeating group. False otherwise.

    """
    g = t.group
    return (g >= 0x5000 and g <= 0x501E) or (g >= 0x6000 and g <= 0x601E)


def _istag_group_length(t: BaseTag) -> bool:
    """Determine whether a tag represents a group length.

    Parameters
    ----------
    t: pydicom.tag.BaseTag
        The tag in question

    Returns
    -------
    bool:
        True if this tag represents a group length. False otherwise.

    """
    return t.element == 0


def _normalize_private_tag(t: BaseTag, ds: Dataset) -> tuple[str, BaseTag]:
    """Get a normalized representation of a private tag.

    Parameters
    ----------
    t: pydicom.tag.BaseTag
        The tag in question
    ds: pydicom.Dataset
        The dataset that the tag is drawn from.

    Returns
    -------
    str:
        Private creator name
    pydicom.BaseTag:
        Normalized version of the tag, removing the variable bits (first two
        hex digits in the element part of the tag).

    """
    creator_tag = t.private_creator
    if creator_tag not in ds:
        creator_name = "UNKNOWN_CREATOR"
    else:
        creator_name = ds[t.private_creator].value
    return creator_name, BaseTag(t & 0xFFFF_00FF)


def _read_ambiguous_vr(dataset: Dataset, kw: str) -> int:
    """Read attribute from dataset while coercing ambiguous VR.

    Some pixel-value related attributes have a VR or either SS or US depending
    on the PixelRepresentation. Unfortunately, some GE images with
    PixelRepresentation=1 incorrectly use a VR of US, and store the two's
    complement of the intended (negative) value. Unfortunately, if this is not
    corrected, pydicom will (correctly) refuse to write the dataset out.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Dataset to read attribute from.
    kw: str
        Keyword of attribute to read.

    """
    val = getattr(dataset, kw)
    if (
        dataset.PixelRepresentation == 1 and
        dataset[kw].VR == "US" and
        # Value in this range indicates that correction is
        # needed, since it is invalid for VR of 'SS'
        val > 32767
    ):
        # Incorrect VR is used - Find the negative number that has the same
        # 16-bit binary representation as the value found and assume this is
        # what was intended in the original file
        return val - 65536

    return val


def _transcode_frame(
    dataset: Dataset,
    transfer_syntax_uid: str,
    photometric_interpretation: PhotometricInterpretationValues,
) -> bytes:
    """Transcode single frame dataset's pixel data.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Single frame (legacy) dataset whose pixel data should be transcoded.
    transfer_syntax_uid: str
        New transfer syntax.
    photometric_interpretation: highdicom.PhotometricInterpretationValues
        Photometric interpretation to use with the new transfer syntax.

    Returns
    -------
    bytes:
        Pixel data of the input dataset transcoded to the given
        transfer_syntax_uid.

    """
    pixel_array = dataset.pixel_array
    pixel_representation = dataset.get("PixelRepresentation", 0)

    if dataset.PhotometricInterpretation == "MONOCHROME1":
        # Need to do conversion to MONOCHROME2
        if pixel_representation == 0:
            inversion_offset = 2 ** dataset.BitsStored - 1
        else:
            # pixel_representation == 1 (signed integers)
            inversion_offset = -1

        pixel_array = inversion_offset - pixel_array

    return encode_frame(
        array=pixel_array,
        transfer_syntax_uid=transfer_syntax_uid,
        bits_allocated=dataset.BitsAllocated,
        bits_stored=dataset.BitsStored,
        photometric_interpretation=photometric_interpretation,
        pixel_representation=pixel_representation,
        planar_configuration=dataset.get("PlanarConfiguration"),
    )


def _get_dimension_index_sequence_item(
    dimension_index_pointer: int,
    functional_group_pointer: int,
    dimension_description_label: str,
    dimension_organization_uid: str
) -> Dataset:
    """Get an item of the Dimension Index Sequence.

    Parameters
    ----------
    dimension_index_pointer: int
        Tag of the dimension index pointer.
    functional_group_pointer: int
        Tag of the functional group pointer.
    dimension_description_label: str
        Free-text label
    dimension_organization_uid: str
        UID for the dimension organization

    Returns
    -------
    pydicom.Dataset:
        Populated item of the DimensionIndexSequence

    """
    index_ds = Dataset()
    index_ds.DimensionIndexPointer = dimension_index_pointer
    index_ds.FunctionalGroupPointer = functional_group_pointer
    index_ds.DimensionDescriptionLabel = dimension_description_label
    index_ds.DimensionOrganizationUID = dimension_organization_uid

    return index_ds


def _get_allowed_functional_groups(
    modality: str,
    include_enhanced_groups: bool,
) -> set[str]:
    modules = [
        (
            f'legacy-converted-enhanced-{modality}-'
            'image-multi-frame-functional-groups'
        )
    ]
    if include_enhanced_groups:
        modules.append(
            f'enhanced-{modality}-image-multi-frame-functional-groups'
        )

    sequences = set()
    for m in modules:
        tree = construct_module_tree(m)
        sequences.update(
            tree
            ['attributes']
            ['PerFrameFunctionalGroupsSequence']
            ['attributes']
            .keys()
        )

    return sequences


def _get_allowed_image_level_keywords(
    modality: str,
    sop_class_uid: str,
    include_enhanced_groups: bool,
) -> set[str]:
    """Get keywords of attributes allowed at the top level of the dataset.

    Parameters
    ----------
    modality: str
        Modality in the form used in module names ("ct", "mr" or "pet").
    sop_class_uid: str
        SOP Class UID of the Legacy Converted Enhanced image.
    include_enhanced_groups: bool
        Whether to also include attributes allowed in the corresponding
        Enhanced image IOD.

    Returns
    -------
    set[str]:
        Keywords of attributes that may be included at the top level of the
        dataset.

    """
    iod_names = [get_sop_class_iod_map()[sop_class_uid]]
    if include_enhanced_groups:
        iod_names.append(f"enhanced-{modality}-image")

    iod_module_map = get_iod_module_map()
    module_attribute_map = get_module_attribute_map()
    keywords = set()
    for iod_name in iod_names:
        for module in iod_module_map[iod_name]:
            for attr in module_attribute_map[module['key']]:
                if len(attr['path']) == 0:
                    keywords.add(attr['keyword'])

    return keywords


@dataclass
class _AttributeConfig:
    """Configuration for how to copy an attribute to the converted instance.

    Parameters
    ----------
    dest_kw: str
        Keyword where the attribute will be placed.
    src_kws: list[str] | None, optional
        List of source keywords to search for the value to place into the
        destination keyword. If None, the dest_kw is used as the (only) source
        keyword. If a list is provided, the keywords are searched in order
        until a value is found to place into the destination. In this case, the
        ``dest_kw`` is not used as a source keyword unless explicitly specified.
    default_val: Any | None
        Default value to use if attribute is not found in the source dataset.
    defer_copy: bool
        If true, the attribute will not directly be placed into the
        destination, but will still be considered for determining whether all
        required information is present. This is generally used for attributes
        that will be processed by custom logic.

    """

    dest_kw: str
    src_kws: list[str] | None = None
    default_val: Any = None
    defer_copy: bool = False

    def get_source_keywords(self) -> list[str]:
        """Get a list of all potential source keywords."""
        if self.src_kws is not None:
            # Use the src_kws, if specified
            return self.src_kws

        # Otherwise use the destination keyword as the source keyword
        return [self.dest_kw]


class _LegacyConversionRunner:
    """Utility class for running a conversion process.

    This class holds state required by the conversion process but no longer
    needed after the process has concluded.

    """

    def __init__(
        self,
        legacy_datasets: Sequence[Dataset],
        destination: Dataset,
        transfer_syntax_uid: str,
        use_extended_offset_table: bool = False,
        require_volume: bool = False,
        include_dimension_index: bool | None = None,
        include_enhanced_groups: bool = True,
        harmonization_rules: Sequence[HarmonizationRule] | None = None,
        disabled_harmonization_rules: Sequence[str] | None = None,
        use_default_harmonization_rules: bool = True,
        strict: bool = False,
        skip_private_attributes: bool = False,
        workers: int | Executor = 0,
    ) -> None:
        """

        Parameters
        ----------
        legacy_datasets: Sequence[pydicom.Dataset]
            Legacy (single-frame) datasets to be converted.
        destination: pydicom.Dataset
            Existing Legacy Converted Enhanced dataset to copy attributes to.
        transfer_syntax_uid: str, optional
            UID of transfer syntax that should be used for encoding of data
            elements. If ``None``(the default), the transfer syntax of the
            legacy datasets will be used and the frames will not be re-encoded.
            The following compressed transfer syntaxes are supported: JPEG 2000
            Lossless (``"1.2.840.10008.1.2.4.90"``) and JPEG-LS Lossless
            (``"1.2.840.10008.1.2.4.80"``).
        use_extended_offset_table: bool, optional
            Include an extended offset table instead of a basic offset table
            for encapsulated transfer syntaxes. Extended offset tables avoid
            size limitations on basic offset tables, and separate the offset
            table from the pixel data by placing it into metadata. However,
            they may be less widely supported than basic offset tables. This
            parameter is ignored if using a native (uncompressed) transfer
            syntax. The default value may change in a future release.
        require_volume: bool, optional
            Raise an error if the legacy datasets do not form a regularly-spaced
            volume.
        include_dimension_index: bool | None = None, optional
            Whether to include a dimension index within the
            DimensionIndexSequence in the new converted dataset. A dimension
            index describes how the frames are ordered within the instance.
            Including a dimension index also entails sorting the legacy
            datasets according to the index dimension before conversion.
            Including a dimension index is optional according to the standard,
            but generally desirable to help receivers understand the layout of
            the frames.

            When including a dimension index, highdicom will attempt to infer
            suitable dimension indices from the legacy datasets and sort the
            instances accordingly. It will first attempt to use the
            ImagePositionPatient attribute and ImageOrientationPatient to sort
            the slices as a regularly-spaced volume. If this fails, it will
            fall back to sorting by SeriesNumber and InstanceNumber. A further
            parameter to customize this behavior may be added in a future
            release.

            If this parameter is set to ``True``, highdicom will attempt to
            include a dimension index and raise an exception if it fails to
            find a suitable index. If ``None``, the default behavior, it will
            attempt to include a dimension index, but skip it if this process
            fails and fall back to encoding the frames in the order they were
            passed with no index. If ``False``, no attempt will be made to sort
            the datasets, they will be encoded in the order they are passed
            without including a dimension index.
        include_enhanced_groups: bool, optional
            Include multi-frame functional groups that are not part of the
            Legacy Enhanced IOD, but are part of the corresponding Enhanced
            IOD, if information exists in the legacy files to include in them.
            If ``False``, only those groups explicitly included in the Legacy
            Converted IOD are created in the new file, and any attributes that
            do not belong in them are placed into the
            UnassignedSharedConvertedAttributesSequence or
            UnassignedPerFrameConvertedAttributesSequence.
        harmonization_rules: Sequence[highdicom.legacy.HarmonizationRule] | None, optional
            Additional harmonization rules to apply, after the default rules.
        disabled_harmonization_rules: Sequence[str] | None, optional
            Names of harmonization rules (default or additional) to disable.
        use_default_harmonization_rules: bool, optional
            Whether to apply highdicom's default harmonization rules.
        strict: bool, optional
            Whether to use strict requirements on the new converted dataset. If
            True and any attributes required to create a standard-compliant
            Legacy Converted Enhanced instance are missing or inconsistent in
            the legacy source files, an error will be raised. If False, a
            warning will be raised in the same situation and the attribute will
            be skipped in the new Legacy Converted Enhanced file.
        skip_private_attributes: bool, optional
            Whether to skip copying private attributes to the converted file.
        workers: int | concurrent.futures.Executor, optional
            Number of worker processes (or executor object) to use for frame
            compression, if compression or transcoding is needed.

        """  # noqa: E501
        self._destination = destination
        self._legacy_datasets = list(legacy_datasets)
        self._transfer_syntax_uid = transfer_syntax_uid
        self._workers = workers
        self._strict = strict
        self._skip_private_attributes = skip_private_attributes
        self._use_extended_offset_table = use_extended_offset_table
        self._keyword_shared_dict: dict[str, bool] = {}
        self._unused_keywords: set[str] = set()
        self._private_tag_shared_dict: dict[
            tuple[str, BaseTag], tuple[BaseTag, bool]
        ]
        self._dimension_index_values: list[list[int]] | None = None

        modality = {
            LegacyConvertedEnhancedPETImageStorage: "pet",
            LegacyConvertedEnhancedCTImageStorage: "ct",
            LegacyConvertedEnhancedMRImageStorage: "mr",
        }[self._destination.SOPClassUID]

        self._functional_group_rules: list[HarmonizationRule] = []
        self._image_level_rules: list[HarmonizationRule] = []
        self._resolve_harmonization_rules(
            modality=modality,
            include_enhanced_groups=include_enhanced_groups,
            harmonization_rules=harmonization_rules,
            disabled_harmonization_rules=disabled_harmonization_rules,
            use_default_harmonization_rules=use_default_harmonization_rules,
        )
        # Functional group sequences that have been processed, used to add
        # any further sequences that are only populated by rules
        self._processed_sequences: set[str] = set()

        (self._keyword_shared_dict, self._private_tag_shared_dict) = (
            self._find_shared_and_perframe_attributes()
        )
        self._check_attribute_consistency(require_volume)

        self._find_dimension_index(include_dimension_index, require_volume)

        # If pixel data inversion is needed due to monochrome 1/2 conversion,
        # calculate the offset needed during inversion. To convert the value,
        # subtract pixel values from this value. None if no monochrome 1/2
        # conversion is needed
        incoming_pi = self._legacy_datasets[0].PhotometricInterpretation
        self._pixel_inversion_offset: int | None = None
        if incoming_pi == "MONOCHROME1":
            # It is not clear how a "non-trivial" rescale slope and intercept
            # should be handled where there is a monochrome 1 to 2 conversion,
            # so just disallow this. This could be loosened in the future if
            # suitable logic can be found
            if any(
                ds.get("RescaleIntercept", 0) != 0 or
                ds.get("RescaleSlope", 1) != 1
                for ds in self._legacy_datasets
            ):
                raise ValueError(
                    "These datasets require conversion from MONOCHROME1 to "
                    "MONOCHROME2, but contain a non-trivial RescaleSlope "
                    "or RescaleIntercept that cannot be converted."
                )

            # Need to do conversion to MONOCHROME2
            bits_stored = self._legacy_datasets[0].BitsStored
            pixel_representation = self._legacy_datasets[0].get(
                "PixelRepresentation", 0
            )

            if pixel_representation == 0:
                self._pixel_inversion_offset = 2 ** bits_stored - 1
            else:
                # pixel_representation == 1 (signed integers)
                self._pixel_inversion_offset = -1

        # List of attributes that should never be placed into the
        # UnassignedPerFrameConvertedAttributesSequence or
        # UnassignedSharedConvertedAttributesSequence
        excluded_keywords = [
            *_CONSISTENT_KEYWORDS,
            "PixelData",
            "SeriesInstanceUID",
            "AcquisitionDate",
            "AcquisitionTime",
            "AcquisitionDateTime",
            "ImageType",
            "SeriesDescription",
            "NumberOfSlices",
            "NumberOfFrames",
            "ImagesInAcquisition",
        ]
        self._unused_keywords = {
            kw for kw in self._keyword_shared_dict
            if kw not in excluded_keywords
        }

        # The name of the "Enhanced X Image" module within the IOD being
        # created
        enhanced_image_module_name = {
            LegacyConvertedEnhancedPETImageStorage: "enhanced-pet-image",
            LegacyConvertedEnhancedCTImageStorage: "enhanced-ct-image",
            LegacyConvertedEnhancedMRImageStorage: "enhanced-mr-image",
        }[self._destination.SOPClassUID]

        # Attribute configs specific to the above module
        # created
        enhanced_image_module_attribute_configs = {
            LegacyConvertedEnhancedPETImageStorage: [],
            LegacyConvertedEnhancedCTImageStorage: [],
            LegacyConvertedEnhancedMRImageStorage: [
                _AttributeConfig(
                    "ResonantNucleus",
                    src_kws=["ResonantNucleus", "ImagedNucleus"],
                ),
            ],
        }[self._destination.SOPClassUID]

        self._add_module("patient")
        self._add_module("clinical-trial-subject")
        self._add_module(
            "general-study",
            skip_attributes=[
                "StudyInstanceUID",
                "RequestingService",
            ],
        )
        self._add_module(
            "patient-study",
            skip_attributes=["ReasonForVisit", "ReasonForVisitCodeSequence"],
        )
        self._add_module("clinical-trial-study")
        self._add_module(
            "general-series",
            skip_attributes=[
                "SeriesInstanceUID",
                "SeriesNumber",
                "SeriesDescription",
                "SmallestPixelValueInSeries",
                "LargestPixelValueInSeries",
                "PerformedProcedureStepEndDate",
                "PerformedProcedureStepEndTime",
                "BodyPartExamined",
                "Laterality",
            ],
        )
        self._add_module("clinical-trial-series")
        self._add_module(
            "general-equipment",
            skip_attributes=[
                "InstitutionalDepartmentTypeCodeSequence",
                "PixelPaddingValue",
            ],
        )
        self._add_module("frame-of-reference")
        self._add_module(
            "sop-common",
            skip_attributes=[
                "SOPClassUID",
                "SOPInstanceUID",
                "InstanceNumber",
                "EncryptedAttributesSequence",
                "MACParametersSequence",
                "DigitalSignaturesSequence",
                "InstanceCreationDate",
                "InstanceCreationTime",
            ],
        )
        self._add_module(
            enhanced_image_module_name,
            attribute_configs=[
                _AttributeConfig("VolumetricProperties", default_val="VOLUME"),
                _AttributeConfig(
                    "VolumeBasedCalculationTechnique",
                    default_val="NONE",
                ),
                _AttributeConfig(
                    "PixelPresentation",
                    default_val=(
                        "COLOR"
                        if self._legacy_datasets[0].SamplesPerPixel == 3
                        else "MONOCHROME"
                    ),
                ),
                _AttributeConfig(
                    "PresentationLUTShape",
                    src_kws=[],
                    default_val="IDENTITY",
                ),
                _AttributeConfig(
                    "ContentQualification",
                    default_val="RESEARCH",
                ),
                # Modality-spcific configs
                *enhanced_image_module_attribute_configs,
            ],
            skip_attributes=[
                "ImageType",
                "AcquisitionDateTime",
                "ReferencedWaveformSequence",
                "ReferencedImageEvidenceSequence",
                "AcquisitionNumber",
                "InstanceNumber",
                "ImageComments",
                "BurnedInAnnotation",
                "RecognizableVisualFeatures",
                "LossyImageCompression",
                "LossyImageCompressionRatio",
                "IconImageSequence",
            ],
            custom_logic_callback=self._common_enhanced_image_custom_logic,
        )
        self._add_module(
            "image-pixel",
            skip_attributes=[
                "ColorSpace",
                "PixelDataProviderURL",
                "ExtendedOffsetTable",
                "ExtendedOffsetTableLengths",
                "SmallestImagePixelValue",
                "LargestImagePixelValue",
                "PixelPaddingRangeLimit",
                "PhotometricInterpretation",
                "PixelData",
            ],
        )
        self._add_module(
            "acquisition-context",
            attribute_configs=[
                _AttributeConfig("AcquisitionContextSequence", default_val=[])
            ],
        )

        if (
            self._destination.SOPClassUID !=
            LegacyConvertedEnhancedPETImageStorage
        ):
            self._add_module("contrast-bolus")

        if include_enhanced_groups and (
            self._destination.SOPClassUID ==
            LegacyConvertedEnhancedMRImageStorage
        ):
            # The MR Pulse Sequence Module is not part of the Legacy
            # Converted Enhanced MR Image IOD, but is part of the Enhanced
            # MR Image IOD, so is included along with the other "enhanced"
            # attributes
            self._add_module(
                "mr-pulse-sequence",
                attribute_configs=[
                    _AttributeConfig(
                        "PulseSequenceName",
                        src_kws=["PulseSequenceName", "SequenceName"],
                    ),
                    _AttributeConfig("MRAcquisitionType"),
                ],
            )

        self._destination.SharedFunctionalGroupsSequence = [Dataset()]
        self._destination.PerFrameFunctionalGroupsSequence = [
            Dataset() for _ in range(len(self._legacy_datasets))
        ]

        self._frame_type_seq_kw = {
            LegacyConvertedEnhancedMRImageStorage: "MRImageFrameTypeSequence",
            LegacyConvertedEnhancedCTImageStorage: "CTImageFrameTypeSequence",
            LegacyConvertedEnhancedPETImageStorage: "PETFrameTypeSequence",
        }[self._destination.SOPClassUID]

        # Frame VOI LUT is required for CT and PET, but for PET no values are
        # required in the legacy datasets. Need to set a default value to use
        # in this case. Ideally we would not need to decode pixel data to do
        # this, so just assume values take the full allocated range. Do not
        # apply these defaults in MR, because there it is better to omit the
        # attributes
        default_window_width = None
        default_window_center = None
        if (
            self._destination.SOPClassUID !=
            LegacyConvertedEnhancedMRImageStorage
        ):
            twos_complement = self._legacy_datasets[0].PixelRepresentation == 1
            bits_stored = self._legacy_datasets[0].BitsStored
            default_window_width = 2 ** bits_stored
            if twos_complement:
                default_window_center = 0
            else:
                default_window_center = 2 ** (bits_stored - 1)

        self._add_functional_group(
            "DerivationImageSequence",
            [_AttributeConfig("SourceImageSequence")],
            optional_attributes=[
                _AttributeConfig("DerivationDescription"),
                _AttributeConfig("DerivationCodeSequence"),
            ],
            required=False,
        )
        self._add_functional_group(
            self._frame_type_seq_kw,
            [
                _AttributeConfig(
                    "FrameType",
                    src_kws=["ImageType"],
                    defer_copy=True,  # handled in callback
                ),
                _AttributeConfig(
                    "PixelPresentation",
                    src_kws=[],
                    default_val="MONOCHROME",
                ),
                _AttributeConfig(
                    "VolumetricProperties",
                    src_kws=[],
                    default_val="VOLUME",  # TODO check
                ),
                _AttributeConfig(
                    "VolumeBasedCalculationTechnique",
                    src_kws=[],
                    default_val="NONE",
                ),
            ],
            custom_logic_callback=self._frame_type_custom_logic,
        )

        if self._check_frame_anatomy_condition():
            self._add_functional_group(
                "FrameAnatomySequence",
                [
                    _AttributeConfig(
                        "AnatomicRegionSequence",
                        ["AnatomicRegionSequence", "BodyPartExamined"],
                        defer_copy=True,  # handle this in callback
                    ),
                ],
                optional_attributes=[
                    _AttributeConfig("PrimaryAnatomicStructureSequence"),
                ],
                custom_logic_callback=self._frame_anatomy_custom_logic,
                required=False,
            )
        elif self._keyword_shared_dict.get("BodyPartExamined", False):
            # Add the unrecognized BodyPartExamined to the base dataset
            self._destination.BodyPartExamined = (
                self._legacy_datasets[0].BodyPartExamined
            )

        self._add_functional_group(
            "FrameContentSequence",
            [],
            optional_attributes=[
                _AttributeConfig(
                    "FrameAcquisitionNumber",
                    ["AcquisitionNumber"],
                ),
                _AttributeConfig(
                    "FrameAcquisitionDuration",
                    src_kws=["AcquisitionDuration", "ActualFrameDuration"]
                ),
                _AttributeConfig("TemporalPositionIndex"),
                _AttributeConfig(
                    "FrameComments",
                    src_kws=["ImageComments"]
                ),
            ],
            custom_logic_callback=self._frame_content_custom_logic,
            can_be_shared=False,
            required=True,
        )
        self._add_functional_group(
            "PlanePositionSequence",
            [_AttributeConfig("ImagePositionPatient")],
        )
        self._add_functional_group(
            "PlaneOrientationSequence",
            [_AttributeConfig("ImageOrientationPatient")],
        )
        self._add_functional_group(
            "ConversionSourceAttributesSequence",
            [
                _AttributeConfig(
                    "ReferencedSOPClassUID",
                    src_kws=["SOPClassUID"]
                ),
                _AttributeConfig(
                    "ReferencedSOPInstanceUID",
                    src_kws=["SOPInstanceUID"]
                ),
            ],
            can_be_shared=False,
        )
        self._add_functional_group(
            "PixelMeasuresSequence",
            [
                _AttributeConfig(
                    "PixelSpacing",
                    src_kws=["PixelSpacing", "ImagerPixelSpacing"],
                ),
                _AttributeConfig("SliceThickness"),
            ],
        )
        self._add_functional_group(
            "FrameVOILUTSequence",
            [
                _AttributeConfig(
                    "WindowWidth",
                    default_val=default_window_width,
                ),
                _AttributeConfig(
                    "WindowCenter",
                    default_val=default_window_center,
                ),
            ],
            optional_attributes=[
                _AttributeConfig("WindowCenterWidthExplanation"),
                _AttributeConfig("VOILUTFunction"),
            ],
            custom_logic_callback=self._frame_voi_lut_custom_logic,
        )
        # Pixel Value Transformation is technically optional for MR, but we
        # will populate with 0/1 rescale anyway for consistency
        self._add_functional_group(
            "PixelValueTransformationSequence",
            [
                _AttributeConfig("RescaleSlope", default_val=1),
                _AttributeConfig("RescaleIntercept", default_val=0),
            ],
            optional_attributes=[
                _AttributeConfig("RescaleType"),
            ],
            custom_logic_callback=(
                self._pixel_value_transformation_custom_logic
            ),
        )
        self._add_functional_group(
            "CardiacSynchronizationSequence",
            [
                # It is an approximation to assume that the legacy trigger
                # time (relative to the echo peak in MR, or the start of data
                # acquisition in PET) corresponds to the frame reference
                # datetime
                _AttributeConfig(
                    "NominalCardiacTriggerDelayTime",
                    src_kws=["TriggerTime"],
                ),
            ],
            optional_attributes=[
                _AttributeConfig(
                    "RRIntervalTimeNominal",
                    src_kws=["NominalInterval"],
                ),
                _AttributeConfig("HeartRate"),
                _AttributeConfig("LowRRValue"),
                _AttributeConfig("HighRRValue"),
                _AttributeConfig("IntervalsAcquired"),
                _AttributeConfig("IntervalsRejected"),
            ],
            custom_logic_callback=self._cardiac_synchronization_custom_logic,
            required=False,
        )

        if self._destination.SOPClassUID in (
            LegacyConvertedEnhancedCTImageStorage,
            LegacyConvertedEnhancedPETImageStorage,
        ):
            self._add_functional_group(
                "IrradiationEventIdentificationSequence",
                [_AttributeConfig("IrradiationEventUID")],
                required=False,
            )

        if include_enhanced_groups:
            if (
                self._destination.SOPClassUID ==
                LegacyConvertedEnhancedCTImageStorage
            ):
                self._add_functional_group(
                    "CTAcquisitionDetailsSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("DataCollectionDiameter"),
                        _AttributeConfig("GantryDetectorTilt"),
                        _AttributeConfig("TableHeight"),
                        _AttributeConfig("RotationDirection"),
                        _AttributeConfig("RevolutionTime"),
                        _AttributeConfig("SingleCollimationWidth"),
                        _AttributeConfig("TotalCollimationWidth"),
                    ],
                    required=False,
                )
                self._add_functional_group(
                    "CTReconstructionSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("ReconstructionDiameter"),
                        _AttributeConfig("ConvolutionKernel"),
                    ],
                    required=False,
                )
                self._add_functional_group(
                    "CTPositionSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("DataCollectionCenterPatient"),
                        _AttributeConfig("ReconstructionTargetCenterPatient"),
                    ],
                    required=False,
                )
                self._add_functional_group(
                    "CTXRayDetailsSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("KVP"),
                        _AttributeConfig("FilterType"),
                        _AttributeConfig("FocalSpots"),
                        _AttributeConfig("FilterMaterial"),
                        _AttributeConfig("CalciumScoringMassFactorPatient"),
                        _AttributeConfig("CalciumScoringMassFactorDevice"),
                        _AttributeConfig("EnergyWeightingFactor"),
                    ],
                    required=False,
                )
                self._add_functional_group(
                    "CTExposureSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig(
                            "ExposureTimeInms",
                            src_kws=["ExposureTimeInms", "ExposureTime"]
                        ),
                        _AttributeConfig(
                            "XRayTubeCurrentInmA",
                            src_kws=["XRayTubeCurrent", "XRayTubeCurrentInmA"],
                        ),
                        _AttributeConfig("ExposureInmAs"),
                        _AttributeConfig("ImageAndFluoroscopyAreaDoseProduct"),
                        _AttributeConfig("WaterEquivalentDiameter"),
                        _AttributeConfig(
                            "WaterEquivalentDiameterCalculationMethodCodeSequence"  # noqa: E501
                        ),
                        _AttributeConfig("ExposureModulationType"),
                        _AttributeConfig("CTDIvol"),
                        _AttributeConfig("CTDIPhantomTypeCodeSequence"),
                    ],
                    custom_logic_callback=(
                        self._ct_exposure_custom_logic
                    ),
                    required=False,
                )
                self._add_functional_group(
                    "CTGeometrySequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("DistanceSourceToDetector")
                    ],
                    required=False,
                )
                self._add_functional_group(
                    "CTTableDynamicsSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("TableSpeed"),
                        _AttributeConfig("TableFeedPerRotation"),
                        _AttributeConfig("SpiralPitchFactor"),
                    ],
                    required=False,
                )

                self._copy_existing_sequence_to_functional_groups(
                    "CTAdditionalXRaySourceSequence"
                )
                self._copy_existing_sequence_to_functional_groups(
                    "MultienergyCTCharacteristicsSequence"
                )
                self._copy_existing_sequence_to_functional_groups(
                    "MultienergyCTProcessingSequence"
                )

            if (
                self._destination.SOPClassUID ==
                LegacyConvertedEnhancedMRImageStorage
            ):
                self._add_functional_group(
                    "MRFOVGeometrySequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("PercentSampling"),
                        _AttributeConfig("PercentPhaseFieldOfView"),
                        _AttributeConfig("InPlanePhaseEncodingDirection"),
                        _AttributeConfig("AcquisitionMatrix", defer_copy=True),
                    ],
                    required=False,
                    custom_logic_callback=self._mr_fov_geometry_custom_logic,
                )
                self._add_functional_group(
                    "MRAveragesSequence",
                    [],
                    optional_attributes=[_AttributeConfig("NumberOfAverages")],
                    required=False,
                )
                self._add_functional_group(
                    "MRTransmitCoilSequence",
                    [],
                    optional_attributes=[_AttributeConfig("TransmitCoilName")],
                    required=False,
                )
                self._add_functional_group(
                    "MRTimingAndRelatedParametersSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("RepetitionTime"),
                        _AttributeConfig("EchoTrainLength"),
                        _AttributeConfig("FlipAngle"),
                        _AttributeConfig("GradientOutput", src_kws=["dBdt"]),
                        _AttributeConfig("SAR", defer_copy=True),
                    ],
                    custom_logic_callback=self._mr_timing_custom_logic,
                    required=False,
                )
                self._add_functional_group(
                    "MRImagingModifierSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("PixelBandwidth"),
                        # It is an approximation to assume that the
                        # transmitter frequency is the imaging frequency
                        _AttributeConfig(
                            "TransmitterFrequency",
                            src_kws=[
                                "TransmitterFrequency",
                                "ImagingFrequency",
                            ],
                        ),
                    ],
                    required=False,
                )
                self._add_functional_group(
                    "MRReceiveCoilSequence",
                    [],
                    optional_attributes=[_AttributeConfig("ReceiveCoilName")],
                    required=False,
                )
                self._add_functional_group(
                    "MREchoSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig(
                            "EffectiveEchoTime",
                            src_kws=["EffectiveEchoTime", "EchoTime"],
                        ),
                    ],
                    required=False,
                )
                self._add_functional_group(
                    "MRModifierSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig(
                            "InversionTimes",
                            src_kws=["InversionTimes", "InversionTime"],
                        ),
                    ],
                    required=False,
                )

            if (
                self._destination.SOPClassUID ==
                LegacyConvertedEnhancedPETImageStorage
            ):
                self._add_functional_group(
                    "PETReconstructionSequence",
                    [],
                    optional_attributes=[
                        _AttributeConfig("ReconstructionDiameter")
                    ],
                    required=False,
                )
                self._add_functional_group(
                    "PETFrameAcquisitionSequence",
                    [],
                    optional_attributes=[_AttributeConfig("TableHeight")],
                    required=False,
                )

        # Functional grops where entire existing sequences are copied from the
        # source image
        self._copy_existing_sequence_to_functional_groups(
            "ReferencedImageSequence"
        )
        self._copy_existing_sequence_to_functional_groups(
            "RealWorldValueMappingSequence"
        )

        # Functional groups that are only populated by harmonization rules,
        # and image-level harmonization rules
        self._add_harmonization_only_functional_groups()
        self._apply_image_level_harmonization_rules()

        # Miscellaneous other tasks
        self._add_series_description()
        self._add_dimension_index_values()
        self._add_image_type()
        self._add_largest_smallest_pixel_value()
        self._add_common_instance_reference()
        self._add_unassigned_attributes()
        self._copy_pixel_data()

    def _resolve_harmonization_rules(
        self,
        modality: str,
        include_enhanced_groups: bool,
        harmonization_rules: Sequence[HarmonizationRule] | None,
        disabled_harmonization_rules: Sequence[str] | None,
        use_default_harmonization_rules: bool,
    ) -> None:
        """Determine which harmonization rules to apply.

        Default rules are followed by the user-provided rules, so that
        user-provided rules take precedence where both set the same attribute.

        Parameters
        ----------
        modality: str
            Modality in the form used in module names ("ct", "mr" or "pet").
        include_enhanced_groups: bool
            Whether attributes of the Enhanced IOD may be included.
        harmonization_rules: Sequence[highdicom.legacy.HarmonizationRule] | None
            Additional user-provided rules.
        disabled_harmonization_rules: Sequence[str] | None
            Names of rules to disable.
        use_default_harmonization_rules: bool
            Whether to use the default rules.

        """  # noqa: E501
        dicom_modality = {"ct": "CT", "mr": "MR", "pet": "PT"}[modality]
        default_rules = get_default_harmonization_rules(dicom_modality)
        user_rules = list(harmonization_rules or [])
        disabled = set(disabled_harmonization_rules or [])

        for rule in user_rules:
            if not isinstance(rule, HarmonizationRule):
                raise TypeError(
                    "Items of 'harmonization_rules' must be of type "
                    "highdicom.legacy.HarmonizationRule."
                )

        # Names must be unique across all rules in use (including disabled
        # default rules), so that each disabled name refers to a single rule
        if not use_default_harmonization_rules:
            default_rules = []
        names = {r.name for r in default_rules}
        for rule in user_rules:
            if rule.name in names:
                raise ValueError(
                    f"Harmonization rule name '{rule.name}' is used by more "
                    "than one rule. To replace a default rule, disable it "
                    "using the 'disabled_harmonization_rules' parameter and "
                    "give the replacement rule a different name."
                )
            names.add(rule.name)

        # Disabling a default rule when default rules are not used is not
        # a mistake, so only warn for names that match no rule at all
        known_names = names | {
            r.name for r in get_default_harmonization_rules(dicom_modality)
        }
        for name in sorted(disabled - known_names):
            logger.warning(
                f"Disabled harmonization rule '{name}' does not match the "
                "name of any harmonization rule and will be ignored."
            )

        default_rules = [r for r in default_rules if r.name not in disabled]
        user_rules = [r for r in user_rules if r.name not in disabled]

        allowed_func_groups = _get_allowed_functional_groups(
            modality,
            include_enhanced_groups=include_enhanced_groups,
        )
        allowed_image_level_keywords = _get_allowed_image_level_keywords(
            modality,
            self._destination.SOPClassUID,
            include_enhanced_groups=include_enhanced_groups,
        )

        for rules, is_default in [(default_rules, True), (user_rules, False)]:
            for rule in rules:
                if rule.destination_sequence_keyword is None:
                    allowed = (
                        rule.destination_keyword in
                        allowed_image_level_keywords
                    )
                    destination = rule.destination_keyword
                else:
                    allowed = (
                        rule.destination_sequence_keyword in
                        allowed_func_groups
                    )
                    destination = rule.destination_sequence_keyword

                if not allowed:
                    if is_default:
                        # Expected, e.g. if the rule populates an attribute
                        # that is only part of the Enhanced IOD
                        logger.debug(
                            f"Skipping harmonization rule '{rule.name}' "
                            f"because '{destination}' is not permitted in "
                            "the converted image."
                        )
                        continue
                    raise ValueError(
                        f"Harmonization rule '{rule.name}' uses a "
                        f"destination that is not permitted in the "
                        f"converted image: '{destination}'."
                    )

                if rule.destination_sequence_keyword is None:
                    self._image_level_rules.append(rule)
                else:
                    self._functional_group_rules.append(rule)

    def _evaluate_harmonization_rule(
        self,
        rule: HarmonizationRule,
        source: Dataset,
    ) -> Any:
        """Evaluate a harmonization rule for a single legacy dataset.

        Parameters
        ----------
        rule: highdicom.legacy.HarmonizationRule
            Rule to evaluate.
        source: pydicom.Dataset
            Legacy dataset.

        Returns
        -------
        Any:
            Value for the destination attribute, or None if the rule does not
            apply to this dataset (because any source attribute is absent or
            empty, or because the mapping returned None).

        """
        params = []
        for t in rule.source_tags:
            if t.is_private:
                if self._skip_private_attributes:
                    return None
                # Find the location of the private block in this dataset,
                # since it may differ between datasets
                try:
                    block = source.private_block(
                        t.group,
                        cast(str, rule.private_creator_name),
                    )
                except KeyError:
                    return None
                location_tag = block.get_tag(t.element & 0xFF)
            else:
                location_tag = t

            # Treat empty values as absent
            if location_tag not in source or source[location_tag].is_empty:
                return None
            params.append(source[location_tag].value)

        if rule.mapping is None:
            return params[0]
        return rule.mapping(*params)

    @staticmethod
    def _set_harmonized_value(
        destination: Dataset,
        rule: HarmonizationRule,
        value: Any,
    ) -> None:
        """Set the result of a harmonization rule in a dataset.

        Parameters
        ----------
        destination: pydicom.Dataset
            Dataset in which to set the value.
        rule: highdicom.legacy.HarmonizationRule
            Rule that produced the value.
        value: Any
            Value to set.

        """
        kw = rule.destination_keyword
        if kw in destination and destination[kw].value != value:
            logger.debug(
                f"Harmonization rule '{rule.name}' overwrites the existing "
                f"value of '{kw}'."
            )
        setattr(destination, kw, value)

    def _add_harmonization_only_functional_groups(self) -> None:
        """Add functional groups only populated by harmonization rules.

        These are functional groups that are the destination of a
        harmonization rule but are not otherwise populated during conversion.

        """
        sequence_names = []
        for rule in self._functional_group_rules:
            seq = cast(str, rule.destination_sequence_keyword)
            if seq not in self._processed_sequences and seq not in (
                sequence_names
            ):
                sequence_names.append(seq)

        for seq in sequence_names:
            self._add_functional_group(seq, [], required=False)

    def _apply_image_level_harmonization_rules(self) -> None:
        """Apply harmonization rules whose destination is the top level.

        Since these attributes apply to the entire image, a value is only set
        if the rule produces the same value for every legacy dataset.

        """
        for rule in self._image_level_rules:
            values = [
                self._evaluate_harmonization_rule(rule, ds)
                for ds in self._legacy_datasets
            ]
            if values[0] is None:
                continue
            if any(v != values[0] for v in values[1:]):
                logger.debug(
                    f"Harmonization rule '{rule.name}' is not applied "
                    "because it does not produce the same value for all "
                    "legacy datasets."
                )
                continue
            self._set_harmonized_value(self._destination, rule, values[0])

    def _find_shared_and_perframe_attributes(
        self,
    ) -> tuple[
        dict[str, bool],
        dict[tuple[str, BaseTag], tuple[BaseTag, bool]]
    ]:
        """Find attributes present in any dataset and whether they are shared.

        Returns
        -------
        keyword_shared_dict: dict[str, bool]
            Dictionary whose keys include all (standard) keywords present in
            any dataset. The corresponding value is a boolean that indicates
            whether that tag is consistent (in presence and value) across all
            datasets.
        private_tag_shared_dict: dict[tuple[str, pydicom.BaseTag], tuple[pydicom.BaseTag, bool]]
            Dictionary whose keys are "normalized" private tag present in any
            dataset. The normalized tag consists of a tuple containing the
            private creator str and a bitmasked version of the tag that removes
            the bits indicating the specific location the tag was placed in
            this dataset. This combination should be consistent across datasets
            even if conflicting sets of private tags led to some tags being
            moved to higher tags.

            The corresponding value is a tuple containing the original
            (unnormalized) tag and boolean that indicates whether that tag is
            consistent (in presence, value and location) across all datasets.

        """  # noqa: E501
        standard_values_by_keyword: dict[str, list[Any]] = defaultdict(list)
        private_values_by_creator_tag: dict[
            tuple[str, BaseTag, BaseTag], list[Any]
        ] = defaultdict(list)
        for ds in self._legacy_datasets:
            for e in ds:
                if (
                    not _istag_file_meta_information_group(e.tag) and not
                    _istag_repeating_group(e.tag) and not
                    _istag_group_length(e.tag) and
                    e.tag != 0x7FE0_0010  # PixelData
                ):
                    if e.tag.is_private and not self._skip_private_attributes:
                        if not e.tag.is_private_creator:
                            private_values_by_creator_tag[
                                (*_normalize_private_tag(e.tag, ds), e.tag)
                            ].append(e.value)
                    else:
                        kw = keyword_for_tag(e.tag)
                        standard_values_by_keyword[kw].append(e.value)

        keyword_shared_dict = {
            kw: (
                len(values) == len(self._legacy_datasets) and
                all(v == values[0] for v in values)
            )
            for kw, values in standard_values_by_keyword.items()
        }

        private_tag_shared_dict = {
            (c, n): (
                t,
                (
                    len(vals) >= 1 and
                    len(vals) == len(self._legacy_datasets) and
                    all(v == vals[0] for v in vals)
                )
            )
            for (c, n, t), vals in private_values_by_creator_tag.items()
        }

        return keyword_shared_dict, private_tag_shared_dict

    def _check_attribute_consistency(
        self,
        require_volume: bool = False,
    ) -> None:
        """Check whether a list of instances is valid for legacy conversion.

        Checks that a specified list of attributes is consistent for all
        provided datasets.

        Parameters
        ----------
        require_volume: bool, optional
            If True, require that the orientations, slice thickness, and pixel
            spacings of all instances are the same.

        Raises
        ------
        ValueError:
            If the legacy datasets have inconsistencies in attributes that are
            required to be consistent.

        """
        # List of attributes that must be consistent across instances for the
        # conversion to be valid
        consistent_attributes = _CONSISTENT_KEYWORDS.copy()

        inconsistencies = []

        for attr in consistent_attributes:
            if not self._keyword_shared_dict.get(attr, True):
                inconsistencies.append(attr)

        if len(inconsistencies) > 0:
            inconsistencies_str = ", ".join(inconsistencies)
            raise ValueError(
                "The legacy instances provided are not a valid source for a "
                "legacy conversion because the presence and/or values of the "
                "following attribute(s) is not consistent across instances: "
                f"{inconsistencies_str}."
            )

        if require_volume:
            volume_attributes = [
                "ImageOrientationPatient",
                "PixelSpacing",
                "SliceThickness",
                "SeriesInstanceUID",
            ]

            inconsistencies = []

            for attr in volume_attributes:
                if not self._keyword_shared_dict.get(attr, True):
                    inconsistencies.append(attr)

            if len(inconsistencies) > 0:
                inconsistencies_str = ", ".join(inconsistencies)
                raise ValueError(
                    "The legacy instances do not represent a regularly-spaced "
                    "volume because the values of the following attribute(s) "
                    "are not consistent across instances: "
                    f"{inconsistencies_str}."
                )

        # Additionally check transfer syntex UID
        for ds in self._legacy_datasets:
            if (
                ds.file_meta.TransferSyntaxUID !=
                self._legacy_datasets[0].file_meta.TransferSyntaxUID
            ):
                raise ValueError(
                    "Legacy instances have inconsistent transfer syntaxes."
                )

        # Further check that no duplicates were passed
        sop_instance_uids = {ds.SOPInstanceUID for ds in self._legacy_datasets}
        if len(sop_instance_uids) < len(self._legacy_datasets):
            raise ValueError(
                "Duplicate SOP Instance UIDs found in input datasets."
            )

    def _find_dimension_index(
        self,
        include_dimension_index: bool | None,
        require_volume: bool,
    ) -> None:
        """Find a dimension index and sort datasets according to it.

        Currently, this tries to sort spatially, and if this fails falls back
        to SeriesNumber and InstanceNumber. There is scope to make this more
        general in the future.

        Parameters
        ----------
        include_dimension_index: bool | None
            Whether to include a dimension index.
        require_volume: bool
            Whether to require that the converted dataset be a simple volume

        """
        self._volume_spacing, position_indices = get_series_volume_positions(
            self._legacy_datasets,
        )

        if require_volume and self._volume_spacing is None:
            raise ValueError(
                "Legacy datasets are not a regularly-spaced set of frames."
            )

        if (
            include_dimension_index is not None and
            not include_dimension_index
        ):
            return

        dimension_index_datasets = []
        dim_org_uid = hd_UID()

        if self._volume_spacing is not None and position_indices is not None:
            # This is a volume, so we will use ImagePositionPatient the
            # dimension index

            # Sort the dataset spatially using the pre-calculated index
            self._legacy_datasets = [
                self._legacy_datasets[i] for i in np.argsort(position_indices)
            ]
            self._dimension_index_values = [
                [i] for i in range(1, len(self._legacy_datasets) + 1)
            ]

            dimension_index_datasets.append(
                _get_dimension_index_sequence_item(
                    0x0020_0032,  # ImagePositionPatient
                    0x0020_9113,  # PlanePositionSequence
                    "Image Position Patient",
                    dim_org_uid
                )
            )
            self._destination.DimensionOrganizationType = "3D"
        else:
            # Datasets are not a volume, try sorting by instance number and
            # series number
            multiple_series = not self._keyword_shared_dict["SeriesInstanceUID"]
            have_instance_number = all(
                hasattr(ds, "InstanceNumber") for ds in self._legacy_datasets
            )
            have_series_number = all(
                hasattr(ds, "SeriesNumber") for ds in self._legacy_datasets
            )

            if multiple_series:
                if have_instance_number and have_series_number:
                    values = np.array(
                        [
                            [int(ds.SeriesNumber), int(ds.InstanceNumber)]
                            for ds in self._legacy_datasets
                        ]
                    )
                    _, sort_index = np.unique(values, axis=0, return_index=True)

                    # Only use as a dimension index if combinations of series
                    # number and instance number are unique
                    if len(sort_index) == len(values):
                        self._legacy_datasets = [
                            self._legacy_datasets[i] for i in sort_index
                        ]

                        _, series_ind = np.unique(
                            values[:, 0],
                            return_inverse=True,
                        )
                        _, ins_ind = np.unique(
                            values[:, 1],
                            return_inverse=True,
                        )

                        dim_val_arr = np.stack(
                            [series_ind[sort_index], ins_ind[sort_index]],
                            axis=-1
                        ) + 1

                        self._dimension_index_values = dim_val_arr.tolist()

                        dimension_index_datasets.append(
                            _get_dimension_index_sequence_item(
                                0x0020_0011,  # SeriesNumber
                                0x0020_9171,  # UnassignedPerFrame...
                                "Series Number of converted legacy instance",
                                dim_org_uid
                            )
                        )
                        dimension_index_datasets.append(
                            _get_dimension_index_sequence_item(
                                0x0020_0013,  # InstanceNumber
                                0x0020_9171,  # UnassignedPerFrame...
                                "Instance Number of converted legacy instance",
                                dim_org_uid
                            )
                        )
            else:
                if have_instance_number:

                    # Only use an index if instance numbers are unique
                    instance_numbers = [
                        ds.InstanceNumber for ds in self._legacy_datasets
                    ]

                    if len(set(instance_numbers)) == len(self._legacy_datasets):
                        self._legacy_datasets = sorted(
                            self._legacy_datasets,
                            key=lambda ds: int(ds.InstanceNumber)
                        )
                        self._dimension_index_values = [
                            [i]
                            for i in range(1, len(self._legacy_datasets) + 1)
                        ]

                        dimension_index_datasets.append(
                            _get_dimension_index_sequence_item(
                                0x0020_0013,  # InstanceNumber
                                0x0020_9171,  # UnassignedPerFrame...
                                "Instance Number of converted legacy instance",
                                dim_org_uid
                            )
                        )

        if self._dimension_index_values is None:
            if (
                include_dimension_index is not None and
                include_dimension_index
            ):
                raise RuntimeError(
                    "Cannot determine a suitable dimension index to sort "
                    "the legacy instances frames."
                )
        else:
            self._destination.DimensionIndexSequence = dimension_index_datasets
            dim_org_ds = Dataset()
            dim_org_ds.DimensionOrganizationUID = dim_org_uid
            self._destination.DimensionOrganizationSequence = [dim_org_ds]

    def _mark_keyword_used(self, kw: str) -> None:
        """Record that a keyword in the source files has been used.

        Parameters
        ----------
        kw: str
            Attribute keyword to mark as used.

        """
        if kw in self._unused_keywords:
            self._unused_keywords.remove(kw)

    def _add_module(
        self,
        module_name: str,
        attribute_configs: list[_AttributeConfig] | None = None,
        skip_attributes: list[str] | None = None,
        custom_logic_callback: Callable[[], None] | None = None,
    ) -> None:
        """Add module to the destination dataset.

        Parameters
        ----------
        module_name: str
            Name of the module (in highdicom's module list). This format uses
            lower case and hyphens to separate words, e.g. "general-series".
        attribute_configs: list[highdicom.legacy.sop._AttributeConfig] | None
            Attribute-level configurations. Configurations are only required for
            attributes that deviate from the default behavior.
        skip_attributes: list[str] | None
            List of attributes to skip.
        custom_logic_callback: Callable[[], None] | None
            Callback implementing custom logic to call after the other
            parameters have been copied. Takes no parameters and has no return
            value.

        """
        module_usage = get_module_usage(
            module_name,
            self._destination.SOPClassUID
        )
        if skip_attributes is None:
            skip_attributes = []
        if attribute_configs is None:
            attribute_configs = []

        ref_dataset = self._legacy_datasets[0]
        module_tree = construct_module_tree(module_name)

        def iter_attribute_configs(
            only_required: bool = False,
        ) -> Generator[
            tuple[
                str,
                AttributeTypeValues,
                str | None,
                bool,
                Any,
                bool,
            ],
            None,
            None,
        ]:
            """Loop over attributes in this module.

            Parameters
            ----------
            only_required: bool
                Only yield required (type 1, excluding type 1C) attributes. If
                False, return all attributes regardless of usage type.

            Yields
            ------
            dest_kw: str
                Destination keyword.
            usage_type: AttributeTypeValues
                Usage type (required, conditional, optional etc).
            src_kw: str | None
                Keyword in the source legacy files in which data is found, if
                ``None``, no relevant attribute was found in the legacy
                datasets (but there may still be a default value). str | None
            is_shared: bool
                Whether the attribute is shared by all legacy datasets (True)
                or differs between legacy datasets (False).
            value: Any
                The value to place into the destination. May come from a source
                dataset or from a configured default value.
            defer_copy: bool
                Whether to defer the copying of this attribute to a callback.

            """
            for dest_kw, info in module_tree["attributes"].items():
                if dest_kw in skip_attributes:
                    continue

                if (
                    only_required and
                    info["type"] != AttributeTypeValues.REQUIRED
                ):
                    continue

                # Check for a provided configuration
                for a_cfg in attribute_configs:
                    if a_cfg.dest_kw == dest_kw:
                        default_val = a_cfg.default_val
                        src_kws = a_cfg.get_source_keywords()
                        defer_copy = a_cfg.defer_copy
                        break
                else:
                    # Default behavior if no configuration is found
                    default_val = None
                    src_kws = [dest_kw]
                    defer_copy = False

                for src_kw in src_kws:
                    if src_kw in self._keyword_shared_dict:
                        if self._keyword_shared_dict[src_kw]:
                            if ref_dataset[src_kw].is_empty:
                                # Treat empty values as absent
                                continue
                            yield (
                                dest_kw,
                                info["type"],
                                src_kw,
                                True,
                                getattr(ref_dataset, src_kw),
                                defer_copy,
                            )
                        else:
                            yield (
                                dest_kw,
                                info["type"],
                                src_kw,
                                False,
                                None,
                                defer_copy,
                            )

                        break
                else:
                    # No value found, use default
                    yield (
                        dest_kw,
                        info["type"],
                        None,
                        True,
                        default_val,
                        defer_copy,
                    )

        # First determine whether the module should be included
        if module_usage != ModuleUsageValues.MANDATORY and self._strict:
            for dest_kw, _, _, _, val, _ in iter_attribute_configs(True):
                if val is None:
                    # We have no value for one of the required attributes, so
                    # we should skip the entire module entirely
                    logger.debug(
                        f"Skipping optional module {module_name} "
                        f"because no value for required attribute {dest_kw} "
                        "can be found."
                    )
                    return

        for (
            dest_kw,
            usage_type,
            src_kw,
            is_shared,
            val,
            defer_copy,
        ) in iter_attribute_configs():
            if val is not None:
                if not defer_copy:
                    setattr(self._destination, dest_kw, deepcopy(val))
                    if src_kw is not None:
                        self._mark_keyword_used(src_kw)
            elif not is_shared:
                match usage_type:
                    case AttributeTypeValues.REQUIRED:
                        # Most of these cases will have been caught earlier
                        # by the initial consistency checks
                        msg = (
                            "Unable to determine value for "
                            f"required attribute '{dest_kw}' because "
                            "the value is inconsistent between the "
                            "legacy files. "
                        )
                        if self._strict:
                            msg += (
                                "To omit the attribute in this situation, "
                                "set the 'strict' parameter to False."
                            )
                            raise AttributeError(msg)
                        else:
                            msg += (
                                "The attribute will be omitted from the "
                                "legacy converted enhanced object."
                            )
                            logger.warning(msg)
                    case AttributeTypeValues.REQUIRED_EMPTY_IF_UNKNOWN:
                        # This shouldn't really happen, but probably
                        # failing if it did would be overly strict. Issue
                        # a warning and leave the attribute empty
                        logger.warning(
                            f"Setting type 2 attribute '{dest_kw}' to "
                            "empty because value is inconsistent "
                            "between source images."
                        )
                        setattr(self._destination, dest_kw, None)
            else:
                # No value found
                match usage_type:
                    case AttributeTypeValues.REQUIRED:
                        msg = (
                            "Unable to determine value for required "
                            f"attribute '{dest_kw}' because the required "
                            "information is not present in the legacy files. "
                        )
                        if self._strict:
                            msg += (
                                "To omit the attribute in this situation, set "
                                "the 'strict' parameter to False."
                            )
                            raise AttributeError(msg)
                        else:
                            msg += (
                                "The attribute will be omitted from the "
                                "legacy converted enhanced object."
                            )
                            logger.warning(msg)
                    case AttributeTypeValues.REQUIRED_EMPTY_IF_UNKNOWN:
                        setattr(self._destination, dest_kw, None)

        if custom_logic_callback is not None:
            custom_logic_callback()

    def _copy_to_functional_group(
        self,
        source: Dataset,
        destination: Dataset,
        sequence_name: str,
        attribute_configs: list[_AttributeConfig],
        harmonization_rules: list[HarmonizationRule] | None = None,
        custom_logic_callback: Callable[[Dataset, Dataset], None] | None = None,
        omit_if_empty: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.
        sequence_name: str
            Name of the sequence where the functional group will be placed.
        attribute_configs: list[highdicom.legacy.sop._AttributeConfig]
            Configurations for each attribute to place into the sequence.
        harmonization_rules: list[highdicom.legacy.HarmonizationRule] | None, optional
            Harmonization rules with attributes in this functional group,
            applied in order after the attributes are copied.
        custom_logic_callback: Callable[[pydicom.Dataset, pydicom.Dataset], None] | None
            Callback implementing custom logic to call after the other parameters
            have been copied. Takes the source and destination datasets as input
            parameters and has no return value.
        omit_if_empty: bool
            If True, the sequence is not added to the destination if no
            attributes end up in the item (e.g. because the custom logic
            rejected all values).

        """  # noqa: E501
        item = Dataset()

        for a_cfg in attribute_configs:
            if a_cfg.defer_copy:
                continue

            for src_kw in a_cfg.get_source_keywords():
                # Treat empty values as absent
                if src_kw in source and not source[src_kw].is_empty:
                    setattr(
                        item,
                        a_cfg.dest_kw,
                        getattr(source, src_kw),
                    )
                    self._mark_keyword_used(src_kw)
                    break
            else:
                # Information was not found in the source dataset. Use the
                # default value if there is one
                if a_cfg.default_val is not None:
                    setattr(item, a_cfg.dest_kw, a_cfg.default_val)

        for rule in (harmonization_rules or []):
            out = self._evaluate_harmonization_rule(rule, source)
            if out is not None:
                self._set_harmonized_value(item, rule, out)

        if custom_logic_callback is not None:
            custom_logic_callback(source, item)

        if omit_if_empty and len(item) == 0:
            return

        setattr(destination, sequence_name, [item])

    def _add_functional_group(
        self,
        sequence_name: str,
        required_attributes: list[_AttributeConfig],
        optional_attributes: list[_AttributeConfig] | None = None,
        custom_logic_callback: Callable[[Dataset, Dataset], None] | None = None,
        required: bool = True,
        can_be_shared: bool = True,
    ) -> None:
        """Add a functional group to the destination dataset.

        Parameters
        ----------
        sequence_name: str
            Name of the sequence where the functional group will be placed.
        required_attributes: list[highdicom.legacy.sop._AttributeConfig]
            Configurations for each attribute required in the output sequence.
        optional_attributes: list[highdicom.legacy.sop._AttributeConfig]
            Configurations for optional attributes that will be placed into the
            output sequence if possible.
        further_source_attributes: list[str]
            Keywords for further attributes that are not copied to the destination
            but should be checked for presence and consistency in the source to
            determine whether this functional group should be included and whether
            it should be per-frame or shared. Typically, these will be attributes
            that are processed in the custom_logic_callback rather than simply
            copied over to the destination.
        custom_logic_callback: Callable[[pydicom.Dataset, pydicom.Dataset], None] | None
            Callback implementing custom logic to call after the other parameters
            have been copied. Takes the source and destination datasets as input
            parameters and has no return value.
        required: bool
            Whether this functional group is required. If so, an error will be
            raised if it cannot be populated.
        can_be_shared: bool
            Whether it is permissible to place this in the shared functional
            groups.

        """  # noqa: E501
        self._processed_sequences.add(sequence_name)

        if optional_attributes is None:
            optional_attributes = []

        # If any attribute is per-frame, the whole functional group is
        # per-frame
        any_attr_is_per_frame = False
        any_attr_has_source = False
        all_required_attrs_exist = True
        for configs, required_attr in zip(
            [required_attributes, optional_attributes], [True, False]
        ):
            for a_cfg in configs:
                for kw in a_cfg.get_source_keywords():
                    if kw in self._keyword_shared_dict:
                        any_attr_has_source = True
                        if not self._keyword_shared_dict[kw]:
                            any_attr_is_per_frame = True
                        break
                else:
                    if a_cfg.default_val is not None:
                        any_attr_has_source = True
                    elif required_attr:
                        all_required_attrs_exist = False
                        if required:
                            msg = (
                                "Cannot determine value for required attribute "
                                f"'{a_cfg.dest_kw}' in the '{sequence_name}'. "
                            )
                            if self._strict:
                                msg += (
                                    "To omit the attribute in this situation, "
                                    "set the 'strict' parameter to False."
                                )
                                raise AttributeError(msg)
                            else:
                                msg += (
                                    "The attribute will be omitted from the "
                                    "legacy converted enhanced object."
                                )
                                logger.warning(msg)

        harmonization_rules = []
        for rule in self._functional_group_rules:
            if rule.destination_sequence_keyword != sequence_name:
                continue

            all_harmonization_sources_exist = True
            any_harmonization_source_is_per_frame = False
            for t in rule.source_tags:
                if t.is_private:
                    tup = (cast(str, rule.private_creator_name), t)
                    if tup in self._private_tag_shared_dict:
                        if not self._private_tag_shared_dict[tup][1]:
                            any_harmonization_source_is_per_frame = True
                    else:
                        all_harmonization_sources_exist = False
                else:
                    kw = keyword_for_tag(t)
                    if kw in self._keyword_shared_dict:
                        if not self._keyword_shared_dict[kw]:
                            any_harmonization_source_is_per_frame = True
                    else:
                        all_harmonization_sources_exist = False

            if all_harmonization_sources_exist:
                any_attr_has_source = True
                any_attr_is_per_frame |= any_harmonization_source_is_per_frame
                harmonization_rules.append(rule)

        if self._strict and not required and not all_required_attrs_exist:
            # Do not include this functional group. Nothing more to do
            return

        attribute_configs = required_attributes + optional_attributes

        if any_attr_is_per_frame or not can_be_shared:
            # At least one attribute is per-frame, so need to place everything
            # in per-frame functional groups
            for src, pffg in zip(
                self._legacy_datasets,
                self._destination.PerFrameFunctionalGroupsSequence,
            ):
                self._copy_to_functional_group(
                    source=src,
                    destination=pffg,
                    sequence_name=sequence_name,
                    attribute_configs=attribute_configs,
                    custom_logic_callback=custom_logic_callback,
                    harmonization_rules=harmonization_rules,
                    omit_if_empty=not required,
                )
        elif any_attr_has_source or required:
            # Use the shared functional groups
            self._copy_to_functional_group(
                source=self._legacy_datasets[0],
                destination=self._destination.SharedFunctionalGroupsSequence[0],
                sequence_name=sequence_name,
                attribute_configs=attribute_configs,
                custom_logic_callback=custom_logic_callback,
                harmonization_rules=harmonization_rules,
                omit_if_empty=not required,
            )

        # Else nothing to copy

    def _common_enhanced_image_custom_logic(self):
        """Custom logic applicable to Enhanced CT/MR/PET Image modules."""
        # These attributes should be YES if any source has YES, NO if all
        # sources have NO, and skipped otherwise
        for kw in [
            "BurnedInAnnotation",
            "RecognizableVisualFeatures",
            "LossyImageCompression",
        ]:
            if any(
                hasattr(src, kw) and getattr(src, kw) == "YES"
                for src in self._legacy_datasets
            ):
                setattr(self._destination, kw, "YES")
                self._mark_keyword_used(kw)
            elif all(
                hasattr(src, kw) and getattr(src, kw) == "NO"
                for src in self._legacy_datasets
            ):
                setattr(self._destination, kw, "NO")
                self._mark_keyword_used(kw)

        if any(
            hasattr(src, "LossyImageCompressionRatio")
            for src in self._legacy_datasets
        ):
            sum_compression_ratio = 0.0
            for fr_ds in self._legacy_datasets:
                if "LossyImageCompressionRatio" in fr_ds:
                    ratio = fr_ds.LossyImageCompressionRatio
                    try:
                        sum_compression_ratio += float(ratio)
                    except BaseException:
                        sum_compression_ratio += 1  # supposing uncompressed
                else:
                    sum_compression_ratio += 1
            avg_compression_ratio = (
                sum_compression_ratio / len(self._legacy_datasets)
            )
            avg_ratio_str = "{:.6f}".format(avg_compression_ratio)
            self._destination.LossyImageCompressionRatio = avg_ratio_str
            self._mark_keyword_used("LossyImageCompressionRatio")

    def _frame_voi_lut_custom_logic(
        self,
        source: Dataset,
        destination: Dataset
    ) -> None:
        """Custom logic for the FrameVOILUTSequence.

        Needed to handle adjusting the window for MONOCHROME1 to MONOCHROME2
        conversion.

        """
        if (
            self._pixel_inversion_offset is not None and
            "WindowCenter" in destination
        ):
            # Add a further 1 here to account for the fact that the definition
            # of window is asymmetric about the center
            destination.WindowCenter = (
                self._pixel_inversion_offset - destination.WindowCenter
            )

            if (
                "VOILUTFunction" not in destination or
                destination.VOILUTFunction == "LINEAR"
            ):
                # The LINEAR function (the default) is asymmetric about its
                # center. Add one to account for this
                destination.WindowCenter += 1

    def _pixel_value_transformation_custom_logic(
        self,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Custom logic for the PixelValueTransformationSequence.

        This is needed to handle setting the RescaleType.

        Parameters
        ----------
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.

        """
        value = "US"  # unspecified
        if source.get("Modality", "") == "CT":
            image_type_v = (
                [] if "ImageType" not in source else source["ImageType"].value
            )
            if not any(i == "LOCALIZER" for i in image_type_v):
                value = "HU"
        else:
            value = "US"

        destination.RescaleType = value

    def _frame_type_custom_logic(
        self,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Custom logic for the {CTImage/MRImage/PET} FrameTypeSequence.

        This is needed to handle the frame type attribute.

        Parameters
        ----------
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.

        """
        if "ImageType" not in source:
            msg = (
                "Legacy instances contain no ImageType attribute but it is "
                "required for FrameType. "
            )
            if self._strict:
                msg += (
                    "To leave 'FrameType' empty in this situation, "
                    "set 'strict' to False."
                )
                raise AttributeError(msg)
            else:
                msg += (
                    "FrameType will therefore be left empty in the converted "
                    "dataset."
                )
                destination.FrameType = None
                return

        frame_type = source.ImageType
        dest_kw = "FrameType"
        lng = len(frame_type)
        new_val = [
            "ORIGINAL" if lng == 0 else frame_type[0],
            "PRIMARY",
            "VOLUME" if lng < 3 else frame_type[2],
            "NONE",
        ]
        setattr(destination, dest_kw, new_val)

    def _check_frame_anatomy_condition(self) -> bool:
        """Determine whether to include a frame anatomy sequence.

        The frame anatomy functional group is conditionally required, but the
        condition requires custom logic to express. The condition is given as:

        "Required if Body Part Examined (0018,0015) is present and contains a
        Value defined in Annex L “Correspondence of Anatomic Region Codes and
        Body Part Examined Defined Terms” in PS3.16, or Anatomic Region
        Sequence (0008,2218) was present in any of the Classic Images that were
        converted."

        See :dcm:`Section A.70.4.html <part03/sect_A.70.4.html>` for Legacy
        Converted CT and similarly for other IODs.

        """
        mapping = get_anatomic_region_map()

        for ds in self._legacy_datasets:
            if "AnatomicRegionSequence" in ds:
                continue

            if "BodyPartExamined" in ds and ds.BodyPartExamined in mapping:
                continue

            return False

        return True

    def _frame_anatomy_custom_logic(
        self,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Custom logic for the Frame Anatomy Sequence.

        This is needed to handle mapping "BodyPartExamined" to
        "AnatomicRegionSequence".

        Parameters
        ----------
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.

        """
        # If unknown, assume a structure is paired
        is_paired = True

        if hasattr(source, "AnatomicRegionSequence"):
            destination.AnatomicRegionSequence = deepcopy(
                source.AnatomicRegionSequence
            )
            self._mark_keyword_used("AnatomicRegionSequence")
        else:
            # Due to earlier checks, should have BodyPartExamined if we get
            # here
            # Attempt to map to AnatomicRegionSequence. This mapping is
            # required by the standard but the AnatomicRegionSequence may be
            # omitted in the body part examined is not present or has a
            # non-standard value.
            mapping = get_anatomic_region_map()
            if source.BodyPartExamined in mapping:
                code, is_paired = mapping[source.BodyPartExamined]

                destination.AnatomicRegionSequence = [code]

                self._mark_keyword_used("BodyPartExamined")

        anatomic_region = destination.AnatomicRegionSequence[0]

        # Determine the required frame laterality. First check the modifier of
        # the primary anatomic structure and map following Part 3 Section 10.5
        # https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_10.5.html
        modifier_mapping = {
            "7771000": "L",
            "24028007": "R",
            "66459002": "U",
            "51440002": "B",
        }

        if hasattr(destination, "PrimaryAnatomicStructureSequence"):
            pri_struct_seq = destination.PrimaryAnatomicStructureSequence[0]
            if "PrimaryAnatomicStructureModifierSequence" in pri_struct_seq:
                modifier_seq = (
                    pri_struct_seq
                    .PrimaryAnatomicStructureModifierSequence[0]
                )
                modifier_val = modifier_seq.CodeValue

                if modifier_val in modifier_mapping:
                    destination.FrameLaterality = modifier_mapping[modifier_val]

        # Now check the anatomic region modifier
        if "FrameLaterality" not in destination:
            if "AnatomicRegionModifierSequence" in anatomic_region:
                modifier_seq = anatomic_region.AnatomicRegionModifierSequence[0]
                modifier_val = modifier_seq.CodeValue

                if modifier_val in modifier_mapping:
                    destination.FrameLaterality = modifier_mapping[modifier_val]

        # Check laterality information in the original source
        if "FrameLaterality" not in destination:
            for kw in ["FrameLaterality", "ImageLaterality", "Laterality"]:
                if kw in source:
                    src_laterality = getattr(source, kw)

                    # Replace empty value, commonly seen in legacy files, with
                    # "unpaired"
                    if src_laterality == "" and not is_paired:
                        src_laterality = "U"

                    destination.FrameLaterality = src_laterality
                    self._mark_keyword_used(kw)
                    break
            else:
                # No laterality information, just assume unpaired if an
                # unpaired structure, else leave empty
                src_laterality = "" if is_paired else "U"

            if src_laterality == "":
                msg = (
                    "Unable to deduce required frame laterality from the "
                    "legacy datasets for paired examined body part "
                    f"'{anatomic_region.CodeMeaning}'. "
                )
                if self._strict:
                    msg += (
                        "To leave 'FrameLaterality' empty in this situation, "
                        "set 'strict' to False."
                    )
                    raise RuntimeError(msg)
                else:
                    msg += (
                        "'FrameLaterality' will be left empty in the "
                        "new legacy converted enhanced dataset."
                    )
                    logger.warning(msg)

            destination.FrameLaterality = src_laterality

    def _frame_content_custom_logic(
        self,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Custom logic for the FrameContentSequence.

        This is needed to handle setting acquisition timing related parameters.

        Parameters
        ----------
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.

        """
        fa_dt: DT | None = None
        if "AcquisitionDateTime" in source:
            fa_dt = DT(source.AcquisitionDateTime)
        elif "AcquisitionDate" in source and "AcquisitionTime" in source:
            da: DA | None = DA(source.AcquisitionDate)
            tm: TM | None = TM(source.AcquisitionTime)
            if da is not None and tm is not None:
                fa_dt = DT(datetime.combine(da, tm))

        if fa_dt is not None:
            acq_time_kws = [
                "AcquisitionDateTime",
                "AcquisitionDate",
                "AcquisitionTime",
            ]
            if all(
                self._keyword_shared_dict.get(kw, True) for kw in acq_time_kws
            ):
                if (
                    "TriggerTime" in source and
                    source.TriggerTime is not None and
                    "FrameReferenceDateTime" not in source
                ):
                    trigger_time_in_millisecond = float(source.TriggerTime)
                    if trigger_time_in_millisecond > 0:
                        t_delta = timedelta(
                            milliseconds=trigger_time_in_millisecond
                        )
                        fa_dt += t_delta

            destination.FrameAcquisitionDateTime = fa_dt

    def _cardiac_synchronization_custom_logic(
        self,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Custom logic for the CardiacSynchronizationSequence.

        This calculates the Nominal Percentage of Cardiac Phase (0020,9241),
        which is defined as the nominal time relative to the preceding R peak
        divided by the nominal R-R interval multiplied by 100.

        Parameters
        ----------
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.

        """
        if (
            "NominalCardiacTriggerDelayTime" in destination and
            "RRIntervalTimeNominal" in destination
        ):
            rr_interval = float(destination.RRIntervalTimeNominal)
            if rr_interval != 0.0:
                destination.NominalPercentageOfCardiacPhase = (
                    100.0 *
                    float(destination.NominalCardiacTriggerDelayTime) /
                    rr_interval
                )

    def _ct_exposure_custom_logic(
        self,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Custom logic for the CTExposureSequence.

        This is needed to handle unit conversion for exposure.

        Parameters
        ----------
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.

        """
        if (
            "ExposureInmAs" not in destination and
            "ExposureInuAs" in source
        ):
            destination.ExposureInmAs = source.ExposureInuAs / 1000.0
            self._mark_keyword_used("ExposureInuAs")

    def _mr_fov_geometry_custom_logic(
        self,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Custom logic for the MRFOVGeometrySequence.

        This is needed to handle decomposing the acquisition matrix into
        individual attributes.

        The legacy Acquisition Matrix (0018,1310) has four values:
        frequency rows, frequency columns, phase rows, phase columns. For a
        Cartesian acquisition exactly one of each pair is non-zero. The
        non-zero frequency value becomes MR Acquisition Frequency Encoding
        Steps (0018,9058) and the non-zero phase value becomes MR Acquisition
        Phase Encoding Steps in Plane (0018,9231).

        Number of Phase Encoding Steps (0018,0089) is deliberately not used:
        in practice its meaning is vendor-dependent (it may exceed the phase
        dimension of the acquisition matrix, or be reduced by parallel
        imaging), whereas the phase dimension of the acquisition matrix is
        consistently the size of the acquired data. Similarly, Percent
        Sampling (0018,0093) is not cross-checked, since vendors define it
        inconsistently.

        MR Acquisition Phase Encoding Steps out of Plane (0018,9232) is not
        set, since there is no standard legacy attribute from which it can be
        reliably determined.

        Parameters
        ----------
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.

        """
        if "AcquisitionMatrix" not in source:
            return

        matrix = source.AcquisitionMatrix
        if matrix is None or len(matrix) != 4:
            logger.warning(
                "Ignoring AcquisitionMatrix with unexpected number of "
                "values."
            )
            return

        freq_rows, freq_cols, phase_rows, phase_cols = (
            int(v) for v in matrix
        )

        # Exactly one value in each pair should be non-zero. Anything else
        # (all zeros, as for non-Cartesian trajectories, or both non-zero)
        # cannot be interpreted unambiguously
        if (freq_rows != 0) == (freq_cols != 0):
            logger.warning(
                "Cannot determine frequency encoding steps from "
                f"AcquisitionMatrix {list(matrix)}."
            )
            return
        if (phase_rows != 0) == (phase_cols != 0):
            logger.warning(
                "Cannot determine phase encoding steps from "
                f"AcquisitionMatrix {list(matrix)}."
            )
            return

        # Check consistency with the in-plane phase encoding direction. If the
        # phase direction is ROW, the phase value is in the "phase rows" slot
        phase_dir = source.get("InPlanePhaseEncodingDirection")
        phase_from_rows = phase_rows != 0
        if phase_dir is not None and (
            (phase_dir == "ROW") != phase_from_rows
        ):
            logger.warning(
                f"AcquisitionMatrix {list(matrix)} is inconsistent with "
                f"InPlanePhaseEncodingDirection '{phase_dir}'."
            )
            return

        destination.MRAcquisitionFrequencyEncodingSteps = (
            freq_rows or freq_cols
        )
        destination.MRAcquisitionPhaseEncodingStepsInPlane = (
            phase_rows or phase_cols
        )
        self._mark_keyword_used("AcquisitionMatrix")

    def _mr_timing_custom_logic(
        self,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Custom logic for the MRTimingAndRelatedParametersSequence.

        """
        # Gradient output being set in the destination implies that it was
        # copied from the dBdt legacy attribute, meaning that
        # GradientOutputType can be set accordingly
        if "GradientOutput" in destination:
            destination.GradientOutputType = "DB_DT"

        if "SAR" in source and not source["SAR"].is_empty:
            # Specific Absorption Rate is placed in a sub-sequence
            # Definition is IEC_WHOLE_BODY since that is stated in the
            # definition of the legacy SAR attribute
            sar_item = Dataset()
            sar_item.SpecificAbsorptionRateDefinition = "IEC_WHOLE_BODY"
            sar_item.SpecificAbsorptionRateValue = source.SAR
            destination.SpecificAbsorptionRateSequence = [sar_item]
            self._mark_keyword_used("SAR")

    def _add_series_description(self) -> None:
        """Add a default series description."""
        suffix = " (enhanced conversion)"

        # If a series description is already there, it was provided
        # explicitly by the user and placed there by the SOPClass
        # constructor, so should not be overridden
        if "SeriesDescription" not in self._destination:
            if self._keyword_shared_dict.get("SeriesDescription", False):
                desc = self._legacy_datasets[0].SeriesDescription

                # Add the suffix if it doesn't break the character
                # limit for LO
                if len(desc) + len(suffix) <= 64:
                    desc += suffix

                self._destination.SeriesDescription = desc

    def _add_dimension_index_values(self) -> None:
        """Add the dimension index values, if any, to functional groups."""
        if self._dimension_index_values is not None:
            for dim_ind_vals, pffg in zip(
                self._dimension_index_values,
                self._destination.PerFrameFunctionalGroupsSequence,
                strict=True,
            ):
                if "FrameContentSequence" not in pffg:
                    pffg.FrameContentSequence = [Dataset()]

                (
                    pffg.FrameContentSequence[0]
                    .DimensionIndexValues
                ) = dim_ind_vals

                # Also add volume position in the stack position number
                if self._volume_spacing is not None:
                    pffg.FrameContentSequence[0].StackID = "1"
                    pffg.FrameContentSequence[0].InStackPositionNumber = (
                        dim_ind_vals[0]
                    )

        if self._volume_spacing is not None:
            sfgs = self._destination.SharedFunctionalGroupsSequence[0]
            if "PixelMeasuresSequence" in sfgs:
                (
                    sfgs.PixelMeasuresSequence[0].SpacingBetweenSlices
                ) = format_number_as_ds(self._volume_spacing)

    def _copy_existing_sequence_to_functional_groups(
        self,
        keyword: str,
    ) -> None:
        """Add an existing sequence to the functional groups.

        These sequences don't fit the pattern of the other functional groups
        because the attributes already exist in a sequence within the source
        images and the whole sequence should be copied to the functional
        groups.

        Parameters
        ----------
        keyword: str
            Keyword of the sequence to copy.

        """
        if keyword in self._keyword_shared_dict:
            if self._keyword_shared_dict[keyword]:
                # References are shared
                if self._legacy_datasets[0][keyword].is_empty:
                    # Treat empty values as absent
                    return
                setattr(
                    self._destination.SharedFunctionalGroupsSequence[0],
                    keyword,
                    deepcopy(getattr(self._legacy_datasets[0], keyword)),
                )
            else:
                # References are per-frame
                for src, pffg in zip(
                    self._legacy_datasets,
                    self._destination.PerFrameFunctionalGroupsSequence,
                ):
                    # Treat empty values as absent
                    if keyword in src and not src[keyword].is_empty:
                        setattr(
                            pffg,
                            keyword,
                            deepcopy(getattr(src, keyword))
                        )

            self._mark_keyword_used(keyword)

    def _add_unassigned_attributes(self) -> None:
        """Add all unassigned attributes.

        Unassiged attributes are those in the legacy datasets that have not yet
        been used for any value in the converted instance. These are placed
        into the relevant sequence in either the shared or per-frame functional
        groups.

        This includes private attributes.

        """
        if (
            len(self._unused_keywords) == 0 and
            len(self._private_tag_shared_dict) == 0
        ):
            # Nothing to do
            return

        # Shared
        if any(
            self._keyword_shared_dict[kw] for kw in self._unused_keywords
        ) or any(
            self._private_tag_shared_dict.values()
        ):
            (
                self._destination.SharedFunctionalGroupsSequence[
                    0
                ].UnassignedSharedConvertedAttributesSequence
            ) = [Dataset()]

        # Per-frame
        if any(
            not self._keyword_shared_dict[kw] for kw in self._unused_keywords
        ) or any(
            not shared for (_, shared) in self._private_tag_shared_dict.values()
        ):
            for pffg in self._destination.PerFrameFunctionalGroupsSequence:
                pffg.UnassignedPerFrameConvertedAttributesSequence = [Dataset()]

        for kw in self._unused_keywords:
            if self._keyword_shared_dict[kw]:
                setattr(
                    self._destination.SharedFunctionalGroupsSequence[
                        0
                    ].UnassignedSharedConvertedAttributesSequence[0],
                    kw,
                    deepcopy(getattr(self._legacy_datasets[0], kw)),
                )

            else:
                for src, pffg in zip(
                    self._legacy_datasets,
                    self._destination.PerFrameFunctionalGroupsSequence,
                ):
                    seq = pffg.UnassignedPerFrameConvertedAttributesSequence[0]
                    if kw in src:
                        setattr(
                            seq,
                            kw,
                            deepcopy(getattr(src, kw)),
                        )

        # Private tags (these will all be unused at this stage)
        for (t, shared) in self._private_tag_shared_dict.values():
            if shared:
                self._copy_private_attribute(
                    t,
                    self._legacy_datasets[0],
                    (
                        self._destination.SharedFunctionalGroupsSequence[
                            0
                        ].UnassignedSharedConvertedAttributesSequence[0]
                    ),
                )

            else:
                for src, pffg in zip(
                    self._legacy_datasets,
                    self._destination.PerFrameFunctionalGroupsSequence,
                ):
                    seq = pffg.UnassignedPerFrameConvertedAttributesSequence[0]
                    if t in src:
                        self._copy_private_attribute(t, src, seq)

    @staticmethod
    def _copy_private_attribute(
        tag: BaseTag,
        source: Dataset,
        destination: Dataset,
    ) -> None:
        """Copy a private attribute from source to destination.

        In addition to copying the tag and value, ensures that the private
        creator information is also copied.

        Parameters
        ----------
        tag: pydicom.tag.BaseTag
            Tag for the attribute to be copied.
        source: pydicom.Dataset
            Dataset to copy from.
        destination: pydicom.Dataset
            Dataset to copy to.

        """
        # Ensure the private creator information is also copied
        creator_tag = tag.private_creator

        if creator_tag not in source:
            # Skip private tags without creator information
            return

        if creator_tag not in destination:
            destination[creator_tag] = deepcopy(source[creator_tag])

        # Copy the attribute itself
        destination[tag] = deepcopy(source[tag])

    def _add_image_type(self) -> None:
        """Set the (top-level) ImageType of the new dataset.

        The ImageType summarizes individual frame types, see
        :dcm:`Sect C.8.16.1 {part03/sect_C.8.16.html#sect_C.8.16.1>`

        """
        # If the frame type is shared, no need to aggregate
        if hasattr(
            self._destination.SharedFunctionalGroupsSequence[0],
            self._frame_type_seq_kw
        ):
            self._destination.ImageType = getattr(
                self._destination.SharedFunctionalGroupsSequence[0],
                self._frame_type_seq_kw,
            )[0].FrameType
            return

        frame_v1 = {
            getattr(pffg, self._frame_type_seq_kw)[0].FrameType[0]
            for pffg in self._destination.PerFrameFunctionalGroupsSequence
        }
        if len(frame_v1) > 1:
            v1 = "MIXED"
        else:
            v1 = list(frame_v1)[0]

        # V2 cannot be MIXED - take the most common
        v2_counter = Counter(
            getattr(pffg, self._frame_type_seq_kw)[0].FrameType[1]
            for pffg in self._destination.PerFrameFunctionalGroupsSequence
        )
        v2 = v2_counter.most_common(1)[0][0]

        # V3 cannot be MIXED - take the most common
        v3_counter = Counter(
            getattr(pffg, self._frame_type_seq_kw)[0].FrameType[2]
            for pffg in self._destination.PerFrameFunctionalGroupsSequence
        )
        v3 = v3_counter.most_common(1)[0][0]

        frame_v4 = {
            getattr(pffg, self._frame_type_seq_kw)[0].FrameType[3]
            for pffg in self._destination.PerFrameFunctionalGroupsSequence
        }
        if len(frame_v4) > 1:
            v4 = "MIXED"
        else:
            v4 = list(frame_v4)[0]

        self._destination.ImageType = [v1, v2, v3, v4]

    def _add_largest_smallest_pixel_value(self) -> None:
        """Adds the attributes for largest and smallest pixel value.

        These must be aggregated using min/max across the series and inverted
        when converted MONOCHROME1 to MONOCHROME2.

        """
        kw = "LargestImagePixelValue"
        lval = None
        if kw in self._keyword_shared_dict:
            int_min = -2 ** 16
            lval = int_min
            for frame in self._legacy_datasets:
                if kw in frame:
                    # NB need to deal with potential ambiguous VR problems
                    lval = max(lval, _read_ambiguous_vr(frame, kw))

            if lval > int_min:
                lval = int(lval)
                self._mark_keyword_used(kw)

        kw = "SmallestImagePixelValue"
        sval = None
        if kw in self._keyword_shared_dict:
            int_max = 2 ** 16
            sval = int_max
            for frame in self._legacy_datasets:
                if kw in frame:
                    # NB need to deal with potential ambiguous VR problems
                    sval = min(sval, _read_ambiguous_vr(frame, kw))

            if sval < int_max:
                sval = int(sval)
                self._mark_keyword_used(kw)

        # If converted from MONOCHROME1 to MONOCHROME2 need to both swap the
        # values and invert them
        if self._pixel_inversion_offset is not None:
            if lval is not None:
                self._destination.SmallestImagePixelValue = (
                    self._pixel_inversion_offset - lval
                )
            if sval is not None:
                self._destination.LargestImagePixelValue = (
                    self._pixel_inversion_offset - sval
                )
        else:
            if lval is not None:
                self._destination.LargestImagePixelValue = lval
            if sval is not None:
                self._destination.SmallestImagePixelValue = sval

    def _add_common_instance_reference(self) -> None:
        """Add the Common Instance Reference Module."""
        sops_per_series: dict[str, set] = defaultdict(set)
        sops_per_study: dict[str, dict[str, set]] = defaultdict(
            lambda: defaultdict(set)
        )

        studies_kw = (
            "StudiesContainingOtherReferencedInstancesSequence"
        )

        # Gather deduplicated information on instances to include
        for ds in self._legacy_datasets:
            # The legacy datasets themselves should be added to the
            # referenced instance sequence, since they are listed as
            # the conversion source in the functional groups
            sops_per_series[ds.SeriesInstanceUID].add(
                (ds.SOPClassUID, ds.SOPInstanceUID)
            )

            # Any referenced series items in the legacy datasets should
            # also be added, but need to be deduplicated across the legacy
            # instances
            for series_item in ds.get("ReferencedSeriesSequence", []):
                for instance_item in series_item.get(
                    "ReferencedInstanceSequence", []
                ):
                    sops_per_series[series_item.SeriesInstanceUID].add(
                        (
                            instance_item.ReferencedSOPClassUID,
                            instance_item.ReferencedSOPInstanceUID
                        )
                    )

            # Referenced instances fromother studies in the legacy datasets
            # should also be added, but need to be deduplicated across the
            # legacy instances
            for study_item in ds.get(studies_kw, []):
                for series_item in study_item.get(
                    "ReferencedSeriesSequence", []
                ):
                    for instance_item in series_item.get(
                        "ReferencedInstanceSequence", []
                    ):
                        sops_per_study[
                            study_item.StudyInstanceUID
                        ][
                            series_item.SeriesInstanceUID
                        ].add(
                            (
                                instance_item.ReferencedSOPClassUID,
                                instance_item.ReferencedSOPInstanceUID
                            )
                        )

        # Construct the sequences
        series_items = []
        for series_uid, instance_uids in sops_per_series.items():
            series_item = Dataset()
            series_item.SeriesInstanceUID = series_uid

            instance_items = []
            for sop_class_uid, sop_instance_uid in instance_uids:
                instance_item = Dataset()
                instance_item.ReferencedSOPInstanceUID = sop_instance_uid
                instance_item.ReferencedSOPClassUID = sop_class_uid
                instance_items.append(instance_item)

            series_item.ReferencedInstanceSequence = instance_items
            series_items.append(series_item)

        if len(series_items) > 0:
            self._destination.ReferencedSeriesSequence = series_items

        study_items = []
        for study_uid, sop_per_study_series in sops_per_study.items():
            study_item = Dataset()
            study_item.StudyInstanceUID = study_uid

            series_items = []
            for series_uid, instance_uids in sop_per_study_series.items():
                series_item = Dataset()
                series_item.SeriesInstanceUID = series_uid

                instance_items = []
                for sop_class_uid, sop_instance_uid in instance_uids:
                    instance_item = Dataset()
                    instance_item.ReferencedSOPInstanceUID = sop_instance_uid
                    instance_item.ReferencedSOPClassUID = sop_class_uid
                    instance_items.append(instance_item)

                series_item.ReferencedInstanceSequence = instance_items
                series_items.append(series_item)

            if len(series_items) > 0:
                study_item.ReferencedSeriesSequence = series_items

            study_items.append(study_item)

        if len(study_items) > 0:
            setattr(self._destination, studies_kw, study_items)

    def _copy_pixel_data(self) -> None:
        """Set pixel data by optionally transcoding and combining legacy frames.

        """
        src_tx_uid = self._legacy_datasets[0].file_meta.TransferSyntaxUID
        dst_tx_uid = UID(self._transfer_syntax_uid)
        allowed_transfer_syntaxes = (
            ImplicitVRLittleEndian,
            ExplicitVRLittleEndian,
            JPEG2000Lossless,
            JPEG2000,
            JPEGLSLossless,
            JPEGBaseline8Bit,
            RLELossless,
        )

        if dst_tx_uid != src_tx_uid and (
            dst_tx_uid not in allowed_transfer_syntaxes
        ):
            raise ValueError(
                f"Transfer syntax '{dst_tx_uid}' not recognized "
                "or not supported."
            )

        if dst_tx_uid == src_tx_uid:
            if self._pixel_inversion_offset is not None:
                outgoing_pi = PhotometricInterpretationValues.MONOCHROME2
            else:
                outgoing_pi = PhotometricInterpretationValues(
                    self._legacy_datasets[0].PhotometricInterpretation
                )
        else:
            # Deduce the PhotometricInterpretation for the converted image
            samples_per_pixel = self._legacy_datasets[0].SamplesPerPixel
            if samples_per_pixel == 1:
                # Monochrome 1 is disallowed. Conversion to monochrome2 is
                # required
                outgoing_pi = PhotometricInterpretationValues.MONOCHROME2
            else:
                # Photometric interpretation depends on transfer syntax
                outgoing_pi = {
                    ImplicitVRLittleEndian: PhotometricInterpretationValues.RGB,
                    ExplicitVRLittleEndian: PhotometricInterpretationValues.RGB,
                    JPEGLSLossless: PhotometricInterpretationValues.RGB,
                    RLELossless: PhotometricInterpretationValues.RGB,
                    JPEG2000Lossless: PhotometricInterpretationValues.YBR_RCT,
                    JPEG2000: PhotometricInterpretationValues.YBR_ICT,
                    JPEGBaseline8Bit:
                        PhotometricInterpretationValues.YBR_FULL_422,
                }[dst_tx_uid]

        self._destination.PhotometricInterpretation = outgoing_pi.value

        if not isinstance(self._workers, (int, Executor)):
            raise TypeError(
                'Argument "workers" must be of type int or '
                "concurrent.futures.Executor (or a derived class)."
            )
        using_multiprocessing = (
            isinstance(self._workers, Executor) or self._workers != 0
        )

        frames: list[bytes]

        uncompressed_length = (
            self._destination.SamplesPerPixel *
            self._destination.BitsAllocated *
            self._destination.Rows *
            self._destination.Columns *
            len(self._legacy_datasets)
        )

        (
            src_lossy_compression,
            src_lossy_method,
        ) = get_lossy_compression_attributes(src_tx_uid)

        # Record that the source was lossy (may append to this later)
        if (
            src_lossy_compression == "01" and
            "LossyImageCompression" not in self._destination
        ):
            self._destination.LossyImageCompression = "01"
            self._destination.LossyImageCompressionMethod = (
                src_lossy_method
            )

        if (
            src_lossy_compression == "01" and
            "LossyImageCompressionRatio" not in self._destination
        ):
            compressed_length = sum((
                len(dcm.PixelData) for dcm in self._legacy_datasets)
            )
            compression_ratio = format_number_as_ds(
                uncompressed_length / compressed_length
            )
            self._destination.LossyImageCompressionRatio = compression_ratio

        if (
            # Require monochrome conversion
            self._pixel_inversion_offset is not None or
            (
                # Changing transfer syntax requires compression, decompression,
                # and/or endianness conversion
                (dst_tx_uid != src_tx_uid) and
                (
                    src_tx_uid.is_encapsulated or
                    dst_tx_uid.is_encapsulated or
                    not src_tx_uid.is_little_endian
                )
            )
        ):
            if using_multiprocessing:
                # Use the existing executor or create one
                if isinstance(self._workers, Executor):
                    process_pool = self._workers
                else:
                    # If workers is negative, pass None to use all processors
                    process_pool = ProcessPoolExecutor(
                        self._workers if self._workers > 0 else None
                    )

                futures = [
                    process_pool.submit(
                        _transcode_frame,
                        dataset=ds,
                        transfer_syntax_uid=dst_tx_uid,
                        photometric_interpretation=outgoing_pi,
                    )
                    for ds in self._legacy_datasets
                ]

                frames = [fut.result() for fut in futures]

                if process_pool is not self._workers:
                    process_pool.shutdown()

            else:
                frames = [
                    _transcode_frame(ds, dst_tx_uid, outgoing_pi)
                    for ds in self._legacy_datasets
                ]

            (
                dst_lossy_compression,
                dst_lossy_method,
            ) = get_lossy_compression_attributes(dst_tx_uid)

            if dst_lossy_compression == "01":
                self._destination.LossyImageCompression = "01"

                if "LossyImageCompressionMethod" in self._destination:
                    prev_method = (
                        self._destination.LossyImageCompressionMethod
                    )
                    if isinstance(prev_method, MultiValue):
                        prev_methods = list(prev_method)
                    else:
                        prev_methods = [prev_method]

                    prev_methods.append(dst_lossy_method)
                    (
                        self._destination.LossyImageCompressionMethod
                    ) = prev_methods
                else:
                    (
                        self._destination.LossyImageCompressionMethod
                    ) = dst_lossy_method

                compressed_length = sum((len(f) for f in frames))
                compression_ratio = format_number_as_ds(
                    uncompressed_length / compressed_length
                )

                if "LossyImageCompressionRatio" in self._destination:
                    prev_ratio = (
                        self._destination.LossyImageCompressionRatio
                    )
                    if isinstance(prev_ratio, MultiValue):
                        prev_ratios = list(prev_ratio)
                    else:
                        prev_ratios = [prev_ratio]

                    prev_ratios.append(compression_ratio)
                    (
                        self._destination.LossyImageCompressionRatio
                    ) = prev_ratios
                else:
                    (
                        self._destination.LossyImageCompressionRatio
                    ) = compression_ratio

        else:
            # No transcoding is required, just concatenate frames
            if src_tx_uid.is_encapsulated:
                # Need to strip the encapsulation from the legacy frames
                def _get_frame(pixel_data: bytes) -> bytes:
                    return get_frame(pixel_data, 0)
            else:
                def _get_frame(pixel_data: bytes) -> bytes:
                    return pixel_data

            frames = [_get_frame(ds.PixelData) for ds in self._legacy_datasets]

        self._destination.NumberOfFrames = len(self._legacy_datasets)

        if dst_tx_uid.is_encapsulated:
            if self._use_extended_offset_table:
                (
                    self._destination.PixelData,
                    self._destination.ExtendedOffsetTable,
                    self._destination.ExtendedOffsetTableLengths,
                ) = encapsulate_extended(frames)
            else:
                self._destination.PixelData = encapsulate(frames)
        else:
            self._destination.PixelData = b"".join(frames)

        for kw in ["PixelPaddingValue", "PixelPaddingRangeLimit"]:
            # It has already been checked that these are consistent across
            # datasets, if present
            if kw in self._legacy_datasets[0]:
                # Read the value dealing with possible ambiguous VR issues
                val = _read_ambiguous_vr(self._legacy_datasets[0], kw)

                # These values change if monochrome1/2 conversion is required
                if self._pixel_inversion_offset is not None:
                    val = self._pixel_inversion_offset - val

                setattr(self._destination, kw, val)


class _CommonLegacyConvertedEnhancedImage(Image):
    """SOP class for common Legacy Converted Enhanced instances."""

    # Override these on the sub-classes
    _MODALITY_ATTRIBUTE: str
    _MODALITY_NAME: str
    _LEGACY_SOP_CLASS_UID: str
    _ENHANCED_SOP_CLASS_UID: str

    def __init__(
        self,
        legacy_datasets: Sequence[Dataset],
        series_instance_uid: str,
        series_number: int,
        sop_instance_uid: str,
        instance_number: int,
        *,
        transfer_syntax_uid: str | None = None,
        require_volume: bool = False,
        strict: bool = False,
        skip_private_attributes: bool = False,
        include_dimension_index: bool | None = None,
        include_enhanced_groups: bool = True,
        harmonization_rules: Sequence[HarmonizationRule] | None = None,
        disabled_harmonization_rules: Sequence[str] | None = None,
        use_default_harmonization_rules: bool = True,
        contributing_equipment: Sequence[ContributingEquipment] | None = None,
        use_extended_offset_table: bool = False,
        workers: int | Executor = 0,
        **kwargs: Any,
    ) -> None:
        """

        Parameters
        ----------
        legacy_datasets: Sequence[pydicom.Dataset]
            DICOM data sets of legacy single-frame image instances that should
            be converted
        series_instance_uid: str
            UID of the series
        series_number: int
            Number of the series within the study
        sop_instance_uid: str
            UID that should be assigned to the instance
        instance_number: int
            Number that should be assigned to the instance
        transfer_syntax_uid: str, optional
            UID of transfer syntax that should be used for encoding of data
            elements. If ``None`` (the default), the transfer syntax of the
            legacy datasets will be used and the frames will not be re-encoded.
            The following compressed transfer syntaxes are supported:
            ExplicitVRLittleEndian (``"1.2.840.10008.1.2.1"``),
            ImplicitVRLittleEndian (``"1.2.840.10008.1.2"``), and RLE Lossless
            (``"1.2.840.10008.1.2.5"``). For unsigned pixel data
            (*PixelRepresentation* is 0), further supported transfer syntaxes
            are JPEG 2000 (``"1.2.840.10008.1.2.4.91"``) , JPEG 2000 Lossless
            (``"1.2.840.10008.1.2.4.90"``), and JPEG-LS Lossless
            (``"1.2.840.10008.1.2.4.80"``).
        require_volume: bool, optional
            If True, raise an error if the legacy datasets do not represent a
            set of parallel, regularly-spaced frames from the same series. This
            is not a requirement for the conversion to be valid according to
            the standard, but users may wish to additionally impose this
            stricter requirement to ensure the resulting files are easier to
            work with.
        strict: bool, optional
            Whether to use strict requirements on the new converted dataset. If
            True and any attributes required to create a standard-compliant
            Legacy Converted Enhanced instance are missing or inconsistent in
            the legacy source files, an error will be raised. If False, a
            warning will be raised in the same situation and the attribute will
            be skipped in the new Legacy Converted Enhanced file.
        skip_private_attributes: bool, optional
            Whether to skip copying private attributes to the converted file.
        include_dimension_index: bool | None, optional
            Whether to include a dimension index within the
            DimensionIndexSequence in the new converted dataset. A dimension
            index describes how the frames are ordered within the instance.
            Including a dimension index also entails sorting the legacy
            datasets according to the index dimension before conversion.
            Including a dimension index is optional according to the standard,
            but generally desirable to help receivers understand the layout of
            the frames.

            When including a dimension index, highdicom will attempt to infer
            suitable dimension indices from the legacy datasets and sort the
            instances accordingly. It will first attempt to use the
            ImagePositionPatient attribute and ImageOrientationPatient to sort
            the slices as a regularly-spaced volume. If this fails, it will
            fall back to sorting by SeriesNumber and InstanceNumber. A further
            parameter to customize this behavior may be added in a future
            release.

            If this parameter is set to ``True``, highdicom will attempt to
            include a dimension index and raise an exception if it fails to
            find a suitable index. If ``None``, the default behavior, it will
            attempt to include a dimension index, but skip it if this process
            fails and fall back to encoding the frames in the order they were
            passed with no index. If ``False``, no attempt will be made to sort
            the datasets, they will be encoded in the order they are passed
            without including a dimension index.
        include_enhanced_groups: bool, optional
            Include multi-frame functional groups that are not part of the
            Legacy Enhanced IOD, but are part of the corresponding Enhanced
            IOD, if information exists in the legacy files to include in them.
            If ``False``, only those groups explicitly included in the Legacy
            Converted IOD are created in the new file, and any attributes that
            do not belong in them are placed into the
            UnassignedSharedConvertedAttributesSequence or
            UnassignedPerFrameConvertedAttributesSequence.
        harmonization_rules: Sequence[highdicom.legacy.HarmonizationRule] | None, optional
            Additional harmonization rules to apply when deriving attributes of
            the converted image from attributes (including private attributes)
            of the legacy images. These are applied after the default rules,
            and therefore take precedence if both set the same attribute. Rule
            names must not clash with the names of enabled default rules. See
            :func:`highdicom.legacy.get_default_harmonization_rules` for the
            default rules.
        disabled_harmonization_rules: Sequence[str] | None, optional
            Names of harmonization rules (default or additional) that should
            not be applied. A warning is logged for any name that does not
            match a rule.
        use_default_harmonization_rules: bool, optional
            Whether to apply the default harmonization rules included with
            highdicom. If ``False``, only rules passed in
            ``harmonization_rules`` are applied.
        contributing_equipment: Sequence[highdicom.ContributingEquipment] | None, optional
            Additional equipment that has contributed to the acquisition,
            creation or modification of this instance.
        use_extended_offset_table: bool, optional
            Include an extended offset table instead of a basic offset table
            for encapsulated transfer syntaxes. Extended offset tables avoid
            size limitations on basic offset tables, and separate the offset
            table from the pixel data by placing it into metadata. However,
            they may be less widely supported than basic offset tables. This
            parameter is ignored if using a native (uncompressed) transfer
            syntax. The default value may change in a future release.
        workers: int | concurrent.futures.Executor, optional
            Number of worker processes to use for frame compression, if
            compression or transcoding is needed. If 0, no workers are used and
            compression is performed in the main process (this is the default
            behavior). If negative, as many processes are created as the
            machine has processors.

            Alternatively, you may directly pass an instance of a class derived
            from ``concurrent.futures.Executor`` (most likely an instance of
            ``concurrent.futures.ProcessPoolExecutor``) for highdicom to use.
            You may wish to do this either to have greater control over the
            setup of the executor, or to avoid the setup cost of spawning new
            processes each time this ``__init__`` method is called if your
            application creates a large number of objects.

            Note that if you use worker processes, you must ensure that your
            main process uses the ``if __name__ == "__main__"`` idiom to guard
            against spawned child processes creating further workers.
        **kwargs: Any, optional
            Additional keyword arguments that will be passed to the constructor
            of :class:`highdicom.base.SOPClass`.

        Note
        ----
        Currently, highdicom places attributes without a specific location in
        the Legacy Converted Enhanced image into the Unassigned PerFrame/Shared
        Converted Attributes Sequence. However, future versions of highdicom
        may attempt to move certain attributes into the locations used with the
        corresponding Enhanced Image IODs.

        """  # noqa: E501
        try:
            ref_ds = legacy_datasets[0]
        except IndexError:
            raise ValueError("At least one legacy dataset must be provided.")

        if ref_ds.Modality != self._MODALITY_ATTRIBUTE:
            raise ValueError(
                "Wrong modality for conversion of legacy "
                f"{self._MODALITY_NAME} images."
            )
        if ref_ds.SOPClassUID != self._LEGACY_SOP_CLASS_UID:
            raise ValueError(
                f"Wrong SOP class for conversion of legacy "
                f"{self._MODALITY_NAME} images."
            )

        content_date, content_time, acquisition_datetime = self._get_datetimes(
            legacy_datasets
        )

        if transfer_syntax_uid is None:
            transfer_syntax_uid = ref_ds.file_meta.TransferSyntaxUID

            if not transfer_syntax_uid.is_little_endian:
                logger.warning(
                    "Big Endian transfer syntaxes are retired. The converted "
                    "image will use the 'ExplicitVRLittleEndian' transfer "
                    "syntax."
                )
                transfer_syntax_uid = ExplicitVRLittleEndian

        super(_Image, self).__init__(
            study_instance_uid=ref_ds.StudyInstanceUID,
            series_instance_uid=series_instance_uid,
            series_number=series_number,
            sop_instance_uid=sop_instance_uid,
            sop_class_uid=LEGACY_ENHANCED_SOP_CLASS_UID_MAP[
                self._LEGACY_SOP_CLASS_UID
            ],
            instance_number=instance_number,
            transfer_syntax_uid=transfer_syntax_uid,
            modality=ref_ds.Modality,
            content_date=content_date,
            content_time=content_time,
            **kwargs,
        )
        # self.copy_patient_and_study_information(ref_ds)
        self._add_contributing_equipment(
            contributing_equipment,
            legacy_datasets[0],
        )

        if acquisition_datetime is not None:
            self.AcquisitionDateTime = acquisition_datetime

        _LegacyConversionRunner(
            legacy_datasets,
            destination=self,
            require_volume=require_volume,
            transfer_syntax_uid=transfer_syntax_uid,
            include_dimension_index=include_dimension_index,
            include_enhanced_groups=include_enhanced_groups,
            harmonization_rules=harmonization_rules,
            disabled_harmonization_rules=disabled_harmonization_rules,
            use_default_harmonization_rules=use_default_harmonization_rules,
            strict=strict,
            skip_private_attributes=skip_private_attributes,
            use_extended_offset_table=use_extended_offset_table,
            workers=workers,
        )

        self._build_luts()

    def _get_datetimes(
        self,
        legacy_datasets: Sequence[Dataset],
    ) -> Tuple[DA | None, TM | None, DT | None]:
        """Choose appropriate date/times for the new object.

        Chooses the content date, content time, and acquisition datetime for
        the new dataset using attributes of the legacy datasets.

        Content date and content time are chosen as the earliest acquisition,
        series, or study datetime in the source datasets. Acquisition datetime
        is chosen as the earliest acquisition datetime in the source datasets.

        Parameters
        ----------
        legacy_datasets: list[pydicom.Dataset]
            Legacy datasets

        Returns
        -------
        content_date: pydicom.valuerep.DA | None
            Content date for the new dataset.
        content_time: pydicom.valuerep.TM | None
            Content time for the new dataset.
        acquisition_datetime: pydicom.valuerep.DT | None
            Acquisition datetime for the new dataset.

        """
        earliest_content_date_time = _FARTHEST_FUTURE_DATE_TIME
        earliest_acquisition_date_time = _FARTHEST_FUTURE_DATE_TIME
        have_content_datetime = False
        have_acquisition_datetime = False

        for src in legacy_datasets:
            frame_acquisition_datetime = None
            frame_content_datetime = None

            if "AcquisitionDateTime" in src:
                dt = DT(src.AcquisitionDateTime)
                if dt is not None:
                    frame_content_datetime = dt
                    frame_acquisition_datetime = dt
            elif "AcquisitionDate" in src and "AcquisitionTime" in src:
                acq_da: DA | None = DA(src.AcquisitionDate)
                acq_tm: TM | None = TM(src.AcquisitionTime)
                if acq_da is not None and acq_tm is not None:
                    frame_content_datetime = DT.combine(acq_da, acq_tm)
                    frame_acquisition_datetime = frame_content_datetime
            elif "SeriesDate" in src and "SeriesTime" in src:
                series_da: DA | None = DA(src.SeriesDate)
                series_tm: TM | None = TM(src.SeriesTime)
                if series_da is not None and series_tm is not None:
                    frame_content_datetime = DT.combine(series_da, series_tm)
            elif "StudyDate" in src and "StudyTime" in src:
                # Type 2 attributes: have to check for the empty case
                study_da: DA | None = DA(src.StudyDate)
                study_tm: TM | None = TM(src.StudyTime)
                if study_da is not None and study_tm is not None:
                    frame_content_datetime = DT.combine(study_da, study_tm)

            if frame_content_datetime is not None:
                # For comparison to be valid, need to ensure presence of time
                # zone information is consistent
                if frame_content_datetime.tzinfo is not None:
                    earliest_content_date_time = (
                        earliest_content_date_time.replace(
                            tzinfo=frame_content_datetime.tzinfo
                        )
                    )

                earliest_content_date_time = min(
                    frame_content_datetime, earliest_content_date_time
                )
                have_content_datetime = True
            if frame_acquisition_datetime is not None:
                # For comparison to be valid, need to ensure presence of time
                # zone information is consistent
                if frame_acquisition_datetime.tzinfo is not None:
                    earliest_acquisition_date_time = (
                        earliest_acquisition_date_time.replace(
                            tzinfo=frame_acquisition_datetime.tzinfo
                        )
                    )

                earliest_acquisition_date_time = min(
                    frame_acquisition_datetime, earliest_acquisition_date_time
                )
                have_acquisition_datetime = True

        content_date = None
        content_time = None
        acquisition_datetime = None
        if have_content_datetime:
            content_date = DA(earliest_content_date_time.date())
            content_time = TM(earliest_content_date_time.time())

        if have_acquisition_datetime:
            acquisition_datetime = DT(earliest_acquisition_date_time)

        return content_date, content_time, acquisition_datetime

    @classmethod
    def from_dataset(cls, dataset: Dataset, copy: bool = False) -> Self:
        """Create instance from an existing dataset.

        Parameters
        ----------
        dataset: pydicom.dataset.Dataset
            Dataset representing a LegacyConvertedEnhanced image.
        copy: bool
            If True, the underlying dataset is deep-copied such that the
            original dataset remains intact. If False, this operation will
            alter the original dataset in place.

        Returns
        -------
        Self:
            Representation of the supplied dataset as a highdicom Legacy
            Converted Enhanced image.

        """
        if dataset.SOPClassUID != cls._ENHANCED_SOP_CLASS_UID:
            raise ValueError(
                "Dataset is not a Legacy Converted Enhanced "
                f"{cls._MODALITY_NAME} image."
            )
        return super().from_dataset(dataset, copy=copy)

    def get_pixels_by_legacy_source_instance(
        self,
        legacy_sop_instance_uids: str | Sequence[str],
        dtype: type | str | np.dtype = np.float64,
        apply_real_world_transform: bool | None = None,
        real_world_value_map_selector: int | str | Code | CodedConcept = 0,
        apply_modality_transform: bool | None = None,
        apply_voi_transform: bool | None = False,
        voi_transform_selector: int | str | VOILUTTransformation = 0,
        voi_output_range: tuple[float, float] = (0.0, 1.0),
        apply_presentation_lut: bool = True,
        apply_palette_color_lut: bool | None = None,
        apply_icc_profile: bool | None = None,
    ) -> np.ndarray:
        """Get a pixel array using UIDs of the original legacy series.

        Parameters
        ----------
        legacy_sop_instance_uids: str | Sequence[str]
            SOP Instance UID(s) of the original legacy source instance(s) for
            which frames are requested. If a string is passed, a single 2D
            frame is returned. If a list of strings is passed, the requested
            frames are stacked down the first dimension of the returned array,
            in the order given here.
        dtype: Union[type, str, numpy.dtype, None]
            Data type of the returned array. If None, an appropriate type will
            be chosen automatically. If the returned values are rescaled
            fractional values, this will be numpy.float32. Otherwise, the
            smallest unsigned integer type that accommodates all of the output
            values will be chosen.
        apply_real_world_transform: bool | None, optional
            Whether to apply a real-world value map to the frame.
            A real-world value maps converts stored pixel values to output
            values with a real-world meaning, either using a LUT or a linear
            slope and intercept.

            If True, the transform is applied if present, and if not
            present an error will be raised. If False, the transform will not
            be applied, regardless of whether it is present. If ``None``, the
            transform will be applied if present but no error will be raised if
            it is not present.

            Note that if the dataset contains both a modality LUT and a real
            world value map, the real world value map will be applied
            preferentially. This also implies that specifying both
            ``apply_real_world_transform`` and ``apply_modality_transform`` to
            True is not permitted.
        real_world_value_map_selector: int | str | pydicom.sr.coding.Code | highdicom.sr.coding.CodedConcept, optional
            Specification of the real world value map to use (multiple may be
            present in the dataset). If an int, it is used to index the list of
            available maps. A negative integer may be used to index from the
            end of the list following standard Python indexing convention. If a
            str, the string will be used to match the ``"LUTLabel"`` attribute
            to select the map. If a ``pydicom.sr.coding.Code`` or
            ``highdicom.sr.coding.CodedConcept``, this will be used to match
            the units (contained in the ``"MeasurementUnitsCodeSequence"``
            attribute).
        apply_modality_transform: bool | None, optional
            Whether to apply the modality transform (if present in the
            dataset) to the frame. The modality transform maps stored pixel
            values to output values, either using a LUT or rescale slope and
            intercept.

            If True, the transform is applied if present, and if not
            present an error will be raised. If False, the transform will not
            be applied, regardless of whether it is present. If ``None``, the
            transform will be applied if it is present and no real world value
            map takes precedence, but no error will be raised if it is not
            present.
        apply_voi_transform: bool | None, optional
            Apply the value-of-interest (VOI) transform (if present in the
            dataset), which limits the range of pixel values to a particular
            range of interest using either a windowing operation or a LUT.

            If True, the transform is applied if present, and if not
            present an error will be raised. If False, the transform will not
            be applied, regardless of whether it is present. If ``None``, the
            transform will be applied if it is present and no real world value
            map takes precedence, but no error will be raised if it is not
            present.
        voi_transform_selector: int | str | highdicom.VOILUTTransformation, optional
            Specification of the VOI transform to select (multiple may be
            present). May either be an int or a str. If an int, it is
            interpreted as a (zero-based) index of the list of VOI transforms
            to apply. A negative integer may be used to index from the end of
            the list following standard Python indexing convention. If a str,
            the string that will be used to match the
            ``"WindowCenterWidthExplanation"`` or the ``"LUTExplanation"``
            attributes to choose from multiple VOI transforms. Note that such
            explanations are optional according to the standard and therefore
            may not be present. Ignored if ``apply_voi_transform`` is ``False``
            or no VOI transform is included in the datasets.

            Alternatively, a user-defined
            :class:`highdicom.VOILUTTransformation` may be supplied.
            This will override any such transform specified in the dataset.
        voi_output_range: Tuple[float, float], optional
            Range of output values to which the VOI range is mapped. Only
            relevant if ``apply_voi_transform`` is True and a VOI transform is
            present.
        apply_palette_color_lut: bool | None, optional
            Apply the palette color LUT, if present in the dataset. The palette
            color LUT maps a single sample for each pixel stored in the dataset
            to a 3 sample-per-pixel color image.
        apply_presentation_lut: bool, optional
            Apply the presentation LUT transform to invert the pixel values. If
            the PresentationLUTShape is present with the value ``'INVERSE'``,
            or the PresentationLUTShape is not present but the Photometric
            Interpretation is MONOCHROME1, convert the range of the output
            pixels corresponds to MONOCHROME2 (in which high values are
            represent white and low values represent black). Ignored if
            PhotometricInterpretation is not MONOCHROME1 and the
            PresentationLUTShape is not present, or if a real world value
            transform is applied.
        apply_icc_profile: bool | None, optional
            Whether colors should be corrected by applying an ICC
            transform. Will only be performed if metadata contain an
            ICC Profile.

            If True, the transform is applied if present, and if not
            present an error will be raised. If False, the transform will not
            be applied, regardless of whether it is present. If ``None``, the
            transform will be applied if it is present, but no error will be
            raised if it is not present.

        Returns
        -------
        pixel_array: numpy.ndarray
            Pixel array representing the requested image frames. This will be
            either a 2D array (rows, columns) if the input was a single UID
            as a string, or a 3D array (frames, rows, columns) if a list of
            one or more legacy UIDs was provided.

        """  # noqa: E501
        if isinstance(legacy_sop_instance_uids, str):
            legacy_sop_instance_uids = [legacy_sop_instance_uids]
            single_output_frame = True
        else:
            single_output_frame = False

        # Checks on validity of the inputs
        if len(legacy_sop_instance_uids) == 0:
            raise ValueError(
                'Source SOP instance UIDs may not be empty.'
            )

        legacy_uid_set = set(legacy_sop_instance_uids)
        if len(legacy_uid_set) != len(legacy_sop_instance_uids):
            raise ValueError(
                "Duplicate values found in 'source_sop_instance_uids'"
            )

        allowed_values = {
            v[0] for v in self._db_con.execute(
                "SELECT DISTINCT("
                "ConversionSourceAttributesReferencedSOPInstanceUID) "
                "FROM FrameLUT;"
            )
        }
        if not legacy_uid_set <= allowed_values:
            raise ValueError(
                "One or more provided legacy SOP instance UIDs not "
                "found in the dataset."
            )

        with self._iterate_indices_for_stack(
            stack_indices={
                'ConversionSourceAttributesReferencedSOPInstanceUID':
                legacy_sop_instance_uids
            },
            allow_missing_values=False,
            allow_missing_combinations=True,
        ) as indices:

            pixels = self._get_pixels_by_frame(
                spatial_shape=len(legacy_sop_instance_uids),
                indices_iterator=indices,
                apply_real_world_transform=apply_real_world_transform,
                real_world_value_map_selector=real_world_value_map_selector,
                apply_modality_transform=apply_modality_transform,
                apply_voi_transform=apply_voi_transform,
                voi_transform_selector=voi_transform_selector,
                voi_output_range=voi_output_range,
                apply_presentation_lut=apply_presentation_lut,
                apply_palette_color_lut=apply_palette_color_lut,
                apply_icc_profile=apply_icc_profile,
                dtype=dtype,
            )

        if single_output_frame:
            pixels = pixels[0]

        return pixels


class LegacyConvertedEnhancedCTImage(_CommonLegacyConvertedEnhancedImage):
    """SOP class for Legacy Converted Enhanced CT Image instances."""

    _MODALITY_ATTRIBUTE = "CT"
    _MODALITY_NAME = "CT"
    _LEGACY_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.2"
    _ENHANCED_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.2.2"


class LegacyConvertedEnhancedPETImage(_CommonLegacyConvertedEnhancedImage):
    """SOP class for Legacy Converted Enhanced PET Image instances."""

    _MODALITY_ATTRIBUTE = "PT"
    _MODALITY_NAME = "PET"
    _LEGACY_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.128"
    _ENHANCED_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.128.1"


class LegacyConvertedEnhancedMRImage(_CommonLegacyConvertedEnhancedImage):
    """SOP class for Legacy Converted Enhanced MR Image instances."""

    _MODALITY_ATTRIBUTE = "MR"
    _MODALITY_NAME = "MR"
    _LEGACY_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.4"
    _ENHANCED_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.4.4"


def lceread(
    fp: str | bytes | PathLike | BinaryIO,
    lazy_frame_retrieval: bool = False
) -> (
    LegacyConvertedEnhancedCTImage |
    LegacyConvertedEnhancedMRImage |
    LegacyConvertedEnhancedPETImage
):
    """Read a Legacy Converted Enhanced image from a DICOM file.

    Parameters
    ----------
    fp: Union[str, bytes, os.PathLike]
        Any file-like object representing a DICOM file containing an
        Legacy Converted Enhanced CT, MR, or PET Image.
    lazy_frame_retrieval: bool
        If True, the returned image will retrieve frames from the file as
        requested, rather than loading in the entire object to memory
        initially. This may be a good idea if file reading is slow and you are
        likely to need only a subset of the frames in the image.

    Returns
    -------
    highdicom.legacy.LegacyConvertedEnhancedCTImage | highdicom.legacy.LegacyConvertedEnhancedMRImage | highdicom.legacy.LegacyConvertedEnhancedPETImage:
        Image read from the file.

    """  # noqa: E501
    image = Image.from_file(
        fp,
        lazy_frame_retrieval=lazy_frame_retrieval
    )

    try:
        lce_class = {
            "1.2.840.10008.5.1.4.1.1.2.2": LegacyConvertedEnhancedCTImage,
            "1.2.840.10008.5.1.4.1.1.4.4": LegacyConvertedEnhancedMRImage,
            "1.2.840.10008.5.1.4.1.1.128.1": LegacyConvertedEnhancedPETImage,
        }[image.SOPClassUID]
    except KeyError:
        raise ValueError("Dataset is not a Legacy Converted Enhanced Image.")

    lce_image = lce_class.from_dataset(image, copy=False)
    return cast(
        (
            LegacyConvertedEnhancedCTImage |
            LegacyConvertedEnhancedMRImage |
            LegacyConvertedEnhancedPETImage
        ),
        lce_image
    )
