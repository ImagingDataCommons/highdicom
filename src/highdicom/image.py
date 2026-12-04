"""Tools for working with general DICOM images."""
from collections import Counter, defaultdict
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from enum import Enum
from itertools import chain
import logging
from os import PathLike
import sqlite3
from typing import (
    Any,
    BinaryIO,
    cast,
)
from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Iterator,
    Sequence,
)
from typing_extensions import Self
import warnings

import numpy as np
from pydicom import Dataset
from pydicom.dataelem import DataElement
from pydicom.encaps import (
    get_frame,
    encapsulate,
    encapsulate_extended,
)
from pydicom.sequence import Sequence as DataElementSequence
from pydicom.tag import BaseTag
from pydicom.datadict import (
    get_entry,
    tag_for_keyword,
    keyword_for_tag,
)
from pydicom.filebase import DicomIO, DicomBytesIO
from pydicom.multival import MultiValue
from pydicom.pixels.utils import pack_bits
from pydicom.sr.coding import Code
from pydicom.sr.codedict import codes
from pydicom.uid import ParametricMapStorage, SegmentationStorage
from pydicom.valuerep import format_number_as_ds

from highdicom._standard_utils import (
    ModuleUsageValues,
    construct_module_tree,
    does_iod_have_pixel_data,
    get_module_attribute_map,
    get_module_usage,
    is_multiframe_image,
)
from highdicom.base import SOPClass, _check_little_endian
from highdicom.color import ColorManager
from highdicom.content import (
    _add_icc_profile_attributes,
    _add_palette_color_lookup_table_attributes,
    LUT,
    PaletteColorLUTTransformation,
    PixelMeasuresSequence,
    PlaneOrientationSequence,
    PlanePositionSequence,
    VOILUTTransformation
)
from highdicom.enum import (
    AxisHandedness,
    CoordinateSystemNames,
    DimensionOrganizationTypeValues,
    InterpolationMethods,
    PadModes,
    PhotometricInterpretationValues,
    PixelDataKeywords,
    PixelIndexDirections,
    PixelRepresentationValues,
    PlanarConfigurationValues,
)
from highdicom.frame import decode_frame, encode_frame
from highdicom.io import ImageFileReader, _wrapped_dcmread
from highdicom.pixels import (
    _check_rescale_dtype,
    _get_combined_palette_color_lut,
    _select_real_world_value_map,
    _select_voi_lut,
    _select_voi_window_center_width,
    apply_lut,
    apply_voi_window,
)
from highdicom.spatial import (
    _DEFAULT_PERPENDICULAR_TOLERANCE,
    _are_orientations_coplanar,
    _are_orientations_equal,
    _check_orientation_consistency,
    _get_slice_distances,
    _get_spatial_information,
    ImageToReferenceTransformer,
    compute_tile_positions_per_frame,
    create_rotation_matrix,
    get_image_coordinate_system,
    get_normal_vector,
    get_series_volume_positions,
    get_tile_array,
    get_volume_positions,
    is_tiled_image,
)
from highdicom.sr.coding import CodedConcept
from highdicom.uid import UID as UID
from highdicom.utils import (
    get_plane_positions_of_image,
    get_plane_positions_of_series,
    iter_tiled_full_frame_data,
    are_plane_positions_tiled_full,
)
from highdicom.valuerep import (
    _check_long_string,
)
from highdicom.volume import (
    _DCM_PYTHON_TYPE_MAP,
    ChannelDescriptor,
    VolumeGeometry,
    Volume,
    RGB_COLOR_CHANNEL_DESCRIPTOR,
    VOLUME_INDEX_CONVENTION,
    _get_match_operations,
)


logger = logging.getLogger(__name__)


# Dictionary mapping DCM VRs to appropriate SQLite types
_DCM_SQL_TYPE_MAP = {
    'CS': 'VARCHAR',
    'DS': 'REAL',
    'FD': 'REAL',
    'FL': 'REAL',
    'IS': 'INTEGER',
    'LO': 'TEXT',
    'LT': 'TEXT',
    'PN': 'TEXT',
    'SH': 'TEXT',
    'SL': 'INTEGER',
    'SS': 'INTEGER',
    'ST': 'TEXT',
    'SQ': 'TEXT',  # only for codes
    'UI': 'TEXT',
    'UL': 'INTEGER',
    'UR': 'TEXT',
    'US or SS': 'INTEGER',
    'US': 'INTEGER',
    'UT': 'TEXT',
}

# This code is needed many times in loops so we precompute them
_PURPOSE_CODE = CodedConcept.from_code(
    codes.cid7202.SourceImageForImageProcessingOperation
)


# Tags used for spatial dimensions
_SPATIAL_TAGS = {
    0x0020_0032,  # ImagePositionPatient
    0x0040_072a,  # XOffsetInSlideCoordinateSystem
    0x0040_073a,  # YOffsetInSlideCoordinateSystem
    0x0040_074a,  # ZOffsetInSlideCoordinateSystem
    0x0048_021e,  # ColumnPositionInTotalImagePixelMatrix
    0x0048_021f,  # RowPositionInTotalImagePixelMatrix
}


class _ImageColorType(Enum):
    """Internal enum describing color arrangement of an image."""
    MONOCHROME = 'MONOCHROME'
    COLOR = 'COLOR'
    PALETTE_COLOR = 'PALETTE_COLOR'


def _deduce_color_type(image: Dataset):
    """Deduce the color type for an image.

    Parameters
    ----------
    image: pydicom.Dataset
        Image dataset.

    Returns
    -------
    _ImageColorType:
        Color type of the image.

    """
    photometric_interpretation = image.PhotometricInterpretation

    if photometric_interpretation in (
        'MONOCHROME1',
        'MONOCHROME2',
    ):
        return _ImageColorType.MONOCHROME
    elif photometric_interpretation == 'PALETTE COLOR':
        return _ImageColorType.PALETTE_COLOR
    return _ImageColorType.COLOR


def _deduce_pixel_data_keyword(image: Dataset) -> PixelDataKeywords:
    """Deduce the pixel data keyword for an image.

    Parameters
    ----------
    image: pydicom.Dataset
        Image dataset, which may contain only metadata.

    Returns
    -------
    highdicom.enum.PixelDataKeywords:
        Keyword used to store the image's pixel data.

    """
    for kw in [
        PixelDataKeywords.PIXEL_DATA,
        PixelDataKeywords.FLOAT_PIXEL_DATA,
        PixelDataKeywords.DOUBLE_FLOAT_PIXEL_DATA,
    ]:
        if kw.value in image:
            return kw

    # If only the header is loaded, infer the keyword from the pixel module.
    # Parametric Maps allow floating point pixels, for which BitsStored is
    # absent.
    if image.SOPClassUID == ParametricMapStorage and 'BitsStored' not in image:
        if image.BitsAllocated == 32:
            return PixelDataKeywords.FLOAT_PIXEL_DATA
        elif image.BitsAllocated == 64:
            return PixelDataKeywords.DOUBLE_FLOAT_PIXEL_DATA

    return PixelDataKeywords.PIXEL_DATA


class _CombinedPixelTransform:

    """Class representing a combined pixel transform.

    DICOM images contain multi-stage transforms to apply to the raw stored
    pixel values. This class is intended to provide a single class that
    configurably and efficiently applies the net effect of the selected
    transforms to stored pixel data.

    Depending on the parameters, it may perform operations related to the
    following:

    For monochrome images:
    * Real world value maps, which map stored pixels to real-world values and
    is independent of all other transforms
    * Modality LUT transform, which transforms stored pixel values to
    modality-specific values
    * Value-of-interest (VOI) LUT transform, which transforms the output
    of the Modality LUT transform to output values in order to focus on a
    particular region of intensities values of particular interest (such as a
    windowing operation).
    * Presentation LUT transform, which inverts the range of values for
    display.

    For pseudo-color images (stored as monochrome images but displayed as color
    images):
    * The Palette Color LUT transform, which maps stored single-sample
    pixel values to 3-samples-per-pixel RGB color images.

    For color images and pseudo-color images:
    * The ICCProfile, which performs color correction.

    """

    def __init__(
        self,
        image: Dataset,
        frame_index: int = 0,
        *,
        output_dtype: type | str | np.dtype = np.float64,
        apply_real_world_transform: bool | None = None,
        real_world_value_map_selector: int | str | Code | CodedConcept = 0,
        apply_modality_transform: bool | None = None,
        apply_voi_transform: bool | None = False,
        voi_transform_selector: int | str | VOILUTTransformation = 0,
        voi_output_range: tuple[float, float] = (0.0, 1.0),
        apply_presentation_lut: bool = True,
        apply_palette_color_lut: bool | None = None,
        remove_palette_color_values: Sequence[int] | None = None,
        palette_color_background_index: int = 0,
        apply_icc_profile: bool | None = None,
    ):
        """

        Parameters
        ----------
        image: pydicom.Dataset
            Image (single frame or multiframe) for which the pixel
            transform should be represented.
        frame_index: int
            Zero-based index (one less than the frame number).
        output_dtype: Union[type, str, numpy.dtype], optional
            Data type of the output array.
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
        remove_palette_color_values: Sequence[int] | None, optional
            Remove values from the palette color LUT (if any) by altering the
            LUT so that these values map to the RGB value at position
            ``palette_color_background_index`` instead of their original value.
            This is intended to remove segments from a palette color labelmap
            segmentation.
        palette_color_background_index: int, optional
            The index (i.e. input) of the palette color LUT that corresponds to
            background. Relevant only if ``remove_palette_color_values`` is
            provided.
        apply_icc_profile: bool | None, optional
            Whether colors should be corrected by applying an ICC
            transform. Will only be performed if metadata contain an
            ICC Profile.

            If True, the transform is applied if present, and if not
            present an error will be raised. If False, the transform will not
            be applied, regardless of whether it is present. If ``None``, the
            transform will be applied if it is present, but no error will be
            raised if it is not present.

        """  # noqa: E501
        if not does_iod_have_pixel_data(image.SOPClassUID):
            raise ValueError(
                'Input dataset does not represent an image.'
            )

        if not isinstance(
            voi_transform_selector,
            (int, str, VOILUTTransformation),
        ):
            raise TypeError(
                "Parameter 'voi_transform_selector' must have type 'int', "
                "'str', or 'highdicom.VOILUTTransformation'."
            )

        self._color_type = _deduce_color_type(image)

        if apply_real_world_transform is None:
            use_rwvm = True
            require_rwvm = False
        else:
            use_rwvm = bool(apply_real_world_transform)
            require_rwvm = use_rwvm

        if apply_modality_transform is None:
            use_modality = True
            require_modality = False
        else:
            use_modality = bool(apply_modality_transform)
            require_modality = use_modality

        if require_modality and require_rwvm:
            raise ValueError(
                "Setting both 'apply_real_world_transform' and "
                "'apply_modality_transform' to True is not "
                "permitted."
            )
        if require_rwvm:
            # No need to search for modality or VOI since they won't be used
            use_modality = False
            use_voi = False
        if require_modality:
            # No need to search for rwvm since it won't be used
            use_rwvm = False

        if apply_voi_transform is None:
            use_voi = True
            require_voi = False
        else:
            use_voi = bool(apply_voi_transform)
            require_voi = use_voi

        if use_voi and not use_modality:
            # The transform is dependent on first applying the modality
            # transform
            raise ValueError(
                "If 'apply_voi_transform' is True or None, "
                "'apply_modality_transform' cannot be False."
            )

        if require_rwvm and self._color_type != _ImageColorType.MONOCHROME:
            raise ValueError(
                'Real-world value map is required but the image is not '
                'a monochrome image.'
            )
        if require_modality and self._color_type != _ImageColorType.MONOCHROME:
            raise ValueError(
                'Modality transform is required but the image is not '
                'a monochrome image.'
            )
        if require_voi and self._color_type != _ImageColorType.MONOCHROME:
            raise ValueError(
                'VOI transform is required but the image is not '
                'a monochrome image.'
            )

        if apply_palette_color_lut is None:
            use_palette_color = True
            require_palette_color = False
        else:
            use_palette_color = bool(apply_palette_color_lut)
            require_palette_color = use_palette_color

        if (
            require_palette_color and self._color_type !=
            _ImageColorType.PALETTE_COLOR
        ):
            raise ValueError(
                'Palette color transform is required but the image is not '
                'a palette color image.'
            )

        if apply_icc_profile is None:
            use_icc = True
            require_icc = False
        else:
            use_icc = bool(apply_icc_profile)
            require_icc = use_icc

        if use_icc and not use_palette_color:
            # The transform is dependent on first applying the icc
            # transform
            raise ValueError(
                "If 'apply_icc_transform' is True or None, "
                "'apply_palette_color_lut' cannot be False."
            )

        if require_icc and self._color_type == _ImageColorType.MONOCHROME:
            raise ValueError(
                'ICC profile is required but the image is not '
                'a color or palette color image.'
            )

        if not isinstance(apply_presentation_lut, bool):
            raise TypeError(
                "Parameter 'apply_presentation_lut' must have type bool."
            )

        output_min, output_max = voi_output_range
        if output_min >= output_max:
            raise ValueError(
                "Second value of 'voi_output_range' must be higher than "
                "the first."
            )

        self.output_dtype = np.dtype(output_dtype)
        self.applies_to_all_frames = True
        self._input_range_check: tuple[int, int] | None = None
        self._voi_output_range = voi_output_range
        self._effective_lut_data: np.ndarray | None = None
        self._effective_lut_first_mapped_value = 0
        self._effective_window_center_width: tuple[float, float] | None = None
        self._effective_voi_function = None
        self._effective_slope_intercept: tuple[float, float] | None = None
        self._invert = False
        self._clip = True

        # Determine input type and range of values
        input_range = None

        self.pixel_keyword = _deduce_pixel_data_keyword(image)
        if self.pixel_keyword == PixelDataKeywords.FLOAT_PIXEL_DATA:
            self.input_dtype: np.dtype = np.dtype(np.float32)
        elif self.pixel_keyword == PixelDataKeywords.DOUBLE_FLOAT_PIXEL_DATA:
            self.input_dtype = np.dtype(np.float64)
        else:
            if image.PixelRepresentation == 1:
                if image.BitsAllocated == 8:
                    self.input_dtype = np.dtype(np.int8)
                elif image.BitsAllocated == 16:
                    self.input_dtype = np.dtype(np.int16)
                elif image.BitsAllocated == 32:
                    self.input_dtype = np.dtype(np.int32)

                # 2's complement to define the range
                half_range = 2 ** (image.BitsStored - 1)
                input_range = (-half_range, half_range - 1)
            else:
                if image.BitsAllocated == 1:
                    self.input_dtype = np.dtype(np.uint8)
                elif image.BitsAllocated == 8:
                    self.input_dtype = np.dtype(np.uint8)
                elif image.BitsAllocated == 16:
                    self.input_dtype = np.dtype(np.uint16)
                elif image.BitsAllocated == 32:
                    self.input_dtype = np.dtype(np.uint32)
                input_range = (0, 2 ** image.BitsStored - 1)

        if self._color_type == _ImageColorType.PALETTE_COLOR:
            # Note that some monochrome images have optional palette color
            # LUTs. Currently such LUTs will never be applied
            if use_palette_color:
                if 'SegmentedRedPaletteColorLookupTableData' in image:
                    # TODO
                    raise RuntimeError("Segmented LUTs are not implemented.")

                (
                    self._effective_lut_first_mapped_value,
                    self._effective_lut_data
                ) = _get_combined_palette_color_lut(image)

                # Zero out certain indices if requested
                if (
                    remove_palette_color_values is not None and
                    len(remove_palette_color_values) > 0
                ):
                    to_remove = np.array(
                        remove_palette_color_values
                    ) - self._effective_lut_first_mapped_value
                    target = (
                        palette_color_background_index -
                        self._effective_lut_first_mapped_value
                    )
                    self._effective_lut_data[
                        to_remove, :
                    ] = self._effective_lut_data[target, :]

        elif self._color_type == _ImageColorType.MONOCHROME:
            # Create a list of all datasets to check for transforms for
            # this frame, and whether they are shared by all frames
            datasets = [(image, True)]

            if 'SharedFunctionalGroupsSequence' in image:
                datasets.append(
                    (image.SharedFunctionalGroupsSequence[0], True)
                )

            if 'PerFrameFunctionalGroupsSequence' in image:
                datasets.append(
                    (
                        image.PerFrameFunctionalGroupsSequence[frame_index],
                        False,
                    )
                )

            modality_lut: LUT | None = None
            modality_slope_intercept: tuple[float, float] | None = None

            voi_lut: LUT | None = None
            voi_scaled_lut_data: np.ndarray | None = None
            voi_center_width: tuple[float, float] | None = None
            voi_function = 'LINEAR'
            invert = False
            has_rwvm = False

            if apply_presentation_lut:
                if 'PresentationLUTShape' in image:
                    invert = image.PresentationLUTShape == 'INVERSE'
                elif image.PhotometricInterpretation == 'MONOCHROME1':
                    invert = True

            if use_rwvm:
                for ds, is_shared in datasets:
                    rwvm_seq = ds.get('RealWorldValueMappingSequence')
                    if rwvm_seq is not None:

                        rwvm = _select_real_world_value_map(
                            rwvm_seq,
                            real_world_value_map_selector,
                        )

                        if rwvm is None:
                            raise IndexError(
                                "Requested 'real_world_value_map_selector' is "
                                "not present."
                            )

                        if 'RealWorldValueLUTData' in rwvm:
                            self._effective_lut_data = np.array(
                                rwvm.RealWorldValueLUTData
                            )
                            self._effective_lut_first_mapped_value = int(
                                rwvm.RealWorldValueFirstValueMapped
                            )
                            self._clip = False
                        else:
                            self._effective_slope_intercept = (
                                rwvm.RealWorldValueSlope,
                                rwvm.RealWorldValueIntercept,
                            )
                            if (
                                'DoubleFloatRealWorldValueFirstValueMapped'
                                in rwvm
                            ):
                                self._input_range_check = (
                                    rwvm.
                                    DoubleFloatRealWorldValueFirstValueMapped,
                                    rwvm.
                                    DoubleFloatRealWorldValueLastValueMapped
                                )
                            else:
                                self._input_range_check = (
                                    rwvm.RealWorldValueFirstValueMapped,
                                    rwvm.RealWorldValueLastValueMapped
                                )
                        self.applies_to_all_frames = (
                            self.applies_to_all_frames and is_shared
                        )
                        has_rwvm = True
                        break

            if require_rwvm and not has_rwvm:
                raise RuntimeError(
                    'A real-world value map is required but not found in the '
                    'image.'
                )

            if not has_rwvm and use_modality:

                if 'ModalityLUTSequence' in image:
                    modality_lut = LUT.from_dataset(
                        image.ModalityLUTSequence[0]
                    )
                else:
                    for ds, is_shared in datasets:
                        if 'PixelValueTransformationSequence' in ds:
                            sub_ds = ds.PixelValueTransformationSequence[0]
                        else:
                            sub_ds = ds

                        # Rescale intercept and slope should not be empty,
                        # but this has been observed in some data and
                        # should be handled by assuming slope=1, intercept=0
                        rescale_slope = sub_ds.get('RescaleSlope', None)
                        rescale_intercept = sub_ds.get('RescaleIntercept', None)

                        if rescale_slope or rescale_intercept:
                            modality_slope_intercept = (
                                float(rescale_slope or 1.0),
                                float(rescale_intercept or 0.0)
                            )

                            self.applies_to_all_frames = (
                                self.applies_to_all_frames and is_shared
                            )
                            break

            if (
                require_modality and
                modality_lut is None and
                modality_slope_intercept is None
            ):
                raise RuntimeError(
                    'A modality LUT transform is required but not found in '
                    'the image.'
                )

            if not has_rwvm and use_voi:

                if isinstance(voi_transform_selector, VOILUTTransformation):

                    if voi_transform_selector.has_lut():
                        if len(voi_transform_selector.VOILUTSequence) > 1:
                            raise ValueError(
                                "If providing a VOILUTTransformation as the "
                                "'voi_transform_selector', it must contain "
                                "a single transform."
                            )
                        voi_lut = voi_transform_selector.VOILUTSequence[0]
                    else:
                        voi_center = voi_transform_selector.WindowCenter
                        voi_width = voi_transform_selector.WindowWidth
                        if (
                            isinstance(voi_width, MultiValue) or
                            isinstance(voi_center, MultiValue)
                        ):
                            raise ValueError(
                                "If providing a VOILUTTransformation as the "
                                "'voi_transform_selector', it must contain "
                                "a single transform."
                            )
                        voi_center_width = (float(voi_center), float(voi_width))
                else:
                    # Need to find existing VOI LUT information
                    if 'VOILUTSequence' in image:

                        voi_lut_ds = _select_voi_lut(
                            image,
                            voi_transform_selector
                        )

                        if voi_lut_ds is None:
                            raise IndexError(
                                "Requested 'voi_transform_selector' is "
                                "not present."
                            )

                        voi_lut = LUT.from_dataset(voi_lut_ds)
                    else:
                        for ds, is_shared in datasets:
                            if 'FrameVOILUTSequence' in ds:
                                sub_ds = ds.FrameVOILUTSequence[0]
                            else:
                                sub_ds = ds

                            if (
                                'WindowCenter' in sub_ds or
                                'WindowWidth' in sub_ds
                            ):
                                voi_function = str(
                                    sub_ds.get('VOILUTFunction', 'LINEAR')
                                )

                                voi_center_width = (
                                    _select_voi_window_center_width(
                                        sub_ds,
                                        voi_transform_selector,
                                    )
                                )
                                if voi_center_width is None:
                                    raise IndexError(
                                        "Requested 'voi_transform_selector' is "
                                        'not present.'
                                    )
                                self.applies_to_all_frames = (
                                    self.applies_to_all_frames and is_shared
                                )
                                break

            if (
                require_voi and
                voi_center_width is None and
                voi_lut is None
            ):
                if has_rwvm:
                    raise RuntimeError(
                        'A VOI transform is required but is superseded by '
                        'a real world value transform.'
                    )
                else:
                    raise RuntimeError(
                        'A VOI transform is required but not found in '
                        'the image.'
                    )

            # Determine how to combine modality, voi and presentation
            # transforms
            if modality_lut is not None and not has_rwvm:
                if voi_center_width is not None:
                    # Apply the window function to the modality LUT
                    self._effective_lut_data = apply_voi_window(
                        array=modality_lut.lut_data,
                        window_center=voi_center_width[0],
                        window_width=voi_center_width[1],
                        output_range=voi_output_range,
                        dtype=output_dtype,
                        invert=invert,
                        voi_lut_function=voi_function,
                    )
                    self._effective_lut_first_mapped_value = (
                        modality_lut.first_mapped_value
                    )

                elif voi_lut is not None:
                    # "Compose" the two LUTs together by applying the
                    # second to the first
                    self._effective_lut_data = voi_lut.apply(
                        modality_lut.lut_data
                    )
                    self._effective_lut_first_mapped_value = (
                        modality_lut.first_mapped_value
                    )
                else:
                    # No VOI LUT transform so the modality lut operates alone
                    if invert:
                        self._effective_lut_data = (
                            modality_lut.get_inverted_lut_data()
                        )
                    else:
                        self._effective_lut_data = modality_lut.lut_data
                    self._effective_lut_first_mapped_value = (
                        modality_lut.first_mapped_value
                    )

            elif not has_rwvm:
                # modality LUT either doesn't exist or is a rescale/slope
                if modality_slope_intercept is not None:
                    slope, intercept = modality_slope_intercept
                else:
                    # No rescale slope found in dataset, so treat them as the
                    # 'identity' values
                    slope, intercept = (1.0, 0.0)

                if voi_center_width is not None:
                    # Shift and scale the window to account for the scaling
                    # and intercept
                    center, width = voi_center_width
                    self._effective_window_center_width = (
                        (center - intercept) / slope,
                        width / slope
                    )
                    self._effective_voi_function = voi_function
                    self._invert = invert

                elif voi_lut is not None:
                    # Shift and "scale" the LUT to account for the rescale
                    if not intercept.is_integer() and slope.is_integer():
                        raise ValueError(
                            "Cannot apply a VOI LUT when rescale intercept "
                            "or slope have non-integer values."
                        )
                    intercept = int(intercept)
                    slope = int(slope)
                    voi_scaled_lut_data = voi_lut.get_scaled_lut_data(
                        output_range=voi_output_range,
                        dtype=output_dtype,
                        invert=invert,
                    )
                    if slope != 1:
                        self._effective_lut_data = voi_scaled_lut_data[::slope]
                    else:
                        self._effective_lut_data = voi_scaled_lut_data
                    adjusted_first_value = (
                        (voi_lut.first_mapped_value - intercept) / slope
                    )
                    if not adjusted_first_value.is_integer():
                        raise ValueError(
                            "Cannot apply a VOI LUT when rescale intercept "
                            "or slope have non-integer values."
                        )
                    self._effective_lut_first_mapped_value = int(
                        adjusted_first_value
                    )
                else:
                    # No VOI LUT transform, so the modality rescale
                    # operates alone
                    if invert:
                        # Adjust the parameters to invert the intensities
                        # within the scaled and offset range
                        eff_slope = -slope
                        if input_range is None:
                            # This situation will be unusual: float valued
                            # pixels with a rescale transform that needs to
                            # be inverted. For simplicity, just invert
                            # the pixel values
                            eff_intercept = -intercept
                        else:
                            imin, imax = input_range
                            eff_intercept = (
                                slope * (imin + imax) + intercept
                            )
                        self._effective_slope_intercept = (
                            eff_slope, eff_intercept
                        )
                    else:
                        self._effective_slope_intercept = (
                            modality_slope_intercept
                        )

        self._color_manager = None
        if use_icc:
            if 'ICCProfile' in image:
                # ICC is normally at the top level of the dataset
                self._color_manager = ColorManager(image.ICCProfile)
            elif 'OpticalPathSequence' in image:
                # In certain microscopy images, ICC is in the optical paths
                # sequence
                if len(image.OpticalPathSequence) == 1:
                    optical_path_item = image.OpticalPathSequence[0]
                else:
                    # Multiple optical paths, need to find the identifier for
                    # this frame
                    identifier = None
                    if 'SharedFunctionalGroupsSequence' in image:
                        sfgs = image.SharedFunctionalGroupsSequence[0]
                        if 'OpticalPathIdentificationSequence' in sfgs:
                            identifier = (
                                sfgs
                                .OpticalPathIdentificationSequence[0]
                                .OpticalPathIdentifier
                            )

                    if 'PerFrameFunctionalGroupsSequence' in image:
                        pffg = image.PerFrameFunctionalGroupsSequence[
                            frame_index
                        ]
                        if 'OpticalPathIdentificationSequence' in pffg:
                            identifier = (
                                pffg
                                .OpticalPathIdentificationSequence[0]
                                .OpticalPathIdentifier
                            )
                            self.applies_to_all_frames = False

                    if identifier is None:
                        raise ValueError(
                            'Could not determine optical path identifier.'
                        )

                    for optical_path_item in image.OpticalPathSequence:
                        if (
                            optical_path_item.OpticalPathIdentifier ==
                            identifier
                        ):
                            break
                    else:
                        raise ValueError(
                            'No information on optical path found.'
                        )

                if 'ICCProfile' in optical_path_item:
                    self._color_manager = ColorManager(
                        optical_path_item.ICCProfile
                    )

        if require_icc and self._color_manager is None:
            raise RuntimeError(
                'An ICC profile is required but not found in '
                'the image.'
            )

        if self._effective_lut_data is not None:
            if self._color_manager is None:
                # If using palette color LUT, need to keep pixels as integers
                # to pass into color manager, otherwise eagerly converted the
                # LUT data to the requested output type
                if self._effective_lut_data.dtype != output_dtype:
                    self._effective_lut_data = (
                        self._effective_lut_data.astype(
                            output_dtype,
                            casting='safe',
                        )
                    )

            if self.input_dtype.kind == 'f':
                raise ValueError(
                    'Images with floating point data may not contain LUTs.'
                )

        # Slope/intercept of 1/0 is just a no-op
        if self._effective_slope_intercept is not None:
            if self._effective_slope_intercept == (1.0, 0.0):
                self._effective_slope_intercept = None

        if self._effective_slope_intercept is not None:
            slope, intercept = self._effective_slope_intercept
            _check_rescale_dtype(
                slope=slope,
                intercept=intercept,
                output_dtype=self.output_dtype,
                input_dtype=self.input_dtype,
                input_range=input_range,
            )
            self._effective_slope_intercept = (
                np.float64(slope).astype(self.output_dtype),
                np.float64(intercept).astype(self.output_dtype),
            )

        if self._effective_window_center_width is not None:
            if self.output_dtype.kind != 'f':
                raise ValueError(
                    'The VOI transform requires a floating point data '
                    'type.'
                )

        self.color_output = (
            self._color_type == _ImageColorType.COLOR or
            (
                self._color_type == _ImageColorType.PALETTE_COLOR and
                self._effective_lut_data is not None
            )
        )

        self.transfer_syntax_uid = image.file_meta.TransferSyntaxUID
        self.rows = image.Rows
        self.columns = image.Columns
        self.samples_per_pixel = image.SamplesPerPixel
        self.bits_allocated = image.BitsAllocated
        self.bits_stored = image.get('BitsStored', image.BitsAllocated)
        self.photometric_interpretation = image.PhotometricInterpretation
        self.pixel_representation = image.get('PixelRepresentation')
        self.planar_configuration = image.get('PlanarConfiguration')

    def __call__(
        self,
        frame: np.ndarray | bytes,
        frame_index: int = 0,
    ) -> np.ndarray:
        """Apply the composed transform.

        Parameters
        ----------
        frame: numpy.ndarray | bytes
            Input frame for the transform. Either a raw bytes array or the
            numpy array of the stored values.
        frame_index: int, optional
            Frame index. This is only required if frame is a raw bytes array,
            the number of bits allocated is 1 and the number of pixels per
            frame is not a multiple of 8. In this case, the frame index is
            required to extract the frame from the bytes array.

        Returns
        -------
        numpy.ndarray:
            Output frame after the transform is applied.

        """
        if isinstance(frame, bytes):
            frame_out = decode_frame(
                value=frame,
                transfer_syntax_uid=self.transfer_syntax_uid,
                rows=self.rows,
                columns=self.columns,
                samples_per_pixel=self.samples_per_pixel,
                bits_allocated=self.bits_allocated,
                bits_stored=self.bits_stored,
                photometric_interpretation=self.photometric_interpretation,
                pixel_representation=self.pixel_representation,
                planar_configuration=self.planar_configuration,
                index=frame_index,
                pixel_keyword=self.pixel_keyword,
            )
        elif isinstance(frame, np.ndarray):
            frame_out = frame
        else:
            raise TypeError(
                "Argument 'frame' must be either bytes or a numpy ndarray."
            )

        if self._color_type == _ImageColorType.COLOR:
            if frame_out.ndim != 3 or frame_out.shape[2] != 3:
                raise ValueError(
                    "Expected an image of shape (R, C, 3)."
                )

        else:
            if frame_out.ndim != 2:
                raise ValueError(
                    "Expected an image of shape (R, C)."
                )

        if self._input_range_check is not None:
            first, last = self._input_range_check
            if frame_out.min() < first or frame_out.max() > last:
                raise ValueError(
                    'Array contains value outside the valid range.'
                )

        if self._effective_lut_data is not None:
            frame_out = apply_lut(
                frame_out,
                self._effective_lut_data,
                self._effective_lut_first_mapped_value,
                clip=self._clip,
            )

        elif self._effective_slope_intercept is not None:
            slope, intercept = self._effective_slope_intercept

            # Avoid unnecessary array operations for efficiency
            if slope != 1.0:
                frame_out = frame_out * slope
            if intercept != 0.0:
                frame_out = frame_out + intercept

        elif self._effective_window_center_width is not None:
            frame_out = apply_voi_window(
                frame_out,
                window_center=self._effective_window_center_width[0],
                window_width=self._effective_window_center_width[1],
                dtype=self.output_dtype,
                invert=self._invert,
                output_range=self._voi_output_range,
                voi_lut_function=self._effective_voi_function or 'LINEAR',
            )

        if self._color_manager is not None:
            frame_out = self._color_manager.transform_frame(frame_out)

        if frame_out.dtype != self.output_dtype:
            frame_out = frame_out.astype(self.output_dtype)

        return frame_out


class _SQLTableDefinition:

    """Utility class holding the specification of a single SQL table."""

    def __init__(
        self,
        table_name: str,
        column_defs: Sequence[str],
        column_data: Iterable[Sequence[Any]],
    ):
        """

        Parameters
        ----------
        table_name: str,
            Name of the temporary table.
        column_data: Iterable[Sequence[Any]]
            Column data to place into the table.
        column_defs: Sequence[str]
            SQL syntax strings defining each column in the temporary table, one
            string per column.

        """
        self.table_name = table_name
        self.column_defs = list(column_defs)

        # It is important to convert numpy arrays to lists, otherwise the
        # values get inserted into the table as binary values and this leads to
        # very difficult to detect failures
        if isinstance(column_data, np.ndarray):
            column_data = column_data.tolist()

        sanitized_column_data = []

        for col in column_data:
            if isinstance(col, np.ndarray):
                col = col.tolist()

            sanitized_column_data.append(col)

        self.column_data = sanitized_column_data


class _DimensionIndexSequence(DataElementSequence):

    """Sequence of data elements describing dimension indices for the patient
    or slide coordinate system based on the Dimension Index functional
    group macro.

    Note
    ----
    The order of indices is fixed.

    """

    def __init__(
        self,
        coordinate_system: str | CoordinateSystemNames | None,
        functional_groups_module: str,
        channel_dimensions: Sequence[ChannelDescriptor] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        coordinate_system: Union[str, highdicom.CoordinateSystemNames, None]
            Subject (``"PATIENT"`` or ``"SLIDE"``) that was the target of
            imaging. If None, the imaging does not belong within a frame of
            reference.

        """
        super().__init__()
        if coordinate_system is None:
            self._coordinate_system = None
        else:
            self._coordinate_system = CoordinateSystemNames(coordinate_system)

        if functional_groups_module not in get_module_attribute_map():
            raise KeyError(
                f"Value of '{functional_groups_module}' for parameter "
                "'functional_groups_module' is not an existing module name."
            )
        if (
            (
                functional_groups_module ==
                'sparse-multi-frame-functional-groups'
            ) or (
                not functional_groups_module.endswith(
                    '-multi-frame-functional-groups'
                )
            )
        ):
            raise ValueError(
                f"Value of '{functional_groups_module}' for parameter "
                "'functional_groups_module' is not a multi-frame "
                "functional groups module."
            )

        module_tree = construct_module_tree(functional_groups_module)
        per_frame_tree = (
            module_tree
            ['attributes']
            ['PerFrameFunctionalGroupsSequence']
            ['attributes']
        )

        dim_uid = UID()

        if channel_dimensions is not None:

            for desc in channel_dimensions:

                if not isinstance(desc, ChannelDescriptor):
                    raise TypeError(
                        "Items of 'channel_dimensions' must have type "
                        'highdicom.ChannelDescriptor.'
                    )

                if desc.is_custom:
                    raise ValueError(
                        "Channels descriptors used in 'channel_dimensions' may "
                        'not be custom.'
                    )

                channel_index = Dataset()
                channel_index.DimensionIndexPointer = desc.tag
                for seq_name, seq_info in per_frame_tree.items():
                    if desc.keyword in seq_info['attributes']:
                        break
                else:
                    raise ValueError(
                        f"The specified channel descriptor ('{desc.keyword}') "
                        'may not be used as an index within the specified '
                        f"module ('{functional_groups_module}')."
                    )
                channel_index.FunctionalGroupPointer = tag_for_keyword(seq_name)
                channel_index.DimensionOrganizationUID = dim_uid
                channel_index.DimensionDescriptionLabel = desc.description
                self.append(channel_index)

        if self._coordinate_system == CoordinateSystemNames.SLIDE:

            row_dimension_index = Dataset()
            row_dimension_index.DimensionIndexPointer = tag_for_keyword(
                'RowPositionInTotalImagePixelMatrix'
            )
            row_dimension_index.FunctionalGroupPointer = tag_for_keyword(
                'PlanePositionSlideSequence'
            )
            row_dimension_index.DimensionOrganizationUID = dim_uid
            row_dimension_index.DimensionDescriptionLabel = (
                'Row Position In Total Image Pixel Matrix'
            )

            column_dimension_index = Dataset()
            column_dimension_index.DimensionIndexPointer = tag_for_keyword(
                'ColumnPositionInTotalImagePixelMatrix'
            )
            column_dimension_index.FunctionalGroupPointer = tag_for_keyword(
                'PlanePositionSlideSequence'
            )
            column_dimension_index.DimensionOrganizationUID = dim_uid
            column_dimension_index.DimensionDescriptionLabel = (
                'Column Position In Total Image Pixel Matrix'
            )

            # Organize frames for each segment similar to TILED_FULL, with
            # followed by position of the row (from top to bottom) changing
            # least frequently and then position of the column (from left to
            # right) changing most frequently
            self.extend([
                row_dimension_index,
                column_dimension_index,
            ])

        elif self._coordinate_system == CoordinateSystemNames.PATIENT:

            image_position_index = Dataset()
            image_position_index.DimensionIndexPointer = tag_for_keyword(
                'ImagePositionPatient'
            )
            image_position_index.FunctionalGroupPointer = tag_for_keyword(
                'PlanePositionSequence'
            )
            image_position_index.DimensionOrganizationUID = dim_uid
            image_position_index.DimensionDescriptionLabel = (
                'Image Position Patient'
            )

            self.append(image_position_index)

        elif self._coordinate_system is None:
            if channel_dimensions is None or len(channel_dimensions) == 0:
                # Use frame label here just for the sake of using something
                frame_label_index = Dataset()
                frame_label_index.DimensionIndexPointer = tag_for_keyword(
                    'FrameLabel'
                )
                frame_label_index.FunctionalGroupPointer = tag_for_keyword(
                    'FrameContentSequence'
                )
                frame_label_index.DimensionOrganizationUID = dim_uid
                frame_label_index.DimensionDescriptionLabel = 'Frame Label'
                self.append(frame_label_index)
        else:
            raise ValueError(
                f'Unknown coordinate system "{self._coordinate_system}"'
            )

        # Check that the resulting sequence does not contain duplicate
        # attributes
        ptrs = {item.DimensionIndexPointer for item in self}
        if len(ptrs) < len(self):
            raise ValueError(
                'Specified channel dimensions lead to duplicate dimension '
                'indices.'
            )

    def get_plane_positions_of_image(
        self,
        image: Dataset
    ) -> list[PlanePositionSequence]:
        """Gets plane positions of frames in multi-frame image.

        Parameters
        ----------
        image: Dataset
            Multi-frame image

        Returns
        -------
        List[highdicom.PlanePositionSequence]
            Plane position of each frame in the image

        Note
        ----

        This method now defers entirely to
        :func:`highdicom.utils.get_plane_positions_of_image`, and the latter
        should be preferred in user code.

        """
        return get_plane_positions_of_image(image)

    def get_plane_positions_of_series(
        self,
        images: Sequence[Dataset]
    ) -> list[PlanePositionSequence]:
        """Gets plane positions for series of single-frame images.

        Parameters
        ----------
        images: Sequence[Dataset]
            Series of single-frame images

        Returns
        -------
        List[highdicom.PlanePositionSequence]
            Plane position of each frame in the image

        Note
        ----

        This method now defers entirely to
        :func:`highdicom.utils.get_plane_positions_of_series`, and the latter
        should be preferred in user code.

        """
        return get_plane_positions_of_series(images)

    def get_index_position(self, pointer: str) -> int:
        """Get relative position of a given dimension in the dimension index.

        Parameters
        ----------
        pointer: str
            Name of the dimension (keyword of the attribute),
            e.g., ``"ReferencedSegmentNumber"``

        Returns
        -------
        int
            Zero-based relative position

        Examples
        --------
        >>> dimension_index = DimensionIndexSequence("SLIDE")
        >>> i = dimension_index.get_index_position("ReferencedSegmentNumber")
        >>> dimension_description = dimension_index[i]
        >>> dimension_description
        (0020, 9164) Dimension Organization UID          ...
        (0020, 9165) Dimension Index Pointer             AT: (0062, 000b)
        (0020, 9167) Functional Group Pointer            AT: (0062, 000a)
        (0020, 9421) Dimension Description Label         LO: 'Segment Number'

        """
        indices = [
            i
            for i, indexer in enumerate(self)
            if indexer.DimensionIndexPointer == tag_for_keyword(pointer)
        ]
        if len(indices) == 0:
            raise ValueError(
                f'Dimension index does not contain a dimension "{pointer}".'
            )
        return indices[0]

    def get_index_values(
        self,
        plane_positions: Sequence[PlanePositionSequence],
        image_orientation: Sequence[float] | None = None,
        index_convention: (
            str |
            Sequence[PixelIndexDirections | str]
        ) = (
            PixelIndexDirections.R,
            PixelIndexDirections.D,
        ),
        handedness: AxisHandedness | str = AxisHandedness.RIGHT_HANDED,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get values of indexed attributes that specify position of planes.

        Parameters
        ----------
        plane_positions: Sequence[highdicom.PlanePositionSequence]
            Plane position of frames in a multi-frame image or in a series of
            single-frame images.
        image_orientation: Union[Sequence[float], None], optional
            An image orientation to use to order frames within a 3D coordinate
            system. By default (if ``image_orientation`` is ``None``), the
            plane positions are ordered using their raw numerical values and
            not along any particular spatial vector. If ``image_orientation``
            is provided, planes are ordered along the positive direction of the
            vector normal to the specified. Should be a sequence of 6 floats.
            This is only valid when plane position inputs contain only the
            ImagePositionPatient.
        index_convention: Sequence[Union[highdicom.enum.PixelIndexDirections, str]], optional
            Convention used to determine how to order frames if
            ``image_orientation`` is specified. Should be a sequence of two
            :class:`highdicom.enum.PixelIndexDirections` or their string
            representations, giving in order, the indexing conventions used for
            specifying pixel indices. For example ``('R', 'D')`` means that the
            first pixel index indexes the columns from left to right, and the
            second pixel index indexes the rows from top to bottom (this is the
            convention typically used within DICOM). As another example ``('D',
            'R')`` would switch the order of the indices to give the convention
            typically used within NumPy.

            Alternatively, a single shorthand string may be passed that combines
            the string representations of the two directions. So for example,
            passing ``'RD'`` is equivalent to passing ``('R', 'D')``.

            This is used in combination with the ``handedness`` to determine
            the positive direction used to order frames.
        handedness: Union[highdicom.enum.AxisHandedness, str], optional
            Choose the frame order such that the frame axis creates a
            coordinate system with this handedness in the when combined with
            the within-frame convention given by ``index_convention``.

        Returns
        -------
        dimension_index_values: numpy.ndarray
            Array of dimension index values. The first dimension corresponds
            to the items in the input plane_positions sequence. The second
            dimension corresponds to the dimensions of the dimension index.
            The third dimension (if any) corresponds to the multiplicity
            of the values, and is omitted if this is 1 for all dimensions.
        plane_indices: numpy.ndarray
            1D array of planes indices for sorting frames according to their
            spatial position specified by the dimension index

        Note
        ----
        Includes only values of indexed attributes that specify the spatial
        position of planes relative to the total pixel matrix or the frame of
        reference, and excludes values of the Referenced Segment Number
        attribute.

        """  # noqa: E501
        if self._coordinate_system is None:
            raise RuntimeError(
                'Cannot calculate index values for multiple plane '
                'positions when images do not exist within a frame of '
                'reference.'
            )

        # For each spatial dimension obtain the value of the attribute that the
        # Dimension Index Pointer points to in the element of the Plane
        # Position Sequence or Plane Position Slide Sequence. Per definition,
        # this is the Image Position Patient attribute in case of the patient
        # coordinate system, or the X/Y/Z Offset In Slide Coordinate System and
        # the Column/Row Position in Total Image Pixel Matrix attributes in
        # case of the the slide coordinate system.
        indexers = [
            dim_ind for dim_ind in self
            if dim_ind.DimensionIndexPointer in _SPATIAL_TAGS
        ]
        plane_position_values = np.array([
            [
                np.array(p[0][indexer.DimensionIndexPointer].value)
                for indexer in indexers
            ]
            for p in plane_positions
        ])

        if image_orientation is not None:
            if not hasattr(plane_positions[0][0], 'ImagePositionPatient'):
                raise ValueError(
                    'Provided "image_orientation" is only valid when '
                    'plane_positions contain the ImagePositionPatient.'
                )
            normal_vector = get_normal_vector(
                image_orientation,
                index_convention=index_convention,
                handedness=handedness,
            )
            origin_distances = _get_slice_distances(
                plane_position_values[:, 0, :],
                normal_vector,
            )
            _, plane_sort_indices = np.unique(
                origin_distances,
                return_index=True,
            )
        else:
            # Build an array that can be used to sort planes according to the
            # Dimension Index Value based on the order of the items in the
            # Dimension Index Sequence.
            _, plane_sort_indices = np.unique(
                plane_position_values,
                axis=0,
                return_index=True
            )

        if len(plane_sort_indices) != len(plane_positions):
            raise ValueError(
                'Input image/frame positions are not unique according to the '
                'Dimension Index Pointers. The generated segmentation would be '
                'ambiguous. Ensure that source images/frames have distinct '
                'locations.'
            )

        return (plane_position_values, plane_sort_indices)

    def get_index_keywords(self) -> list[str]:
        """Get keywords of attributes that specify the position of planes.

        Returns
        -------
        List[str]
            Keywords of indexed attributes

        Note
        ----
        Includes only keywords of indexed attributes that specify the spatial
        position of planes relative to the total pixel matrix or the frame of
        reference, and excludes the keyword of the Referenced Segment Number
        attribute.

        Examples
        --------
        >>> dimension_index = DimensionIndexSequence('SLIDE')
        >>> plane_positions = [
        ...     PlanePositionSequence('SLIDE', [10.0, 0.0, 0.0], [1, 1]),
        ...     PlanePositionSequence('SLIDE', [30.0, 0.0, 0.0], [1, 2]),
        ...     PlanePositionSequence('SLIDE', [50.0, 0.0, 0.0], [1, 3])
        ... ]
        >>> values, indices = dimension_index.get_index_values(plane_positions)
        >>> names = dimension_index.get_index_keywords()
        >>> for name in names:
        ...     print(name)
        RowPositionInTotalImagePixelMatrix
        ColumnPositionInTotalImagePixelMatrix
        XOffsetInSlideCoordinateSystem
        YOffsetInSlideCoordinateSystem
        ZOffsetInSlideCoordinateSystem
        >>> index = names.index("XOffsetInSlideCoordinateSystem")
        >>> print(values[:, index])
        [10. 30. 50.]

        """
        return [
            keyword_for_tag(indexer.DimensionIndexPointer)
            for indexer in self
            if indexer.DimensionIndexPointer in _SPATIAL_TAGS
        ]


class _Image(SOPClass):

    """Base class representing a general DICOM image.

    An "image" is any object representing an Image Information Entity.

    This class serves as a base class for specific image types, including
    Segmentations and Parametric Maps, as well as the general Image base class.

    """

    _coordinate_system: CoordinateSystemNames | None
    _is_tiled_full: bool
    _has_frame_references: bool
    _dim_ind_pointers: list[BaseTag]
    # Mapping of tag value to (index column name, val column name(s))
    _dim_ind_col_names: dict[int, tuple[str, str | tuple[str, ...] | None]]
    _db_con: sqlite3.Connection
    _file_reader: ImageFileReader | None

    @classmethod
    def from_dataset(
        cls,
        dataset: Dataset,
        copy: bool = True,
    ) -> Self:
        """Create an Image from an existing pydicom Dataset.

        Parameters
        ----------
        dataset: pydicom.Dataset
            Dataset representing an image.
        copy: bool
            If True, the underlying dataset is deep-copied such that the
            original dataset remains intact. If False, this operation will
            alter the original dataset in place.

        Returns
        -------
        Self:
            Image object from the input dataset.

        """
        if not isinstance(dataset, Dataset):
            raise TypeError(
                'Dataset must be of type pydicom.dataset.Dataset.'
            )
        _check_little_endian(dataset)

        # Checks on integrity of input dataset
        if copy:
            im = deepcopy(dataset)
        else:
            im = dataset
        im.__class__ = cls
        im = cast(Self, im)

        im._build_luts()
        return im

    @property
    def number_of_frames(self) -> int:
        """int: Number of frames in the image."""
        return self.get('NumberOfFrames', 1)

    def _get_color_type(self) -> _ImageColorType:
        """_ImageColorType: Color type of the image."""
        return _deduce_color_type(self)

    @property
    def is_tiled(self) -> bool:
        """bool: Whether the image is a tiled multi-frame image."""
        return is_tiled_image(self)

    @property
    def coordinate_system(self) -> CoordinateSystemNames | None:
        """highdicom.CoordinateSystemNames | None: Frame-of-reference
        coordinate system, if any, within which the image exists.

        """
        return self._coordinate_system

    def _init_multiframe_image(
        self,
        pixel_array: np.ndarray | Volume,
        *,
        source_images: Sequence[Dataset],
        image_type: Sequence[str],
        photometric_interpretation: PhotometricInterpretationValues | str,
        bits_allocated: int,
        functional_groups_module: str,
        derivation: CodedConcept,
        bits_stored: int | None = None,
        samples_per_pixel: int = 1,
        planar_configuration: (
            PlanarConfigurationValues | int
        ) = PlanarConfigurationValues.COLOR_BY_PIXEL,
        pixel_representation: (
            PixelRepresentationValues | int
        ) = PixelRepresentationValues.UNSIGNED_INTEGER,
        contains_recognizable_visual_features: bool | None = None,
        burned_in_annotation: bool | None = None,
        use_default_pixel_value_transformation: bool = False,
        shared_voi_lut_transformations: (
            Sequence[VOILUTTransformation] | None
        ) = None,
        palette_color_lut_transformation: PaletteColorLUTTransformation | None,
        icc_profile: bytes | None = None,
        pixel_measures: PixelMeasuresSequence | None = None,
        plane_orientation: PlaneOrientationSequence | None = None,
        plane_positions: Sequence[PlanePositionSequence] | None = None,
        omit_empty_frames: bool = False,
        workers: int | Executor = 0,
        dimension_organization_type: (
            DimensionOrganizationTypeValues |
            str |
            None
        ) = None,
        tile_pixel_array: bool = False,
        tile_size: Sequence[int] | None = None,
        further_source_images: Sequence[Dataset] | None = None,
        pyramid_label: str | None = None,
        pyramid_uid: str | None = None,
        use_extended_offset_table: bool = False,
        pixel_data_keyword: PixelDataKeywords = PixelDataKeywords.PIXEL_DATA,
        channel_values: Sequence[Any] | None = None,  # TODO generalize
        add_channel_callback: (
            Callable[[Dataset, Any], Dataset] | None
        ) = None,  # TODO generalize
        channel_dimension_index: ChannelDescriptor | None = None,
        preprocess_channel_callback: Callable[
            [np.ndarray, Any, int], np.ndarray
        ] | None = None,
    ):
        """

        Parameters
        ----------
        pixel_array: np.ndarray | highdicom.Volume
            Pixel array for new image. Can be 2D, 3D (with frames stacked down
            first axis), or 4D (with frames stacked down first axis and
            channels stacked down last axis),
        source_images: Sequence[pydicom.Dataset]
            Source images from which the new image was derived. May be single
            frame or mulitframr. If ``plane_positions`` is not provided and
            ``pixel_array`` is not a volume, there must be correspondence
            between each frame in pixel array and the frames within the source
            images.
        image_type: Sequence[str]
            Image type of the new image.
        photometric_interpretation: PhotometricInterpretationValues | str
            Photometric interpretation of the new image.
        bits_allocated: int
            Bits allocated in the new image.
        functional_groups_module: str
            Name of the functional groups module used by this IOD.
        derivation: highdicom.sr.CodedConcept
            Coded description of the derivation of the frames from the source
            frames to include in the DerivationCodeSequence.
        bits_stored: int | None = None, optional
            Bits stored in the new image. Assumed equal to ``bits_allocated``
            if not specified.
        samples_per_pixel: int = 1,
            Samples per pixel in the new image.
        planar_configuration: highdicom.PlanarConfigurationValues | int, optional
            Planar configuration of the new image.
        pixel_representation: highdicom.PixelRepresentationValues | int, optional
            Pixel representation for the new image.
        contains_recognizable_visual_features: bool | None, optional
            Whether the image contains recognizable visible features
        burned_in_annotation: bool | None, optional
            Whether the image contains burned in annotations
        use_default_pixel_value_transformation: bool, optional
            Whether to include a default pixel value transform (slope 1,
            intercept 0).
        shared_voi_lut_transformations: Sequence[highdicom.VOILUTTransformation] | None, optional
            Sequence of VOI LUT transformations shared by all frames (per-frame
            transforms should be added via callbacks).
        palette_color_lut_transformation: highdicom.PaletteColorLUTTransformation | None, optional
            Palette color LUT for the new image.
        icc_profile: bytes | None, optional
            ICC profile for the new image.
        pixel_measures: PixelMeasuresSequence | None, optional
            Pixel measures for the new image.
        plane_orientation: highdicom.PlaneOrientationSequence | None, optional
            Plane orientation for the new image.
        plane_positions: Sequence[highdicom.PlanePositionSequence] | None, optional
            Plane positions of each plane in ``pixel_array``.
        omit_empty_frames: bool,
            Whether to omit empty frames in pixel array (those containing only 0).
        workers: int | concurrent.futures.Executor, optional
            Number of workers or executor object to use for multiprocessing for
            frame compression.
        dimension_organization_type: highdicom.DimensionOrganizationTypeValues | str | None, optional
            Dimension organization type of the new image.
        tile_pixel_array: bool = False,
            Whether to automatically tile the input pixel array.
        tile_size: Sequence[int] | None, optional
            Tile size to use when automatically tiling the input pixel array.
            If not specified, the tile size of the source images is used.
        further_source_images: Sequence[Dataset] | None, optional
            Further source images. These are referenced in the new image, but
            not used to define the locations of the pixel array.
        pyramid_label: str | None, optional
            Pyramid label for the new image.
        pyramid_uid: str | None = None, optional
            Pyramid UID for the new image.
        use_extended_offset_table: bool, optional
            Whether to use an extended offset table.
        pixel_data_keyword: highdicom.PixelDataKeywords, optional
            Pixel data keyword used in the new image.
        channel_values: Sequence[Any] | None, optional
            If channels are to be included in the new image, the values of the
            channel dimension for each channel. The length of this list defines
            the number of channels. The value can be any type, and is added to
            the relevant functional group using ``add_channel_callback``.
        add_channel_callback: Callable[[Dataset, Any], Dataset] | None, optional
            Callback used to add channel information to the functional groups.
            Accepts the dataset (item of the shared or per-frame functional
            groups sequence) to which the channel information should be added
            and the value to add, and returns the updated dataset. Required if
            channel_values is not None, and may not be passed otherwise.
        channel_dimension_index: highdicom.ChannelDescriptor | None, optional
            If there is a channel dimension and it should be included in the
            dimension index sequence, provide the descriptor of the relevant
            attribute here. Otherwise, pass ``None``. It is not required that
            the channel, if present, be included in the DimensionIndexSequence.
        preprocess_channel_callback: Callable[[np.ndarray, Any, int], np.ndarray]
            Callback used to process pixel data to store as a particular
            channel. This callback should accept the pixel data corresponding
            to a single plane, the channel value, and the channel index, and
            return pixel data for the channel. If omitted, a simple index
            operation down the last dimension is performed using the channel
            index, and the channel value is ignored. The only use case for this
            currently is extracting a single segment corresponding to the
            segment value from a segmentation frame when creating a binary
            segmentation from a label map input.

        """  # noqa: E501
        uniqueness_criteria = {
            (
                image.StudyInstanceUID,
                image.SeriesInstanceUID,
                image.Rows,
                image.Columns,
                getattr(image, 'FrameOfReferenceUID', None),
            )
            for image in source_images
        }
        if len(uniqueness_criteria) > 1:
            raise ValueError(
                'Source images must all be part of the same series and must '
                'have the same image dimensions (number of rows/columns).'
            )

        src_img = source_images[0]
        is_multiframe = is_multiframe_image(src_img)
        is_tiled = is_tiled_image(src_img)
        if is_multiframe and len(source_images) > 1:
            raise ValueError(
                'Only one source image should be provided in case images '
                'are multi-frame images.'
            )

        # Frame of Reference
        has_ref_frame_uid = hasattr(src_img, 'FrameOfReferenceUID')
        if has_ref_frame_uid:
            self.FrameOfReferenceUID = src_img.FrameOfReferenceUID
            self.PositionReferenceIndicator = getattr(
                src_img,
                'PositionReferenceIndicator',
                None
            )
        else:
            # Only allow missing FrameOfReferenceUID if it is not required
            # for this IOD
            usage = get_module_usage('frame-of-reference', src_img.SOPClassUID)
            if usage == ModuleUsageValues.MANDATORY:
                raise ValueError(
                    "Source images have no Frame Of Reference UID, but it is "
                    "required by the IOD."
                )

        self._coordinate_system = get_image_coordinate_system(src_img)

        if self._coordinate_system is None:
            # It may be possible to generalize this, but for now only a single
            # source frame is permitted when there is no coordinate system
            if (
                len(source_images) > 1 or
                (is_multiframe and src_img.NumberOfFrames > 1)
            ):
                raise ValueError(
                    "Only a single frame is supported when the source "
                    "image has no Frame of Reference UID."
                )
            if plane_positions is not None:
                raise TypeError(
                    "If source images have no Frame Of Reference UID, the "
                    'argument "plane_positions" may not be specified since the '
                    "segmentation pixel array must be spatially aligned with "
                    "the source images."
                )
            if plane_orientation is not None:
                raise TypeError(
                    "If source images have no Frame Of Reference UID, the "
                    'argument "plane_orientation" may not be specified since '
                    "the provided pixel array must be spatially aligned "
                    "with the source images."
                )

        # (Float/DoubleFloat) Image Pixel module
        self.BitsAllocated = bits_allocated
        self.SamplesPerPixel = samples_per_pixel
        if samples_per_pixel > 1:
            self.PlanarConfiguration = PlanarConfigurationValues(
                planar_configuration
            ).value
        photometric_interpretation = PhotometricInterpretationValues(
            photometric_interpretation
        )
        self.PhotometricInterpretation = photometric_interpretation.value

        pixel_data_keyword = PixelDataKeywords(pixel_data_keyword)

        if pixel_data_keyword == PixelDataKeywords.PIXEL_DATA:
            # Attributes in the Image Pixel Module but not the
            # Float/DoubleFloat Image Pixel modules
            if bits_stored is None:
                bits_stored = bits_allocated
            self.BitsStored = bits_stored
            self.HighBit = bits_allocated - 1
            self.PixelRepresentation = PixelRepresentationValues(
                pixel_representation
            ).value

        # General Image module
        self.ImageType = list(image_type)
        if burned_in_annotation is not None:
            self.BurnedInAnnotation = (
                'YES' if burned_in_annotation else 'NO'
            )
        if contains_recognizable_visual_features is not None:
            self.RecognizableVisualFeatures = (
                'YES' if contains_recognizable_visual_features else 'NO'
            )
        self.PresentationLUTShape = (
            'INVERSE'
            if photometric_interpretation ==
            PhotometricInterpretationValues.MONOCHROME1
            else 'IDENTITY'
        )

        if palette_color_lut_transformation is not None:
            _add_palette_color_lookup_table_attributes(
                self,
                palette_color_lut_transformation,
            )

        if icc_profile is not None:
            _add_icc_profile_attributes(self, icc_profile)

        self._add_source_image_references(
            source_images=source_images,
            further_source_images=further_source_images,
        )

        self._init_pyramid(
            pyramid_label=pyramid_label,
            pyramid_uid=pyramid_uid,
            is_tiled=is_tiled,
        )

        self.LossyImageCompression = getattr(
            src_img,
            'LossyImageCompression',
            '00'
        )
        if self.LossyImageCompression == '01':
            if 'LossyImageCompressionRatio' in src_img:
                self.LossyImageCompressionRatio = \
                    src_img.LossyImageCompressionRatio
            if 'LossyImageCompressionMethod' in src_img:
                self.LossyImageCompressionMethod = \
                    src_img.LossyImageCompressionMethod

        volume_geometry: VolumeGeometry | None = None
        if isinstance(pixel_array, Volume):
            volume_geometry = pixel_array.get_geometry()
            (
                pixel_array,
                plane_positions,
                plane_orientation,
                pixel_measures,
            ) = self._get_spatial_data_from_volume(
                volume=pixel_array,
                coordinate_system=get_image_coordinate_system(src_img),
                frame_of_reference_uid=src_img.FrameOfReferenceUID,
                plane_positions=plane_positions,
                plane_orientation=plane_orientation,
                pixel_measures=pixel_measures,
            )

        pixel_array = cast(np.ndarray, pixel_array)

        if pixel_array.ndim == 2:
            pixel_array = pixel_array[np.newaxis, ...]
        if pixel_array.ndim not in [3, 4]:
            raise ValueError('Pixel array must be a 2D, 3D, or 4D array.')

        if (channel_values is None) != (add_channel_callback is None):
            raise TypeError(
                "Argument 'add_channel_callback' should be provided if and "
                "only if 'channel_values' is provided."
            )

        if tile_pixel_array and not is_tiled:
            raise ValueError(
                'When argument "tile_pixel_array" is True, the source image '
                'must be a tiled image.'
            )
        if tile_pixel_array and pixel_array.shape[0] != 1:
            raise ValueError(
                'When argument "tile_pixel_array" is True, the input pixel '
                'array must contain only one "frame" representing the '
                'entire pixel matrix.'
            )

        # Image Pixel
        if tile_pixel_array:
            # By default use the same tile size as the source image (even if
            # they are not spatially aligned)
            tile_size = tile_size or (src_img.Rows, src_img.Columns)
            self.Rows, self.Columns = (tile_size)
        else:
            self.Rows = pixel_array.shape[1]
            self.Columns = pixel_array.shape[2]

        channel_is_indexed = channel_dimension_index is not None
        if dimension_organization_type is not None:
            dimension_organization_type = DimensionOrganizationTypeValues(
                dimension_organization_type
            )

        if (
            dimension_organization_type is not None and
            dimension_organization_type ==
            DimensionOrganizationTypeValues.TILED_FULL
        ):
            # Do not include dimension index sequence for tiled full since
            # there are no functional groups for the index to point to
            dim_org_uid = UID()
        else:
            self.DimensionIndexSequence = _DimensionIndexSequence(
                coordinate_system=self._coordinate_system,
                functional_groups_module=functional_groups_module,
                channel_dimensions=(
                    [channel_dimension_index] if channel_is_indexed else None
                ),
            )
            dim_org_uid = (
                self
                .DimensionIndexSequence[0]
                .DimensionOrganizationUID
            )

        (
            plane_positions,
            plane_orientation,
            pixel_measures,
            plane_position_values,
            plane_tile_positions,
            plane_sort_index,
            derivation_source_image_items,
        ) = self._prepare_spatial_metadata(
            plane_positions=plane_positions,
            plane_orientation=plane_orientation,
            pixel_measures=pixel_measures,
            source_images=source_images,
            further_source_images=further_source_images or [],
            tile_pixel_array=tile_pixel_array,
            tile_size=tile_size,
            frame_shape=pixel_array.shape[1:3],
            number_of_planes=pixel_array.shape[0],
            dimension_organization_type=dimension_organization_type,
            volume_geometry=volume_geometry,
        )

        # Shared functional groups
        sffg_item = Dataset()
        if (
            self._coordinate_system is not None and
            self._coordinate_system == CoordinateSystemNames.PATIENT
        ):
            sffg_item.PlaneOrientationSequence = plane_orientation

            # Automatically populate the spacing between slices in the
            # pixel measures if it was not provided. This is done on the
            # initial plane positions, before any removals, to give the
            # receiver more information about how to reconstruct a volume
            # from the frames in the case that slices are omitted
            if 'SpacingBetweenSlices' not in pixel_measures[0]:
                ori = plane_orientation[0].ImageOrientationPatient
                slice_spacing, _ = get_volume_positions(
                    image_positions=plane_position_values,
                    image_orientation=ori,
                )
                if slice_spacing is not None:
                    pixel_measures[0].SpacingBetweenSlices = (
                        format_number_as_ds(slice_spacing)
                    )

        if pixel_measures is not None:
            sffg_item.PixelMeasuresSequence = pixel_measures

        # If there is only a single channel value, add it to the shared
        # functional groups
        if channel_values is not None and len(channel_values) == 1:
            sffg_item = add_channel_callback(sffg_item, channel_values[0])

            # Set to None so this is not used for per-frame items later
            add_channel_callback = None

        if use_default_pixel_value_transformation:
            # Identity Pixel Value Transformation
            transformation_item = Dataset()
            transformation_item.RescaleIntercept = 0
            transformation_item.RescaleSlope = 1
            transformation_item.RescaleType = 'US'
            sffg_item.PixelValueTransformationSequence = [transformation_item]

        if shared_voi_lut_transformations is not None:
            sffg_item.FrameVOILUTSequence = shared_voi_lut_transformations

        self.SharedFunctionalGroupsSequence = [sffg_item]

        # Find indices such that empty planes are removed
        if omit_empty_frames:
            if tile_pixel_array:
                included_plane_indices, is_empty = \
                    self._get_nonempty_tile_indices(
                        pixel_array,
                        plane_positions=plane_positions,
                        rows=self.Rows,
                        columns=self.Columns,
                    )
            else:
                included_plane_indices, is_empty = \
                    self._get_nonempty_plane_indices(pixel_array)
            if is_empty:
                # Cannot omit empty frames when all frames are empty
                omit_empty_frames = False
                included_plane_indices = range(len(plane_positions))
            else:
                # Remove all empty plane positions from the list of sorted
                # plane position indices
                included_plane_indices_set = set(included_plane_indices)
                plane_sort_index = [
                    ind for ind in plane_sort_index
                    if ind in included_plane_indices_set
                ]
        else:
            included_plane_indices = range(len(plane_positions))

        # Multi-frame Dimension
        dimension_organization_type = self._check_tiled_dimension_organization(
            dimension_organization_type=dimension_organization_type,
            is_tiled=is_tiled,
            omit_empty_frames=omit_empty_frames,
            plane_positions=plane_positions,
            tile_pixel_array=tile_pixel_array,
            rows=self.Rows,
            columns=self.Columns,
            num_channels=1 if channel_values is None else len(channel_values),
        )

        dimension_organization = Dataset()
        dimension_organization.DimensionOrganizationUID = dim_org_uid
        self.DimensionOrganizationSequence = [dimension_organization]

        if (
            self._coordinate_system is not None and
            self._coordinate_system == CoordinateSystemNames.SLIDE and
            dimension_organization_type !=
            DimensionOrganizationTypeValues.TILED_FULL
        ):
            # Get unique values of attributes in the Plane Position Slide
            # Sequence, which defines the position of the plane with respect to
            # the three dimensional slide coordinate system. These can
            # subsequently be used to look up the relative position of a plane
            # relative to the indexed dimension.
            unique_dimension_values = [
                np.unique(
                    plane_tile_positions[included_plane_indices, index],
                    axis=0
                )
                for index in [0, 1]
            ]
        else:
            unique_dimension_values = [None]

        if self._coordinate_system == CoordinateSystemNames.PATIENT:
            inferred_dim_org_type = None

            # To be considered "3D", an segmentation should have frames that
            # are differentiated only by location. This rules out any image
            # with channels where there is more than a single channel value
            # Further, only images with multiple spatial positions in the final
            # image should be considered to have 3D dimension organization type
            if (
                len(included_plane_indices) > 1 and
                (
                    channel_values is None or
                    len(channel_values) == 1
                )
            ):
                # Calculate the spacing using only the included planes, and
                # enforce ordering
                ori = plane_orientation[0].ImageOrientationPatient
                spacing, _ = get_volume_positions(
                    image_positions=plane_position_values[
                        included_plane_indices, :
                    ],
                    image_orientation=ori,
                    sort=False,
                )
                if spacing is not None and spacing > 0.0:
                    inferred_dim_org_type = (
                        DimensionOrganizationTypeValues.THREE_DIMENSIONAL
                    )

            if (
                dimension_organization_type ==
                DimensionOrganizationTypeValues.THREE_DIMENSIONAL
            ) and inferred_dim_org_type is None:
                raise ValueError(
                    'Dimension organization "3D" has been specified, '
                    'but the source image is not a regularly-spaced 3D '
                    'volume.'
                )
            dimension_organization_type = inferred_dim_org_type

        if dimension_organization_type is not None:
            self.DimensionOrganizationType = dimension_organization_type.value

        is_encaps = self.file_meta.TransferSyntaxUID.is_encapsulated
        process_pool: Executor | None = None

        if not isinstance(workers, (int, Executor)):
            raise TypeError(
                'Argument "workers" must be of type int or '
                'concurrent.futures.Executor (or a derived class).'
            )
        using_multiprocessing = (
            isinstance(workers, Executor) or workers != 0
        )

        # List of frames. In the case of native transfer syntaxes, we will
        # collect a list of frames as flattened NumPy arrays for bitpacking at
        # the end. In the case of encapsulated transfer syntaxes with no
        # workers, we will accumulate a list of encoded frames to encapsulate
        # at the end
        frames: list[bytes] | list[np.ndarray] = []
        frame_futures: list[Future] = []

        # In the case of native encoding when the number pixels in a frame is
        # not a multiple of 8. This array carries "leftover" pixels that
        # couldn't be encoded in previous iterations, to future iterations. This
        # saves having to keep the entire un-endoded array in memory, which can
        # get extremely heavy on memory in the case of very large arrays
        remainder_pixels = np.empty((0, ), dtype=np.uint8)

        if is_encaps:
            if using_multiprocessing:
                # In the case of encapsulated transfer syntaxes with multiple
                # workers, we will accumulate a list of encoded frames to
                # encapsulate at the end

                # Use the existing executor or create one
                if isinstance(workers, Executor):
                    process_pool = workers
                else:
                    # If workers is negative, pass None to use all processors
                    process_pool = ProcessPoolExecutor(
                        workers if workers > 0 else None
                    )

            # Parameters to use when calling the encode_frame function in
            # either of the above two cases
            encode_frame_kwargs = dict(
                transfer_syntax_uid=self.file_meta.TransferSyntaxUID,
                bits_allocated=self.BitsAllocated,
                bits_stored=self.BitsStored,
                photometric_interpretation=self.PhotometricInterpretation,
                pixel_representation=self.PixelRepresentation
            )
        else:
            if using_multiprocessing:
                warnings.warn(
                    "Setting workers != 0 or passing an instance of "
                    "concurrent.futures.Executor when using a non-encapsulated "
                    "transfer syntax has no effect.",
                    UserWarning,
                    stacklevel=2,
                )
                using_multiprocessing = False

        # Information about individual frames is placed into the
        # PerFrameFunctionalGroupsSequence. Note that a *very* significant
        # efficiency gain is observed when building this as a Python list
        # rather than a pydicom sequence, and then converting to a pydicom
        # sequence at the end
        pffg_sequence: list[Dataset] = []

        # Two different default callbacks, which to use depends on the situation
        def preprocess_channel_identity(
            arr: np.ndarray,
            _: Any,  # value (unused)
            __: int,  # index (unused)
        ):
            return arr

        def preprocess_channel_index(
            arr: np.ndarray,
            _: Any,
            ind: int
        ):
            return arr[:, :, ind]

        if channel_values is None:
            if self._coordinate_system is None:
                # If there are no channels nor any spatial indices, we need to
                # create some dimension to index down
                channel_values = ["Frame"]

                # Function to use as callback to add the segment identification
                def _add_frame_label(
                    pffg_item: Dataset,
                    frame_label: str,
                ):
                    pffg_item.FrameContentSequence[0].add(
                        DataElement(
                            0x00209453,  # FrameLabel
                            'LO',
                            frame_label,
                        )
                    )
                    return pffg_item

                add_channel_callback = _add_frame_label
                preprocess_channel_callback = preprocess_channel_identity

                channel_is_indexed = True
            else:
                # Placeholder used just to have something to iterate over to
                # get a single loop over plane positions
                channel_values = [None]

        if preprocess_channel_callback is None:
            # Default channel callback just indexes down the final dimension
            if pixel_array.ndim == 4:
                preprocess_channel_callback = preprocess_channel_index
                if (
                    channel_values is None or
                    len(channel_values) != pixel_array.shape[3]
                ):
                    raise ValueError(
                        "Number of channel values must match final "
                        "dimension of the pixel array."
                    )
            else:
                preprocess_channel_callback = preprocess_channel_identity

        # Main frame loop: encode frames and create per-frame functional groups
        for channel_index, channel_value in enumerate(channel_values):

            for plane_dim_ind, plane_index in enumerate(plane_sort_index, 1):

                if tile_pixel_array:
                    if (
                        dimension_organization_type ==
                        DimensionOrganizationTypeValues.TILED_FULL
                    ):
                        row_offset = int(
                            plane_tile_positions[plane_index, 0]
                        )
                        column_offset = int(
                            plane_tile_positions[plane_index, 1]
                        )
                    else:
                        pos = plane_positions[plane_index][0]
                        row_offset = pos.RowPositionInTotalImagePixelMatrix
                        column_offset = (
                            pos.ColumnPositionInTotalImagePixelMatrix
                        )

                    plane_array = get_tile_array(
                        pixel_array[0],
                        row_offset=row_offset,
                        column_offset=column_offset,
                        tile_rows=self.Rows,
                        tile_columns=self.Columns,
                    )
                else:
                    # Select the relevant existing frame
                    plane_array = pixel_array[plane_index]

                if channel_value is None:
                    # Deal with all segments at once
                    channel_array = plane_array
                else:
                    channel_array = preprocess_channel_callback(
                        plane_array,
                        channel_value,
                        channel_index,
                    )

                # Even though completely empty planes were removed earlier,
                # there may still be planes in which this specific segment is
                # absent. Such frames should be removed
                if omit_empty_frames and not np.any(channel_array):
                    logger.debug(
                        f'skip empty plane {plane_index} of channel '
                        f'#{channel_index}'
                    )
                    continue

                # Log a debug message
                if channel_value is None:
                    msg = f'add plane #{plane_index}'
                else:
                    msg = (
                        f'add plane #{plane_index} for channel '
                        f'#{channel_value}'
                    )
                logger.debug(msg)

                if (
                    dimension_organization_type !=
                    DimensionOrganizationTypeValues.TILED_FULL
                ):
                    # No per-frame functional group for TILED FULL

                    # Get the item of the PerFrameFunctionalGroupsSequence for
                    # this segmentation frame
                    if self._coordinate_system is not None:
                        if (
                            self._coordinate_system ==
                            CoordinateSystemNames.SLIDE
                        ):
                            plane_pos_val = plane_tile_positions[plane_index]
                            try:
                                spatial_dimension_index_values = [
                                    int(
                                        np.where(
                                            unique_dimension_values[idx] == pos
                                        )[0][0] + 1
                                    )
                                    for idx, pos in enumerate(plane_pos_val)
                                ]
                            except IndexError as error:
                                raise IndexError(
                                    'Could not determine position of plane '
                                    f'#{plane_index} in three dimensional '
                                    'coordinate system based on dimension '
                                    f'index values: {error}'
                                ) from error
                        else:
                            spatial_dimension_index_values = [plane_dim_ind]
                    else:
                        spatial_dimension_index_values = []

                    plane_derivation_items = (
                        derivation_source_image_items[plane_index]
                        if derivation_source_image_items is not None else None
                    )

                    if channel_value is not None and channel_is_indexed:
                        channel_dimension_index_values = [
                            int(channel_index) + 1
                        ]
                    else:
                        channel_dimension_index_values = []

                    dimension_index_values = [
                        *channel_dimension_index_values,
                        *spatial_dimension_index_values,
                    ]

                    pffg_item = self._get_pffg_item(
                        dimension_index_values=dimension_index_values,
                        plane_position=plane_positions[plane_index],
                        derivation_source_image_items=plane_derivation_items,
                        coordinate_system=self._coordinate_system,
                        derivation=derivation,
                    )

                    if add_channel_callback is not None:
                        # Add the channel information to the per-frame item
                        pffg_item = add_channel_callback(
                            pffg_item,
                            channel_value,
                        )

                    pffg_sequence.append(pffg_item)

                # Add the segmentation pixel array for this frame to the list
                if is_encaps:
                    if process_pool is None:
                        # Encode this frame and add resulting bytes to the list
                        # for encapsulation at the end
                        frames.append(
                            encode_frame(
                                channel_array,
                                **encode_frame_kwargs,
                            )
                        )
                    else:
                        # Submit this frame for encoding this frame and add the
                        # future to the list for encapsulation at the end
                        future = process_pool.submit(
                            encode_frame,
                            array=channel_array,
                            **encode_frame_kwargs,
                        )
                        frame_futures.append(future)
                else:
                    flat_array = channel_array.flatten()
                    if (
                        self.BitsAllocated == 1 and
                        (self.Rows * self.Columns) // 8 != 0
                    ):
                        # Need to encode a multiple of 8 pixels at a time
                        full_array = np.concatenate(
                            [remainder_pixels, flat_array]
                        )
                        # Round down to closest multiple of 8
                        n_pixels_to_take = 8 * (len(full_array) // 8)
                        to_encode = full_array[:n_pixels_to_take]
                        remainder_pixels = full_array[n_pixels_to_take:]
                    else:
                        # Simple - each frame can be individually encoded
                        to_encode = flat_array

                    frames.append(self._encode_pixels_native(to_encode))

        if (
            dimension_organization_type !=
            DimensionOrganizationTypeValues.TILED_FULL
        ):
            self.PerFrameFunctionalGroupsSequence = pffg_sequence

        if is_encaps:
            if process_pool is not None:
                frames = [
                    fut.result() for fut in frame_futures
                ]

                # Shutdown the pool if we created it, otherwise it is the
                # caller's responsibility
                if process_pool is not workers:
                    process_pool.shutdown()

            # Encapsulate all pre-compressed frames
            self.NumberOfFrames = len(frames)
            if use_extended_offset_table:
                (
                    self.PixelData,
                    self.ExtendedOffsetTable,
                    self.ExtendedOffsetTableLengths,
                ) = encapsulate_extended(frames)
            else:
                # Encapsulated pixels are always put in PixelData attribute
                self.PixelData = encapsulate(frames)
        else:
            self.NumberOfFrames = len(frames)

            # May need to add in a final set of pixels
            if len(remainder_pixels) > 0:
                frames.append(self._encode_pixels_native(remainder_pixels))

            setattr(self, pixel_data_keyword.value, b''.join(frames))

        # Add a null trailing byte if required (can't happen for floating pixel
        # data)
        if 'PixelData' in self and len(self.PixelData) % 2 == 1:
            self.PixelData += b'0'

        # Build lookup tables for efficient decoding
        self._build_luts()

    def _encode_pixels_native(self, planes: np.ndarray) -> bytes:
        """Encode pixel planes using a native transfer syntax.

        Parameters
        ----------
        planes: numpy.ndarray
            Array representing one or more segmentation image planes. If
            multiple image planes, planes stacked down the first dimension
            (index 0).

        Returns
        -------
        bytes
            Encoded pixels

        """
        if self.BitsAllocated == 1:
            return pack_bits(planes, pad=False)
        else:
            return planes.tobytes()

    def _init_pyramid(
        self,
        pyramid_label: str | None,
        pyramid_uid: str | None,
        is_tiled: bool,
    ) -> None:
        # Multi-Resolution Pyramid
        if pyramid_uid is not None:
            if not is_tiled:
                raise TypeError(
                    'Argument "pyramid_uid" should only be specified '
                    'for tiled images.'
                )
            if (
                self._coordinate_system is None or
                self._coordinate_system != CoordinateSystemNames.SLIDE
            ):
                raise TypeError(
                    'Argument "pyramid_uid" should only be specified for '
                    'segmentations in the SLIDE coordinate system.'
                )
            self.PyramidUID = pyramid_uid

            if pyramid_label is not None:
                _check_long_string(pyramid_label)
                self.PyramidLabel = pyramid_label

        elif pyramid_label is not None:
            raise TypeError(
                'Argument "pyramid_label" should not be specified if '
                '"pyramid_uid" is not specified.'
            )

    @staticmethod
    def _get_pixel_measures_sequence(
        source_image: Dataset,
        is_multiframe: bool,
        coordinate_system: CoordinateSystemNames | None,
    ) -> PixelMeasuresSequence | None:
        """Get a Pixel Measures Sequence from the source image.

        This is a helper method used in the constructor.

        Parameters
        ----------
        source_image: pydicom.Dataset
            The first source image.
        is_multiframe: bool
            Whether the source image is multiframe.
        coordinate_system: highdicom.CoordinateSystemNames | None
            The coordinate system of the source image.

        Returns
        -------
        Union[highdicom.PixelMeasuresSequence, None]
            A PixelMeasuresSequence derived from the source image, if this is
            possible. Otherwise None.

        """
        if is_multiframe:
            src_shared_fg = source_image.SharedFunctionalGroupsSequence[0]
            pixel_measures = src_shared_fg.PixelMeasuresSequence
        else:
            if coordinate_system is not None:
                pixel_measures = PixelMeasuresSequence(
                    pixel_spacing=source_image.PixelSpacing,
                    slice_thickness=source_image.SliceThickness,
                    spacing_between_slices=source_image.get(
                        'SpacingBetweenSlices',
                        None
                    )
                )
            else:
                pixel_spacing = getattr(source_image, 'PixelSpacing', None)
                if pixel_spacing is not None:
                    pixel_measures = PixelMeasuresSequence(
                        pixel_spacing=pixel_spacing,
                        slice_thickness=source_image.get(
                            'SliceThickness',
                            None
                        ),
                        spacing_between_slices=source_image.get(
                            'SpacingBetweenSlices',
                            None
                        )
                    )
                else:
                    pixel_measures = None

        return pixel_measures

    @staticmethod
    def _get_spatial_data_from_volume(
        volume: Volume,
        coordinate_system: CoordinateSystemNames | None,
        frame_of_reference_uid: str,
        plane_positions: Sequence[PlanePositionSequence] | None = None,
        plane_orientation: PlaneOrientationSequence | None = None,
        pixel_measures: PixelMeasuresSequence | None = None,
    ) -> tuple[
        np.ndarray,
        Sequence[PlanePositionSequence],
        PlaneOrientationSequence,
        PixelMeasuresSequence,
    ]:
        if coordinate_system is None:
            raise ValueError(
                "A volume should not be passed if the source image(s) "
                "has/have no FrameOfReferenceUID."
            )
        if coordinate_system != volume.coordinate_system:
            raise ValueError(
                "Coordinate system of the volume does not match that ) "
                "of the source image(s)."
            )
        if volume.frame_of_reference_uid is not None:
            if (
                volume.frame_of_reference_uid !=
                frame_of_reference_uid
            ):
                raise ValueError(
                    "The volume passed as the pixel array has a "
                    "different frame of reference to the source "
                    "image."
                )
        if pixel_measures is not None:
            raise TypeError(
                "Argument 'pixel_measures' should not be provided if "
                "'pixel_array' is a highdicom.Volume."
            )
        if plane_orientation is not None:
            raise TypeError(
                "Argument 'plane_orientation' should not be provided if "
                "'pixel_array' is a highdicom.Volume."
            )
        if plane_positions is not None:
            raise TypeError(
                "Argument 'plane_positions' should not be provided if "
                "'pixel_array' is a highdicom.Volume."
            )

        return (
            volume.array,
            volume.get_plane_positions(),
            volume.get_plane_orientation(),
            volume.get_pixel_measures(),
        )

    def _prepare_spatial_metadata(
        self,
        plane_positions: Sequence[PlanePositionSequence] | None,
        plane_orientation: PlaneOrientationSequence | None,
        pixel_measures: PixelMeasuresSequence | None,
        source_images: Sequence[Dataset],
        further_source_images: Sequence[Dataset],
        tile_pixel_array: bool,
        tile_size: Sequence[int] | None,
        frame_shape: tuple[int, int],
        number_of_planes: int,
        dimension_organization_type: DimensionOrganizationTypeValues,
        volume_geometry: VolumeGeometry | None,
    ) -> tuple[
        Sequence[PlanePositionSequence | None],
        PlaneOrientationSequence | None,
        PixelMeasuresSequence | None,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Sequence[Sequence[Dataset]] | None,
    ]:
        """Prepare spatial metadata when constructing a derived image.

        Parameters
        ----------
        plane_positions: Sequence[highdicom.PlanePositionSequence] | None
            Provided plane positions for the pixel array. May be ``None`` if
            the plane positions are not provided by the user and therefore are
            to be copied from the source images.
        plane_orientation: highdicom.PlaneOrientationSequence | None
            Provided plane orientation for the pixel array. May be ``None`` if
            the orientation is not provided by the user and therefore is to be
            copied from the source images.
        pixel_measures: highdicom.PixelMeasuresSequence | None
            Provided pixel measures for the pixel array. May be ``None`` if the
            measures information is not provided by the user and therefore is
            to be copied from the source images.
        source_images: Sequence[Dataset]
            The source images from which this image is derived. May be either a
            single multframe image or a list of 1 or more single frame images.
        further_source_images: Sequence[Dataset]
            Further source images. Unlike source_images, these are never used
            to define the spatial information of the pixel array. May contain
            an arbitrary mix of single and multi-frame images from multiple
            series.
        tile_pixel_array: bool
            Whether the input pixel array should be automatically tiled within
            the constructor.
        tile_size: Sequence[int] | None
            The tile size when using automatic tiling.
        frame_shape: tuple[int, int]
            Sequence of integers giving the row, column shape of the provided
            pixel array.
        number_of_planes: int
            Number of planes in the input pixel array.
        dimension_organization_type: highdicom.DimensionOrganizationTypeValues
            Requested dimension organization type for the constructed image.
        volume_geometry: highdicom.VolumeGeometry | None
            The volume geometry if the spatial metadata were originally derived
            from a highdicom Volume object.

        Returns
        -------
        Sequence[highdicom.PlanePositionSequence | None]:
            Plane positions to be included in the dataset, or a list containing
            a single ``None`` value if no position information is to be
            included.
        highdicom.PlaneOrientationSequence | None:
            Plane orientation to be included in the dataset, if any.
        highdicom.PixelMeasuresSequence | None:
            Pixel measures to be included in the dataset, if any.
        np.ndarray:
            Array giving, for each plane of the input array, the raw values of
            all attributes that describe its position. The first dimension is
            sorted the same way as the input pixel array and the second is
            sorted the same way as the dimension index sequence (without
            segment number). Empty array if no spatial information is to be
            included.
        np.ndarray:
            Array giving, for each plane of the input array, the (row, column)
            position of the tile within the total pixel matrix. Row is measured
            from the top, column is measured right from the left. If the image
            being created is not tiled, this will be an empty array.
        np.ndarray:
            List of zero-based integer indices into the input planes giving the
            order in which they should be arranged to correctly sort them for
            inclusion into the image.
        Sequence[Sequence[pydicom.Dataset]] | None:
            List containing, at index i, a list of source image items
            describing the source images for the plane at position i in the
            input array. ``None`` if per-frame source image references are not
            established.

        """
        src_img = source_images[0]
        is_multiframe = is_multiframe_image(src_img)
        is_tiled = is_tiled_image(src_img)

        if (
            not tile_pixel_array and
            (plane_positions is None or pixel_measures is None)
        ):
            if frame_shape != (src_img.Rows, src_img.Columns):
                raise ValueError(
                    "Arguments 'plane_positions' and 'pixel_measures' must "
                    "be provided if the shape of the input pixel_array does "
                    "not match shape of the source image."
                )

        # Remember whether these values were provided by the user, or inferred
        # from the source image. If inferred, we can skip some checks
        orientation_is_copied = plane_orientation is None
        measures_is_copied = pixel_measures is None

        source_pixel_measures = self._get_pixel_measures_sequence(
            source_image=src_img,
            is_multiframe=is_multiframe,
            coordinate_system=self._coordinate_system,
        )
        if pixel_measures is None:
            pixel_measures = source_pixel_measures

        if self._coordinate_system is None:
            # Only one spatial location supported
            src_img_item = self._get_derivation_source_image_item(
                source_image=src_img,
                frame_number=None,
                locations_preserved=True,
            )
            return (
                [None],  # plane positions
                plane_orientation,
                pixel_measures,
                np.empty((0, )),  # plane_position_values
                np.empty((0, )),  # plane_tile_positions
                np.array([0]),  # plane_sort_index
                [[src_img_item]],
            )

        if self._coordinate_system == CoordinateSystemNames.SLIDE:
            source_plane_orientation = PlaneOrientationSequence(
                coordinate_system=CoordinateSystemNames.SLIDE,
                image_orientation=src_img.ImageOrientationSlide
            )
        else:
            if is_multiframe:
                src_sfg = src_img.SharedFunctionalGroupsSequence[0]

                if 'PlaneOrientationSequence' not in src_sfg:
                    raise ValueError(
                        'Source images must have a shared '
                        'orientation.'
                    )

                source_plane_orientation = (
                    PlaneOrientationSequence.from_sequence(
                        src_sfg.PlaneOrientationSequence
                    )
                )
            else:
                iop = src_img.ImageOrientationPatient

                for image in source_images:
                    if image.ImageOrientationPatient != iop:
                        raise ValueError(
                            'Source images must have a shared '
                            'orientation.'
                        )

                source_plane_orientation = PlaneOrientationSequence(
                    coordinate_system=self._coordinate_system,
                    image_orientation=src_img.ImageOrientationPatient
                )

        if plane_orientation is None:
            plane_orientation = source_plane_orientation

        if tile_pixel_array:

            (
                plane_positions,
                plane_position_values,
                plane_tile_positions,
                plane_sort_index,
            ) = self._prepare_tiled_spatial_metadata(
                plane_positions=plane_positions,
                plane_orientation=plane_orientation,
                pixel_measures=pixel_measures,
                src_img=src_img,
                frame_shape=frame_shape,
                measures_is_copied=measures_is_copied,
                orientation_is_copied=orientation_is_copied,
                tile_size=tile_size,
                source_plane_orientation=source_plane_orientation,
                source_pixel_measures=source_pixel_measures,
                dimension_organization_type=dimension_organization_type,
            )

            return (
                plane_positions,
                plane_orientation,
                pixel_measures,
                plane_position_values,
                plane_tile_positions,
                plane_sort_index,
                None,  # derivation_source_image_items TODO
            )

        derivation_source_image_items = None
        are_spatial_locations_preserved = False

        # Check whether the segmentation and source images share an
        # orientation, or have coplanar orientations (or neither)
        if orientation_is_copied:
            orientation_preserved = True
        else:
            orientation_preserved = (
                _are_orientations_equal(
                    plane_orientation.cosines,
                    source_plane_orientation.cosines,
                )
            )
            if orientation_preserved:
                # Override provided value with that from the source image to
                # account for small numerical differences
                plane_orientation = source_plane_orientation

        orientation_coplanar = (
            orientation_preserved or
            _are_orientations_coplanar(
                plane_orientation.cosines,
                source_plane_orientation.cosines,
            )
        )

        # Check whether the segmentation and source images share
        # pixel measures
        if measures_is_copied:
            measures_preserved = True
        else:
            measures_preserved = np.allclose(
                pixel_measures[0].PixelSpacing,
                source_pixel_measures[0].PixelSpacing,
                rtol=1e-4
            )
            if measures_preserved:
                # Override provided value with that from the source image to
                # account for small numerical differences
                pixel_measures = source_pixel_measures

        dimensions_preserved = (
            frame_shape == (src_img.Rows, src_img.Columns)
        )

        all_but_positions_preserved = (
            orientation_preserved and
            measures_preserved and
            dimensions_preserved
        )

        origin = None

        if plane_positions is None:
            # Calculating source positions can be slow, so avoid unless
            # necessary
            if is_multiframe:
                plane_positions = get_plane_positions_of_image(src_img)
            else:
                plane_positions = get_plane_positions_of_series(source_images)

            positions_are_copied = True
            number_of_positions = len(plane_positions)

            if self._coordinate_system == CoordinateSystemNames.SLIDE:
                origin_seq = src_img.TotalPixelMatrixOriginSequence[0]
                origin = (
                    origin_seq.XOffsetInSlideCoordinateSystem,
                    origin_seq.YOffsetInSlideCoordinateSystem,
                    origin_seq.get('ZOffsetInSlideCoordinateSystem', 0.0),
                )

            # Plane positions match the source images by definition
            if number_of_planes != number_of_positions:
                raise ValueError(
                    'Number of plane positions in source image(s) does '
                    'not match size of first dimension of '
                    '"pixel_array" argument.'
                )

            if all_but_positions_preserved:
                are_spatial_locations_preserved = True
                if is_multiframe:
                    derivation_source_image_items = [
                        [
                            _Image._get_derivation_source_image_item(
                                source_image=source_images[0],
                                frame_number=i + 1,
                                locations_preserved=True,
                            )
                        ] for i in range(number_of_positions)
                    ]
                else:
                    derivation_source_image_items = [
                        [
                            _Image._get_derivation_source_image_item(
                                source_image=source_images[i],
                                frame_number=None,
                                locations_preserved=True,
                            )
                        ] for i in range(number_of_positions)
                    ]
        else:
            positions_are_copied = False

        # plane_position_values is an array giving, for each plane of the input
        # array, the raw x, y, z frame of reference coordinates for the frame.
        # The first dimension is sorted the same way as the input pixel array
        # and the second is sorted is in the order x, y, z.
        # plane_sort_index is a list of indices into the input
        # planes giving the order in which they should be arranged to
        # correctly sort them for inclusion into the new image
        if self._coordinate_system == CoordinateSystemNames.PATIENT:
            plane_position_values = np.array(
                [p[0].ImagePositionPatient for p in plane_positions]
            )
            normal_vector = get_normal_vector(
                plane_orientation[0].ImageOrientationPatient,
                index_convention=VOLUME_INDEX_CONVENTION,
            )
            origin_distances = _get_slice_distances(
                plane_position_values,
                normal_vector,
            )
            _, plane_sort_index = np.unique(
                origin_distances,
                return_index=True,
            )
            plane_tile_positions = np.empty((0, ))
        else:
            plane_position_values = np.array(
                [
                    [
                        p[0].XOffsetInSlideCoordinateSystem,
                        p[0].YOffsetInSlideCoordinateSystem,
                        p[0].ZOffsetInSlideCoordinateSystem,
                    ] for p in plane_positions
                ]
            )
            # plane_tile_positions is a an array giving, for each plane of the
            # input array, the (row, column) position of the tile within the
            # total pixel matrix. Row is measured from the top, column is
            # measured right from the left
            plane_tile_positions = np.array(
                [
                    [
                        p[0].RowPositionInTotalImagePixelMatrix,
                        p[0].ColumnPositionInTotalImagePixelMatrix,
                    ]
                    for p in plane_positions
                ]
            )
            _, plane_sort_index = np.unique(
                plane_tile_positions,
                axis=0,
                return_index=True
            )

        if len(plane_sort_index) != len(plane_positions):
            raise ValueError(
                "Plane positions must not contain duplicates."
            )

        if not positions_are_copied:
            if number_of_planes != len(plane_positions):
                raise ValueError(
                    'Number of PlanePositionSequence items provided '
                    'via "plane_positions" argument does not match '
                    'size of first dimension of "pixel_array" argument.'
                )

            if self._coordinate_system == CoordinateSystemNames.SLIDE:
                # Check that the plane positions the user passed are
                # self-consistent and not duplicated
                if volume_geometry is None:
                    origin = self._check_slide_plane_positions(
                        plane_position_values=plane_position_values,
                        plane_tile_positions=plane_tile_positions,
                        image_orientation=(
                            plane_orientation[0].ImageOrientationSlide
                        ),
                        pixel_spacing=pixel_measures[0].PixelSpacing,
                    )
                else:
                    # We can skip this check since the positions are consistent
                    # by construction
                    origin = volume_geometry.position

            if orientation_coplanar and not is_tiled:
                (
                    derivation_source_image_items,
                    are_spatial_locations_preserved,
                ) = self._match_planes(
                    source_plane_orientation=(
                        source_plane_orientation.cosines
                    ),
                    source_images=source_images,
                    plane_position_values=plane_position_values,
                    all_but_positions_preserved=all_but_positions_preserved,
                )

                if (
                    derivation_source_image_items is not None and
                    are_spatial_locations_preserved
                ):
                    # Found a close match between the provided plane
                    # positions and those in the source images. Use those
                    # in the source images instead to correct for small
                    # numerical errors introduced in processing in the
                    # spatial metadata
                    if is_multiframe:
                        source_plane_positions = (
                            get_plane_positions_of_image(src_img)
                        )

                        plane_positions = [
                            source_plane_positions[
                                d[0].ReferencedFrameNumber - 1
                            ]
                            for d in derivation_source_image_items
                        ]
                    else:
                        source_plane_positions = (
                            get_plane_positions_of_series(source_images)
                        )

                        plane_positions = []
                        for d in derivation_source_image_items:
                            sop_uid = d[0].ReferencedSOPInstanceUID

                            for ind, im in enumerate(source_images):
                                if im.SOPInstanceUID == sop_uid:
                                    plane_positions.append(
                                        source_plane_positions[ind]
                                    )

        # Look for further per-frame matches in the further source images
        image_series = defaultdict(list)

        for im in further_source_images:

            # Skip images that do not share a frame of reference
            if im.FrameOfReferenceUID != self.FrameOfReferenceUID:
                continue

            if is_multiframe_image(im):
                if not is_tiled_image(im):
                    _, ori, spacing, _ = _get_spatial_information(im, 1)
                    orientation_preserved = _are_orientations_equal(
                        plane_orientation.cosines,
                        ori,
                    )
                    orientation_coplanar = _are_orientations_coplanar(
                        plane_orientation.cosines,
                        ori,
                    )

                    measures_preserved = np.allclose(
                        pixel_measures[0].PixelSpacing,
                        spacing,
                        atol=1e-4,
                    )

                    dimensions_preserved = (
                        frame_shape == (im.Rows, im.Columns)
                    )

                    all_but_positions_preserved = (
                        orientation_preserved and
                        measures_preserved and
                        dimensions_preserved
                    )

                    if orientation_coplanar:
                        further_drv_src_imgs, _ = self._match_planes(
                            source_plane_orientation=ori,
                            source_images=[im],
                            plane_position_values=plane_position_values,
                            all_but_positions_preserved=(
                                all_but_positions_preserved
                            ),
                        )
                        if further_drv_src_imgs is not None:
                            if derivation_source_image_items is None:
                                derivation_source_image_items = (
                                    further_drv_src_imgs
                                )
                            else:
                                derivation_source_image_items = [
                                    a + b for a, b in zip(
                                        derivation_source_image_items,
                                        further_drv_src_imgs,
                                        strict=True,
                                    )
                                ]
            else:
                _, ori, spacing, _ = _get_spatial_information(im)

                # Group images by series uid and basic spatial info
                image_series[
                    (
                        im.SeriesInstanceUID,
                        im.Rows,
                        im.Columns,
                        tuple(ori),
                        tuple(spacing),
                    )
                ].append(im)

        for (_, _, _, ori, spacing), images in image_series.items():
            orientation_preserved = _are_orientations_equal(
                plane_orientation.cosines,
                ori,
            )
            orientation_coplanar = _are_orientations_coplanar(
                plane_orientation.cosines,
                ori,
            )

            measures_preserved = np.allclose(
                pixel_measures[0].PixelSpacing,
                spacing,
                atol=1e-4,
            )

            im = images[0]
            dimensions_preserved = (
                frame_shape == (im.Rows, im.Columns)
            )

            all_but_positions_preserved = (
                orientation_preserved and
                measures_preserved and
                dimensions_preserved
            )

            if orientation_coplanar:
                further_drv_src_imgs, _ = self._match_planes(
                    source_plane_orientation=ori,
                    source_images=images,
                    plane_position_values=plane_position_values,
                    all_but_positions_preserved=all_but_positions_preserved,
                )
                if further_drv_src_imgs is not None:
                    if derivation_source_image_items is None:
                        derivation_source_image_items = further_drv_src_imgs
                    else:
                        derivation_source_image_items = [
                            a + b for a, b in zip(
                                derivation_source_image_items,
                                further_drv_src_imgs,
                                strict=True,
                            )
                        ]

        if self._coordinate_system == CoordinateSystemNames.SLIDE:
            self._add_slide_coordinate_metadata(
                source_image=src_img,
                origin=origin,
                plane_orientation=plane_orientation,
                tile_positions=plane_tile_positions,
                pixel_measures=pixel_measures,
                are_spatial_locations_preserved=are_spatial_locations_preserved,
                is_tiled=is_tiled,
                total_pixel_matrix_size=None,
            )

        return (
            plane_positions,
            plane_orientation,
            pixel_measures,
            plane_position_values,
            plane_tile_positions,
            plane_sort_index,
            derivation_source_image_items,
        )

    def _check_slide_plane_positions(
        self,
        plane_position_values: np.ndarray,
        plane_tile_positions: np.ndarray,
        image_orientation: Sequence[float],
        pixel_spacing: Sequence[float],
    ) -> tuple[float, float, float]:
        """Checks on user-provided plane positions for slides.

        Checks that positions have an internally-consistent mapping from tile
        position to frame-of-reference position.

        Also returns the origin calculated according to this mapping.

        Parameters
        ----------
        plane_position_values: numpy.ndarray
            N x 3 array giving frame of reference coordinates (x, y, z) for
            each plane.
        plane_tile_positions: numpy.ndarray
            N x 2 array giving total pixel matrix positions (r, c) for each
            plane. These are 1-based indices in accordance with the definition
            of the corresponding DICOM attributes.
        image_orientation: Sequence[float]
            Image orientation (direction cosine format) for the image.
        pixel_spacing: Sequence[float]
            Pixel spacing for the image.

        Returns
        -------
        x:
            X coordinate of the total pixel matrix origin
        y:
            Y coordinate of the total pixel matrix origin
        z:
            Z coordinate of the total pixel matrix origin

        Raises
        ------
        ValueError:
            If any plane position-tile position combinations are inconsistent
            with the provided spacing and orientation.

        """
        # Create a reduced affine matrix (just the first two columns) that maps
        # tile positions to frame of reference coordinates (without
        # translation). The equation we are setting up is
        #     plane_position_values.T =
        #         affine @ plane_tile_positions.T + origins.T
        # where origins is a 3 x n array of origin estimates for each tile
        affine = create_rotation_matrix(
            image_orientation=image_orientation,
            pixel_spacing=pixel_spacing,
            index_convention="DR",
        )[:, :2]

        # Solve the above equation for the estimated origins array The result
        # is a 3 x n array, where each column is the estimate of the origin
        # according to one provided tile's combination of tile position and
        # frame of reference coordinate
        origin_estimates = (
            plane_position_values.T - affine @ (plane_tile_positions.T - 1)
        )

        origin = origin_estimates.mean(axis=1, keepdims=True)

        # The coordinates are self-consistent if the columns of this array are
        # equal (within a small numerical margin)
        residuals = origin_estimates - origin

        if not np.allclose(residuals, 0.0):
            raise ValueError(
                "Some plane positions are not consistent with the provided "
                "plane orientation and pixel measures."
            )

        return tuple(origin.flatten().tolist())

    @staticmethod
    def _match_planes(
        source_plane_orientation: Sequence[float],
        plane_position_values: np.ndarray,
        source_images: Sequence[Dataset],
        all_but_positions_preserved: bool,
    ) -> tuple[list[list[Dataset]] | None, bool]:
        """Establish references between plane and source images.

        This method is used only for the patient coordinate system.

        Parameters
        ----------
        source_plane_orientation: Sequence[float]
            The orientation cosines of the source image.
        plane_position_values: np.ndarray
            Array of shape (n, 3) giving for each input plane, the values of
            the plane position.
        source_images: Sequence[Dataset]
            The source images from which this image is derived. May be either a
            single multframe image or a list of 1 or more single frame images.
        all_but_positions_preserved: bool
            Whether the orientation, pixel spacing and frame size matches
            between source images and the pixel array. This is a necessary but
            not sufficient condition for spatial locations to be preserved.

        Returns
        -------
        Sequence[Sequence[pydicom.Dataset]] | None:
            Nested list containing, at index i, a list of items of the Source
            Image Sequence to place into the Derivation Image Sequence for the
            plane at position i in the input array. ``None`` if per-frame
            source image references are not established.
        bool:
            Whether spatial locations are preserved between each frame of the
            pixel array and its source image/frame.

        """
        are_spatial_locations_preserved = False
        derivation_source_image_items = None

        src_img = source_images[0]
        is_multiframe = is_multiframe_image(src_img)
        if is_multiframe:
            source_position_values = np.array(
                [
                    _get_spatial_information(src_img, f + 1)[0]
                    for f in range(src_img.NumberOfFrames)
                ]
            )
        else:
            source_position_values = np.array(
                [
                    _get_spatial_information(im)[0]
                    for im in source_images
                ]
            )

        def get_matched_items(
            pairwise_distances: np.ndarray,
            locations_preserved: bool,
        ) -> list[list[Dataset]] | None:
            min_distances = pairwise_distances.min(axis=1)

            if np.all(min_distances < 1e-3):
                derivation_source_image_items = []

                for plane_index in range(pairwise_distances.shape[0]):
                    # Find indices of matching source planes (there may be
                    # multiple)
                    matched_indices = np.nonzero(
                        pairwise_distances[plane_index] ==
                        min_distances[plane_index]
                    )[0]

                    if is_multiframe:
                        derivation_source_image_items.append(
                            [
                                _Image._get_derivation_source_image_item(
                                    source_image=source_images[0],
                                    frame_number=i + 1,
                                    locations_preserved=locations_preserved,
                                ) for i in matched_indices
                            ]
                        )
                    else:
                        derivation_source_image_items.append(
                            [
                                _Image._get_derivation_source_image_item(
                                    source_image=source_images[i],
                                    frame_number=None,
                                    locations_preserved=locations_preserved,
                                ) for i in matched_indices
                            ]
                        )

                return derivation_source_image_items

            return None

        # add a singleton as second dimension to plane_position_values , so
        # this gives offset of each position from each source position via
        # broadcasting
        pairwise_offsets = (
            plane_position_values[:, None, :] - source_position_values
        )

        if all_but_positions_preserved:
            # Check for matching of positions between source and planes
            pairwise_distances = np.linalg.norm(
                pairwise_offsets,
                axis=-1,
            )

            derivation_source_image_items = get_matched_items(
                pairwise_distances,
                True,
            )
            are_spatial_locations_preserved = (
                derivation_source_image_items is not None
            )

        if derivation_source_image_items is None:
            # Positions do not match, but planes may still match after rotation
            # or scaling. Check for this by matching on origin distances (NB
            # some further check could be added here to ensure image planes
            # actually overlap in the in-plane directions)
            normal = get_normal_vector(source_plane_orientation)

            out_of_plane_pairwise_distances = np.abs(pairwise_offsets @ normal)

            derivation_source_image_items = get_matched_items(
                out_of_plane_pairwise_distances,
                False,
            )

        return derivation_source_image_items, are_spatial_locations_preserved

    def _prepare_tiled_spatial_metadata(
        self,
        plane_positions: Sequence[PlanePositionSequence] | None,
        plane_orientation: PlaneOrientationSequence,
        pixel_measures: PixelMeasuresSequence,
        src_img: Dataset,
        frame_shape: tuple[int, int],
        orientation_is_copied: bool,
        measures_is_copied: bool,
        tile_size: Sequence[int],
        source_pixel_measures: PixelMeasuresSequence,
        source_plane_orientation: PlaneOrientationSequence,
        dimension_organization_type: DimensionOrganizationTypeValues,
    ) -> tuple[
        Sequence[PlanePositionSequence | None],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """

        Parameters
        ----------
        plane_positions: Sequence[PlanePositionSequence] | None
            Provided plane positions for the pixel array. May be ``None`` if
            the plane positions are not provided by the user and therefore are
            to be copied from the source images.
        plane_orientation: PlaneOrientationSequence
            Orientation sequence for the new image.
        pixel_measures: PixelMeasuresSequence
            Pixel measures sequence for the new image.
        src_img: Dataset
            Source image multiframe dataset.
        frame_shape: tuple[int, int]
            Frame shape of the pixel array.
        orientation_is_copied: bool
            Whether the orientation was copied from the source image.
        measures_is_copied: bool
            Whether the pixel measures copied from the source image.
        tile_size: Sequence[int]
            Tiling size to use for automated tiling.
        source_pixel_measures: PixelMeasuresSequence
            Pixel measures of the source image.
        source_plane_orientation: PlaneOrientationSequence
            Plane orientation of the source image.
        dimension_organization_type: DimensionOrganizationTypeValues
            Requested dimension organzation type of the new image.

        Returns
        -------
        Sequence[PlanePositionSequence | None]:
            Plane positions to be included in the dataset, or a list containing
            a single ``None`` value if no position information is to be
            included.
        np.ndarray:
            Array giving, for each plane of the input array, the raw values of
            all attributes that describe its position. The first dimension is
            sorted the same way as the input pixel array and the second is
            sorted the same way as the dimension index sequence (without
            segment number). Empty array if no spatial information is to be
            included.
        np.ndarray:
            Array giving, for each plane of the input array, the (row, column)
            position of the tile within the total pixel matrix. Row is measured
            from the top, column is measured right from the left. If the image
            being created is not tiled, this will be an empty array.
        np.ndarray:
            List of zero-based integer indices into the input planes giving the
            order in which they should be arranged to correctly sort them for
            inclusion into the image.

        """
        src_origin_seq = src_img.TotalPixelMatrixOriginSequence[0]
        src_x_offset = src_origin_seq.XOffsetInSlideCoordinateSystem
        src_y_offset = src_origin_seq.YOffsetInSlideCoordinateSystem
        src_z_offset = src_origin_seq.get(
            'ZOffsetInSlideCoordinateSystem',
            0.0,
        )

        if plane_positions is None:
            # Use the origin of the source image
            x_offset = src_x_offset
            y_offset = src_y_offset
            z_offset = src_z_offset
            origin_preserved = True
        else:
            if len(plane_positions) != 1:
                raise ValueError(
                    "If specifying plane_positions when the "
                    '"tile_pixel_array" argument is True, a '
                    "single plane position should be provided "
                    "representing the position of the top  "
                    "left corner of the total pixel matrix."
                )
            # Use the provided image origin
            pp = plane_positions[0][0]
            rp = pp.RowPositionInTotalImagePixelMatrix
            cp = pp.ColumnPositionInTotalImagePixelMatrix
            if rp != 1 or cp != 1:
                raise ValueError(
                    "When specifying a single plane position when "
                    'the "tile_pixel_array" argument is True, the '
                    "plane position must be at the top left corner "
                    "of the total pixel matrix. I.e. it must have "
                    "RowPositionInTotalImagePixelMatrix and "
                    "ColumnPositionInTotalImagePixelMatrix equal to 1."
                )
            x_offset = pp.XOffsetInSlideCoordinateSystem
            y_offset = pp.YOffsetInSlideCoordinateSystem
            z_offset = pp.get(
                'ZOffsetInSlideCoordinateSystem',
                0.0,
            )
            origin_preserved = (
                x_offset == src_x_offset and
                y_offset == src_y_offset and
                z_offset == src_z_offset
            )

        orientation = plane_orientation[0].ImageOrientationSlide
        image_position = [x_offset, y_offset, z_offset]

        are_total_pixel_matrix_locations_preserved = (
            origin_preserved and
            (
                orientation_is_copied or
                plane_orientation == source_plane_orientation
            ) and
            (
                measures_is_copied or
                (
                    pixel_measures[0].PixelSpacing ==
                    source_pixel_measures[0].PixelSpacing
                )
            )
        )

        if are_total_pixel_matrix_locations_preserved:
            if (
                frame_shape != (
                    src_img.TotalPixelMatrixRows,
                    src_img.TotalPixelMatrixColumns
                )
            ):
                raise ValueError(
                    "Shape of input pixel_array does not match shape "
                    "of the total pixel matrix of the source image."
                )

            # The overall total pixel matrix can match the source
            # image's but if the image is tiled differently, spatial
            # locations within each frame are not preserved
            are_spatial_locations_preserved = (
                tile_size == (src_img.Rows, src_img.Columns) and
                'DimensionOrganizationType' in src_img and
                src_img.DimensionOrganizationType == 'TILED_FULL'
            )
        else:
            are_spatial_locations_preserved = False

        raw_plane_positions = compute_tile_positions_per_frame(
            rows=self.Rows,
            columns=self.Columns,
            total_pixel_matrix_rows=frame_shape[0],
            total_pixel_matrix_columns=frame_shape[1],
            total_pixel_matrix_image_position=image_position,
            image_orientation=orientation,
            pixel_spacing=pixel_measures[0].PixelSpacing,
        )
        plane_sort_index = np.arange(len(raw_plane_positions))

        # Only need to create the plane position DICOM objects if
        # they will be placed into the object. Otherwise skip this
        # as it is really inefficient
        if (
            dimension_organization_type !=
            DimensionOrganizationTypeValues.TILED_FULL
        ):
            output_plane_positions = [
                PlanePositionSequence(
                    CoordinateSystemNames.SLIDE,
                    image_position=coords,
                    pixel_matrix_position=offsets,
                )
                for offsets, coords in raw_plane_positions
            ]
        else:
            # Unneeded
            output_plane_positions = [None]

        tile_positions_list, plane_positions_list = zip(*raw_plane_positions)

        plane_position_values = np.array(plane_positions_list)
        plane_tile_positions = np.array(tile_positions_list)

        # compute_tile_positions_per_frame returns (c, r) but we want (r, c)
        # for correct sorting. Swap here to correct for this
        plane_tile_positions = plane_tile_positions[:, [1, 0]]

        self._add_slide_coordinate_metadata(
            source_image=src_img,
            origin=(x_offset, y_offset, z_offset),
            plane_orientation=plane_orientation,
            tile_positions=plane_tile_positions,
            pixel_measures=pixel_measures,
            are_spatial_locations_preserved=are_spatial_locations_preserved,
            is_tiled=True,
            total_pixel_matrix_size=frame_shape,
        )

        return (
            output_plane_positions,
            plane_position_values,
            plane_tile_positions,
            plane_sort_index,
        )

    @staticmethod
    def _get_nonempty_plane_indices(
        pixel_array: np.ndarray
    ) -> tuple[list[int], bool]:
        """Get a list of all indices of original planes that are non-empty.

        Empty planes (without any positive pixels in any of the channels) do
        not need to be included in the image. This method finds a
        list of indices of the input frames that are non-empty, and therefore
        should be included in the image.

        Parameters
        ----------
        pixel_array: numpy.ndarray
            Segmentation pixel array

        Returns
        -------
        included_plane_indices : List[int]
            List giving for each plane position in the resulting segmentation
            image the index of the corresponding frame in the original pixel
            array.
        is_empty: bool
            Whether the entire image is empty. If so, empty frames should not
            be omitted.

        """
        # This list tracks which source image each non-empty frame came from
        source_image_indices = [
            i for i, frm in enumerate(pixel_array)
            if np.any(frm)
        ]

        if len(source_image_indices) == 0:
            logger.warning(
                'Encoding an empty image with "omit_empty_frames" '
                'set to True. Reverting to encoding all frames since omitting '
                'all frames is not possible.'
            )
            return (list(range(pixel_array.shape[0])), True)

        return (source_image_indices, False)

    @staticmethod
    def _get_nonempty_tile_indices(
        pixel_array: np.ndarray,
        plane_positions: Sequence[PlanePositionSequence],
        rows: int,
        columns: int,
    ) -> tuple[list[int], bool]:
        """Get a list of all indices of tile locations that are non-empty.

        This is similar to _get_nonempty_plane_indices, but works on a total
        pixel matrix rather than a set of frames. Empty planes (without any
        positive pixels in any of the channels) do not need to be included in
        the image. This method finds a list of indices of the input frames that
        are non-empty, and therefore should be included in the image.

        Parameters
        ----------
        pixel_array: numpy.ndarray
            Pixel array
        plane_positions: Sequence[highdicom.PlanePositionSequence]
            Plane positions of each tile.
        rows: int
            Number of rows in each tile.
        columns: int
            Number of columns in each tile.

        Returns
        -------
        included_plane_indices : List[int]
            List giving for each plane position in the resulting segmentation
            image the index of the corresponding frame in the original pixel
            array.
        is_empty: bool
            Whether the entire image is empty. If so, empty frames should not
            be omitted.

        """
        # This list tracks which source image each non-empty frame came from
        source_image_indices = [
            i for i, pos in enumerate(plane_positions)
            if np.any(
                get_tile_array(
                    pixel_array[0],
                    row_offset=pos[0].RowPositionInTotalImagePixelMatrix,
                    column_offset=pos[0].ColumnPositionInTotalImagePixelMatrix,
                    tile_rows=rows,
                    tile_columns=columns,
                )
            )
        ]

        if len(source_image_indices) == 0:
            logger.warning(
                'Encoding an empty image with "omit_empty_frames" '
                'set to True. Reverting to encoding all frames since omitting '
                'all frames is not possible.'
            )
            return (list(range(len(plane_positions))), True)

        return (source_image_indices, False)

    @staticmethod
    def _get_derivation_source_image_item(
        source_image: Dataset,
        frame_number: int | None,
        locations_preserved: bool,
    ) -> Dataset:
        """Create an item of the Source Image Sequence from a source image.

        Parameters
        ----------
        source_image: pydicom.Dataset
            Dataset of the source image to record.
        frame_number: int | None
            Frame number (1-based) of the source image to record. This should
            be provided (not None) if and only if the source image is a
            multiframe image.
        locations_preserved: bool
            Whether the spatial locations are preserved between the source
            image and derived image being created.

        Returns
        -------
        pydicom.Dataset:
            Dataset object representing an item of the Source Image Sequence
            (as placed within the Derivation Image Sequence within the Per
            Frame Functional Groups Sequence).

        """
        # NB this function is called many times in a loop when there are a
        # large number of frames, and has been observed to dominate the
        # creation time of some segmentations. Therefore we use low-level
        # pydicom primitives to improve performance as much as possible
        derivation_src_img_item = Dataset()

        derivation_src_img_item.add(
            DataElement(
                0x00081150,  # ReferencedSOPClassUID
                'UI',
                source_image[0x00080016].value  # SOPClassUID
            )
        )
        derivation_src_img_item.add(
            DataElement(
                0x00081155,  # ReferencedSOPInstanceUID
                'UI',
                source_image[0x00080018].value  # SOPInstanceUID
            )
        )
        derivation_src_img_item.add(
            DataElement(
                0x0040a170,  # PurposeOfReferenceCodeSequence
                'SQ',
                [_PURPOSE_CODE]
            )
        )
        derivation_src_img_item.add(
            DataElement(
                0x0028135a,  # SpatialLocationsPreserved
                'CS',
                'YES' if locations_preserved else 'NO'
            )
        )
        if frame_number is not None:
            # A single multi-frame source image
            derivation_src_img_item.add(
                DataElement(
                    0x00081160,  # ReferencedFrameNumber
                    'IS',
                    frame_number,
                )
            )
        return derivation_src_img_item

    @staticmethod
    def _get_pffg_item(
        dimension_index_values: list[int],
        plane_position: PlanePositionSequence,
        derivation_source_image_items: Sequence[Dataset] | None,
        coordinate_system: CoordinateSystemNames | None,
        derivation: CodedConcept,
    ) -> Dataset:
        """Get a single item of the Per Frame Functional Groups Sequence.

        This is a helper method used in the common multiframe constructor.

        Parameters
        ----------
        dimension_index_values: List[int]
            Dimension index values for this frame.
        plane_position: highdicom.seg.PlanePositionSequence
            Plane position of this frame.
        derivation_source_image_items: Sequence[pydicom.Dataset] | None
            Items of the Source Image Sequence, to place into the Derivation
            Image Sequence, if any, for this frame.
        coordinate_system: Optional[highdicom.CoordinateSystemNames]
            Coordinate system used, if any.
        derivation: highdicom.sr.CodedConcept
            Coded description of the derivation of this frame from the source
            image(s).

        Returns
        -------
        pydicom.Dataset
            Dataset representing the item of the Per Frame Functional Groups
            Sequence for this frame frame.

        """
        # NB this function is called many times in a loop when there are a
        # large number of frames, and has been observed to dominate the
        # creation time of some segmentations. Therefore we use low-level
        # pydicom primitives to improve performance as much as possible
        pffg_item = Dataset()
        frame_content_item = Dataset()

        frame_content_item.add(
            DataElement(
                0x00209157,  # DimensionIndexValues
                'UL',
                dimension_index_values,
            )
        )

        pffg_item.add(
            DataElement(
                0x00209111,  # FrameContentSequence
                'SQ',
                [frame_content_item]
            )
        )

        if coordinate_system is not None:
            if coordinate_system == CoordinateSystemNames.SLIDE:
                pffg_item.add(
                    DataElement(
                        0x0048021a,  # PlanePositionSlideSequence
                        'SQ',
                        plane_position
                    )
                )
            else:
                pffg_item.add(
                    DataElement(
                        0x00209113,  # PlanePositionSequence
                        'SQ',
                        plane_position
                    )
                )

        if (
            derivation_source_image_items is not None and
            len(derivation_source_image_items) > 0
        ):
            derivation_image_item = Dataset()
            derivation_image_item.add(
                DataElement(
                    0x00089215,  # DerivationCodeSequence
                    'SQ',
                    [derivation]
                )
            )

            derivation_image_item.add(
                DataElement(
                    0x00082112,  # SourceImageSequence
                    'SQ',
                    derivation_source_image_items,
                )
            )
            pffg_item.add(
                DataElement(
                    0x00089124,  # DerivationImageSequence
                    'SQ',
                    [derivation_image_item]
                )
            )
        else:
            # Determining the source images that map to the frame is not
            # always trivial. Since DerivationImageSequence is a type 2
            # attribute, we leave its value empty.
            pffg_item.add(
                DataElement(
                    0x00089124,  # DerivationImageSequence
                    'SQ',
                    []
                )
            )

        return pffg_item

    def _add_source_image_references(
        self,
        source_images: Sequence[Dataset],
        further_source_images: Sequence[Dataset] | None,
    ) -> None:
        """Add source images to the source image sequence.

        Parameters
        ----------
        source_images: pydicom.Dataset
            Source images.
        further_source_images: pydicom.Dataset | None
            Further images provided by the user, if any. These are not used to
            defined the spatial positions of the frames but are otherwise
            treated the same way as regular source images.

        """
        if further_source_images is not None:
            # We make no requirement here that images should be from the same
            # series etc, but they should belong to the same study and be image
            # objects
            for s_img in further_source_images:
                if not isinstance(s_img, Dataset):
                    raise TypeError(
                        "All items in 'further_source_images' should be "
                        "of type 'pydicom.Dataset'."
                    )
                if s_img.StudyInstanceUID != self.StudyInstanceUID:
                    raise ValueError(
                        "All items in 'further_source_images' should belong "
                        "to the same study as 'source_images'."
                    )
                if not does_iod_have_pixel_data(s_img.SOPClassUID):
                    raise ValueError(
                        "All items in 'further_source_images' should be "
                        "image objects."
                    )
        else:
            further_source_images = []

        # Note that appending directly to the SourceImageSequence is typically
        # slow so it's more efficient to build as a Python list then convert
        # later. We save conversion for after the main loop
        source_image_seq: list[Dataset] = []
        referenced_series: dict[str, list[Dataset]] = defaultdict(list)
        for s_img in chain(source_images, further_source_images):
            ref = Dataset()
            ref.ReferencedSOPClassUID = s_img.SOPClassUID
            ref.ReferencedSOPInstanceUID = s_img.SOPInstanceUID
            source_image_seq.append(ref)
            referenced_series[s_img.SeriesInstanceUID].append(ref)
        self.SourceImageSequence = source_image_seq

        # Common Instance Reference
        ref_image_seq: list[Dataset] = []
        for series_instance_uid, referenced_images in referenced_series.items():
            ref = Dataset()
            ref.SeriesInstanceUID = series_instance_uid
            ref.ReferencedInstanceSequence = referenced_images
            ref_image_seq.append(ref)
        self.ReferencedSeriesSequence = ref_image_seq

    def _add_slide_coordinate_metadata(
        self,
        source_image: Dataset,
        origin: tuple[float, float, float],
        plane_orientation: PlaneOrientationSequence,
        tile_positions: np.ndarray,
        pixel_measures: PixelMeasuresSequence,
        are_spatial_locations_preserved: bool,
        is_tiled: bool,
        total_pixel_matrix_size: tuple[int, int] | None = None,
    ) -> None:
        """Add metadata related to the slide coordinate system.

        This is a helper method used in the constructor.

        Parameters
        ----------
        source_image: pydicom.Dataset
            The source image (assumed to be a single source image).
        origin: tuple[float, float, float]
            Position of the origin of the total pixel matrix as a tuple of
            float (x, y, x).
        plane_orientation: highdicom.PlaneOrientationSequence
            Plane orientation sequence for the segmentation.
        tile_positions: numpy.ndarray
            Tile positions (row, column) of each plane within the total pixel
            matrix.
        pixel_measures: highdicom.PixelMeasuresSequence
            PixelMeasuresSequence for the segmentation.
        are_spatial_locations_preserved: bool
            Whether spatial locations are preserved between the source image
            and the segmentation.
        is_tiled: bool
            Whether the source image is a tiled image.
        total_pixel_matrix_size: Optional[Tuple[int, int]]
            Size (rows, columns) of the total pixel matrix, if known. If None,
            this will be deduced from the specified plane position values.
            Explicitly providing the total pixel matrix size is required if the
            total pixel matrix is smaller than the total area covered by the
            provided tiles (i.e. the provided plane positions are padded).

        """
        self.ImageOrientationSlide = deepcopy(
            plane_orientation[0].ImageOrientationSlide
        )
        if are_spatial_locations_preserved and is_tiled:
            self.TotalPixelMatrixOriginSequence = deepcopy(
                source_image.TotalPixelMatrixOriginSequence
            )
            self.TotalPixelMatrixRows = source_image.TotalPixelMatrixRows
            self.TotalPixelMatrixColumns = source_image.TotalPixelMatrixColumns
            self.TotalPixelMatrixFocalPlanes = 1
        elif are_spatial_locations_preserved and not is_tiled:
            self.ImageCenterPointCoordinatesSequence = deepcopy(
                source_image.ImageCenterPointCoordinatesSequence
            )
        else:
            if is_tiled:
                origin_item = Dataset()
                origin_item.XOffsetInSlideCoordinateSystem = \
                    format_number_as_ds(origin[0])
                origin_item.YOffsetInSlideCoordinateSystem = \
                    format_number_as_ds(origin[1])
                origin_item.ZOffsetInSlideCoordinateSystem = \
                    format_number_as_ds(origin[2])
                self.TotalPixelMatrixOriginSequence = [origin_item]
                self.TotalPixelMatrixFocalPlanes = 1
                if total_pixel_matrix_size is None:
                    self.TotalPixelMatrixRows = int(
                        tile_positions[:, 0].max() +
                        self.Rows - 1
                    )
                    self.TotalPixelMatrixColumns = int(
                        tile_positions[:, 1].max() +
                        self.Columns - 1
                    )
                else:
                    self.TotalPixelMatrixRows = total_pixel_matrix_size[0]
                    self.TotalPixelMatrixColumns = total_pixel_matrix_size[1]
            else:
                transform = ImageToReferenceTransformer(
                    image_position=origin,
                    image_orientation=(
                        plane_orientation[0].ImageOrientationSlide
                    ),
                    pixel_spacing=pixel_measures[0].PixelSpacing
                )
                center_image_coordinates = np.array(
                    [[self.Columns / 2, self.Rows / 2]],
                    dtype=float
                )
                center_reference_coordinates = transform(
                    center_image_coordinates
                )
                x_center = center_reference_coordinates[0, 0]
                y_center = center_reference_coordinates[0, 1]
                z_center = center_reference_coordinates[0, 2]
                center_item = Dataset()
                center_item.XOffsetInSlideCoordinateSystem = \
                    format_number_as_ds(x_center)
                center_item.YOffsetInSlideCoordinateSystem = \
                    format_number_as_ds(y_center)
                center_item.ZOffsetInSlideCoordinateSystem = \
                    format_number_as_ds(z_center)
                self.ImageCenterPointCoordinatesSequence = [center_item]

    def _check_tiled_dimension_organization(
        self,
        dimension_organization_type: (
            DimensionOrganizationTypeValues |
            str |
            None
        ),
        is_tiled: bool,
        omit_empty_frames: bool,
        plane_positions: Sequence[PlanePositionSequence],
        tile_pixel_array: bool,
        rows: int,
        columns: int,
        num_channels: int,
    ) -> DimensionOrganizationTypeValues | None:
        """Checks that the specified Dimension Organization Type is valid.

        Parameters
        ----------
        dimension_organization_type: Union[highdicom.enum.DimensionOrganizationTypeValues, str, None]
           The specified DimensionOrganizationType for the output Segmentation.
        is_tiled: bool
            Whether the source image is a tiled image.
        omit_empty_frames: bool
            Whether it was specified to omit empty frames.
        tile_pixel_array: bool
            Whether the total pixel matrix was passed.
        plane_positions: Sequence[highdicom.PlanePositionSequence]
            Plane positions of all frames.
        rows: int
            Number of rows in each frame of the segmentation image.
        columns: int
            Number of columns in each frame of the segmentation image.
        num_channels:
            Number of channels included in this image.

        Returns
        -------
        Optional[highdicom.enum.DimensionOrganizationTypeValues]:
            DimensionOrganizationType to use for the output Segmentation.

        """  # noqa: E501
        if (
            dimension_organization_type ==
            DimensionOrganizationTypeValues.THREE_DIMENSIONAL_TEMPORAL
        ):
            raise ValueError(
                "Value of 'THREE_DIMENSIONAL_TEMPORAL' for "
                "parameter 'dimension_organization_type' is not supported."
            )
        if is_tiled and dimension_organization_type is None:
            dimension_organization_type = \
                DimensionOrganizationTypeValues.TILED_SPARSE

        if dimension_organization_type is not None:
            dimension_organization_type = DimensionOrganizationTypeValues(
                dimension_organization_type
            )
            tiled_dimension_organization_types = (
                DimensionOrganizationTypeValues.TILED_SPARSE,
                DimensionOrganizationTypeValues.TILED_FULL,
            )

            if (
                dimension_organization_type in
                tiled_dimension_organization_types
            ):
                if not is_tiled:
                    raise ValueError(
                        f"A value of {dimension_organization_type.value} "
                        'for parameter "dimension_organization_type" is '
                        'only valid if the source images are tiled.'
                    )

            if (
                dimension_organization_type ==
                DimensionOrganizationTypeValues.TILED_FULL
            ):
                # Need to check positions if they were not generated by us
                # when using tile_pixel_array
                if (
                    not tile_pixel_array and
                    not are_plane_positions_tiled_full(
                        plane_positions,
                        rows,
                        columns,
                    )
                ):
                    raise ValueError(
                        'A value of "TILED_FULL" for parameter '
                        '"dimension_organization_type" is not permitted '
                        'because the "plane_positions" of the segmentation '
                        'do not follow the relevant requirements. See '
                        'https://dicom.nema.org/medical/dicom/current/output/'
                        'chtml/part03/sect_C.7.6.17.3.html#sect_C.7.6.17.3.'
                    )

                # A TILED_FULL image can only contain nultiple channels if they
                # use certain values. Specifically multiple segments or
                # multiple optical paths (but multiple real world value maps
                # for a parametric map are NOT allowed). This check needs to be
                # generalized but the following works for the types of channels
                # currently supported (segments and RWVMs)
                if num_channels > 1 and self.SOPClassUID != SegmentationStorage:
                    raise ValueError(
                        'A value of "TILED_FULL" for parameter '
                        '"dimension_organization_type" is not permitted '
                        'because the image contains multiple channels. See '
                        'https://dicom.nema.org/medical/dicom/current/output/'
                        'chtml/part03/sect_C.7.6.17.3.html#sect_C.7.6.17.3.'
                    )

                if omit_empty_frames:
                    raise ValueError(
                        'Parameter "omit_empty_frames" should be False if '
                        'using "dimension_organization_type" of "TILED_FULL".'
                    )

        return dimension_organization_type

    def _standardize_frame_index(
        self,
        frame_number: int,
        as_index: bool,
    ) -> int:
        """Standardize frame index from different conventions.

        Also ensures that the frame index is valid in this image.

        Parameters
        ----------
        frame_number: int
            Number of the frame to retrieve. This is interpreted either as a
            1-based frame number (i.e. the first frame is numbered 1) or a
            0-based index instead (as is more common in Python), depending on
            value of the `as_index` parameter.
        as_index: bool
            Interpret the input `frame_number` as a 0-based index, instead of
            the default 1-based index.

        Returns
        -------
        int:
            Zero-based frame index, validated for use for this image.

        """
        if as_index:
            if frame_number < 0 or frame_number >= self.number_of_frames:
                raise IndexError(
                    f"Invalid frame index '{frame_number}' for image with "
                    f"{self.number_of_frames} frames. Note that frame numbers "
                    "use a 0-based index when 'as_index' is True."
                )

            return frame_number
        else:
            if frame_number < 1 or frame_number > self.number_of_frames:
                raise IndexError(
                    f"Invalid frame number '{frame_number}' for image with "
                    f"{self.number_of_frames} frame. Note that frame numbers "
                    "use a 1-based index."
                )

            return frame_number - 1

    def get_raw_frame(
        self,
        frame_number: int,
        as_index: bool = False,
    ) -> bytes:
        """Get the raw data for an encoded frame as bytes.

        Parameters
        ----------
        frame_number: int
            Number of the frame to retrieve. Under the default behavior, this
            is interpreted as a 1-based frame number (i.e. the first frame is
            numbered 1). This matches the convention used within DICOM when
            referring to frames within an image. To use a 0-based index instead
            (as is more common in Python), use the `as_index` parameter.
        as_index: bool
            Interpret the input `frame_number` as a 0-based index, instead of
            the default 1-based index.

        Returns
        -------
        bytes:
            Raw encoded data relating to the requested frame.

        Note
        ----
        In some situations, where the number of bits allocated is 1, the
        transfer syntax is not encapsulated (i.e. is native), and the number of
        pixels per frame is not a multiple of 8, frame boundaries are not
        aligned with byte boundaries in the raw bytes. In this situation, the
        returned bytes will contain the minimum range of bytes required to
        entirely contain the requested frame, however some bits may need
        stripping from the start and/or end to get the bits related to the
        requested frame.

        """
        frame_index = self._standardize_frame_index(frame_number, as_index)

        if self._file_reader is not None:
            with self._file_reader:
                return self._file_reader.read_frame_raw(frame_index)

        if UID(self.file_meta.TransferSyntaxUID).is_encapsulated:
            return get_frame(
                self.PixelData,
                index=frame_index,
                number_of_frames=self.number_of_frames,
            )
        else:
            if self.PhotometricInterpretation == 'YBR_FULL_422':
                # Account for subsampling of CB and CR when calculating
                # expected number of samples
                # See https://dicom.nema.org/medical/dicom/current/output/chtml
                # /part03/sect_C.7.6.3.html#sect_C.7.6.3.1.2
                n_pixels = self.Rows * self.Columns * 2
            else:
                n_pixels = self.Rows * self.Columns * self.SamplesPerPixel

            frame_length_bits = self.BitsAllocated * n_pixels
            if self.BitsAllocated == 1 and (n_pixels % 8 != 0):
                start = (frame_index * frame_length_bits) // 8
                end = ((frame_index + 1) * frame_length_bits + 7) // 8
            else:
                frame_length = frame_length_bits // 8
                start = frame_index * frame_length
                end = start + frame_length

            if 'PixelData' in self:
                return self.PixelData[start:end]
            elif 'FloatPixelData' in self:
                return self.FloatPixelData[start:end]
            elif 'DoubleFloatPixelData' in self:
                return self.DoubleFloatPixelData[start:end]
            else:
                raise AttributeError('Dataset contains no pixel data.')

    def get_stored_frame(
        self,
        frame_number: int,
        as_index: bool = False,
    ) -> np.ndarray:
        """Get a single frame of stored values.

        Stored values are the pixel values stored within the dataset. They have
        been decompressed from the raw bytes (if necessary), interpreted as the
        correct pixel datatype (according to the pixel representation and
        planar configuration) and reshaped into a 2D (grayscale image) or 3D
        (color) NumPy array. However, no further pixel transform, such as
        the modality transform, VOI transforms, palette color LUTs, or ICC
        profile, has been applied.

        Frames are decoded lazily as requested (and furthermore, retrieved
        lazily from file if the image was read with
        ``lazy_frame_retrieval=True``). As result, for a small number of
        frames, this will be far faster than using ``.pixel_array``.

        To get frames with pixel transforms applied (as is appropriate for
        most applications), use :func:`highdicom.Image.get_frame`
        instead.

        Parameters
        ----------
        frame_number: int
            Number of the frame to retrieve. Under the default behavior, this
            is interpreted as a 1-based frame number (i.e. the first frame is
            numbered 1). This matches the convention used within DICOM when
            referring to frames within an image. To use a 0-based index instead
            (as is more common in Python), use the `as_index` parameter.
        as_index: bool
            Interpret the input `frame_number` as a 0-based index, instead of
            the default 1-based index.

        Returns
        -------
        numpy.ndarray
            Numpy array of stored values. This will have shape (Rows, Columns)
            for a grayscale image, or (Rows, Columns, 3) for a color image. The
            data type will depend on how the pixels are stored in the file, and
            may be signed or unsigned integers or float.

        """
        frame_index = self._standardize_frame_index(frame_number, as_index)

        if self._pixel_array is None:
            raw_frame = self.get_raw_frame(frame_number, as_index=as_index)
            frame = decode_frame(
                value=raw_frame,
                transfer_syntax_uid=self.transfer_syntax_uid,
                rows=self.Rows,
                columns=self.Columns,
                samples_per_pixel=self.SamplesPerPixel,
                bits_allocated=self.BitsAllocated,
                bits_stored=self.get('BitsStored', self.BitsAllocated),
                photometric_interpretation=self.PhotometricInterpretation,
                pixel_representation=self.get('PixelRepresentation'),
                planar_configuration=self.get('PlanarConfiguration'),
                index=frame_index,
                pixel_keyword=_deduce_pixel_data_keyword(self),
            )
        else:
            if self.number_of_frames == 1:
                frame = self.pixel_array.copy()
            else:
                frame = self.pixel_array[frame_index].copy()

        return frame

    def get_stored_frames(
        self,
        frame_numbers: Iterable[int] | None = None,
        as_indices: bool = False,
    ):
        """Get a stack of frames of stored values.

        Frames are decoded lazily as requested (and furthermore, retrieved
        lazily from file if the image was read with
        ``lazy_frame_retrieval=True``). As result, for a small number of
        frames, this will be far faster than using ``.pixel_array``.

        Parameters
        ----------
        frame_numbers: Iterable[int] | None
            Iterable yielding the frame numbers. The returned array will have
            the specified frames stacked down the first dimension. Under the
            default behavior, the frame numbers are interpreted as a 1-based
            frame numbers (i.e. the first frame is numbered 1). This matches
            the convention used within DICOM when referring to frames within an
            image. To use 0-based indices instead (as is more common in
            Python), use the `as_indices` parameter. If ``None``, all frames
            are retrieved in the order they are stored in the image.
        as_indices: bool
            Interpret each item in the input `frame_numbers` as a 0-based
            index, instead of the default behavior of interpreting them as
            1-based frame numbers.

        Returns
        -------
        numpy.ndarray
            Numpy array of stored values. This will have shape (N, Rows,
            Columns) for a grayscale image, or (N, Rows, Columns, 3) for a
            color image, where ``N`` is the length of the input
            ``frame_numbers`` (or the number of frames in the image if
            ``frame_numbers`` is ``None``). The data type will depend on how
            the pixels are stored in the file, and may be signed or unsigned
            integers or float.

        """  # noqa; E501
        if frame_numbers is None:
            if as_indices:
                frame_numbers = range(0, self.number_of_frames)
            else:
                frame_numbers = range(1, self.number_of_frames + 1)

        context_manager = (
            self._file_reader
            if self._file_reader is not None
            else nullcontext()
        )

        output_frames = []
        with context_manager:

            # loop through output frames
            for frame_number in frame_numbers:

                frame_index = self._standardize_frame_index(
                    frame_number,
                    as_indices,
                )
                if self._pixel_array is None:
                    raw_frame = self.get_raw_frame(
                        frame_number,
                        as_index=as_indices
                    )
                    frame = decode_frame(
                        value=raw_frame,
                        transfer_syntax_uid=self.transfer_syntax_uid,
                        rows=self.Rows,
                        columns=self.Columns,
                        samples_per_pixel=self.SamplesPerPixel,
                        bits_allocated=self.BitsAllocated,
                        bits_stored=self.get(
                            'BitsAllocated',
                            self.BitsAllocated
                        ),
                        photometric_interpretation=(
                            self.PhotometricInterpretation
                        ),
                        pixel_representation=self.get('PixelRepresentation'),
                        planar_configuration=self.get('PlanarConfiguration'),
                        index=frame_index,
                        pixel_keyword=_deduce_pixel_data_keyword(self),
                    )
                else:
                    if self.number_of_frames == 1:
                        frame = self.pixel_array.copy()
                    else:
                        frame = self.pixel_array[frame_index].copy()

                output_frames.append(frame)

        return np.stack(output_frames)

    def get_frame(
        self,
        frame_number: int,
        as_index: bool = False,
        *,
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
        """Get a single frame of pixels, with transforms applied.

        This method retrieves a frame of stored values and applies various
        intensity transforms specified within the dataset to them, depending on
        the options provided.

        Parameters
        ----------
        frame_number: int
            Number of the frame to retrieve. Under the default behavior, this
            is interpreted as a 1-based frame number (i.e. the first frame is
            numbered 1). This matches the convention used within DICOM when
            referring to frames within an image. To use a 0-based index instead
            (as is more common in Python), use the `as_index` parameter.
        as_index: bool
            Interpret the input `frame_number` as a 0-based index, instead of
            the default behavior of interpreting it as a 1-based frame number.
        dtype: Union[type, str, numpy.dtype],
            Data type of the output array.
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
            dataset) which limits the range of pixel values to a particular
            range of interest, using either a windowing operation or a LUT.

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

        Returns
        -------
        numpy.ndarray
            Numpy array of frame with pixel transforms applied. This will have
            shape (Rows, Columns) for a grayscale image, or (Rows, Columns, 3)
            for a color image. The data type is controlled by the ``dtype``
            parameter.

        """  # noqa; E501
        frame_index = self._standardize_frame_index(frame_number, as_index)

        frame = self.get_stored_frame(frame_number, as_index=as_index)

        frame_transform = _CombinedPixelTransform(
            self,
            frame_index=frame_index,
            output_dtype=dtype,
            apply_real_world_transform=apply_real_world_transform,
            real_world_value_map_selector=real_world_value_map_selector,
            apply_modality_transform=apply_modality_transform,
            apply_voi_transform=apply_voi_transform,
            voi_transform_selector=voi_transform_selector,
            voi_output_range=voi_output_range,
            apply_presentation_lut=apply_presentation_lut,
            apply_palette_color_lut=apply_palette_color_lut,
            apply_icc_profile=apply_icc_profile,
        )

        return frame_transform(frame)

    def get_frames(
        self,
        frame_numbers: Iterable[int] | None = None,
        as_indices: bool = False,
        *,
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
    ):
        """Get a stack of frames, with transforms applied.

        This method retrieves frames of stored values and applies various
        intensity transforms specified within the dataset to them, depending on
        the options provided.

        Parameters
        ----------
        frame_numbers: Iterable[int] | None
            Iterable yielding the frame numbers. The returned array will have
            the specified frames stacked down the first dimension. Under the
            default behavior, the frame numbers are interpreted as a 1-based
            frame numbers (i.e. the first frame is numbered 1). This matches
            the convention used within DICOM when referring to frames within an
            image. To use 0-based indices instead (as is more common in
            Python), use the `as_indices` parameter. If ``None``, all frames
            are retrieved in the order they are stored in the image.
        as_indices: bool
            Interpret each item in the input `frame_numbers` as a 0-based
            index, instead of the default behavior of interpreting them as
            1-based frame numbers.
        dtype: Union[type, str, numpy.dtype],
            Data type of the output array.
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
            dataset) which limits the range of pixel values to a particular
            range of interest, using either a windowing operation or a LUT.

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

        Returns
        -------
        numpy.ndarray
            Numpy array of frames with pixel transforms applied. This will have
            shape (N, Rows, Columns) for a grayscale image, or (N, Rows,
            Columns, 3) for a color image, where ``N`` is the length of the
            input ``frame_numbers`` (or the number of frames in the image if
            ``frame_numbers`` is ``None``). The data type is controlled by the
            ``dtype`` parameter.

        """  # noqa; E501
        if frame_numbers is None:
            if as_indices:
                frame_numbers = range(0, self.number_of_frames)
            else:
                frame_numbers = range(1, self.number_of_frames + 1)

        shared_frame_transform = _CombinedPixelTransform(
            self,
            apply_real_world_transform=apply_real_world_transform,
            real_world_value_map_selector=real_world_value_map_selector,
            apply_modality_transform=apply_modality_transform,
            apply_voi_transform=apply_voi_transform,
            voi_transform_selector=voi_transform_selector,
            voi_output_range=voi_output_range,
            apply_presentation_lut=apply_presentation_lut,
            apply_palette_color_lut=apply_palette_color_lut,
            apply_icc_profile=apply_icc_profile,
            output_dtype=dtype,
        )

        context_manager = (
            self._file_reader
            if self._file_reader is not None
            else nullcontext()
        )

        output_frames = []
        with context_manager:

            # loop through output frames
            for frame_number in frame_numbers:

                frame_index = self._standardize_frame_index(
                    frame_number,
                    as_indices,
                )

                if shared_frame_transform.applies_to_all_frames:
                    frame_transform = shared_frame_transform
                else:
                    frame_transform = _CombinedPixelTransform(
                        self,
                        frame_index=frame_index,
                        apply_real_world_transform=apply_real_world_transform,
                        real_world_value_map_selector=real_world_value_map_selector,  # noqa: E501
                        apply_modality_transform=apply_modality_transform,
                        apply_voi_transform=apply_voi_transform,
                        voi_transform_selector=voi_transform_selector,
                        voi_output_range=voi_output_range,
                        apply_presentation_lut=apply_presentation_lut,
                        apply_palette_color_lut=apply_palette_color_lut,
                        apply_icc_profile=apply_icc_profile,
                        output_dtype=dtype,
                    )

                if self._pixel_array is None:
                    if self._file_reader is not None:
                        frame_bytes = self._file_reader.read_frame_raw(
                            frame_index
                        )
                    else:
                        frame_bytes = self.get_raw_frame(frame_index + 1)
                    frame = frame_transform(frame_bytes, frame_index)
                else:
                    if self.pixel_array.ndim == 2:
                        if frame_index == 0:
                            frame = self.pixel_array
                        else:
                            raise IndexError(
                                f'Index {frame_index} is out of bounds for '
                                'an image with a single frame.'
                            )
                    else:
                        frame = self.pixel_array[frame_index]
                    frame = frame_transform(frame, frame_index)

                output_frames.append(frame)

        return np.stack(output_frames)

    @property
    def pixel_array(self):
        """Get the full pixel array of stored values for all frames.

        This method is consistent with the behavior of the pydicom Dataset
        class, but additionally functions correctly when lazy frame retrieval
        is used.

        Returns
        -------
        numpy.ndarray:
            Full pixel array of stored values, ordered by frame number. Shape
            is (frames, rows, columns, samples). The frame dimension is omitted
            if it is equal to 1. The samples dimension is omitted for grayscale
            images, and 3 for color images.

        """
        if self._file_reader is not None:
            if self._pixel_array is None:
                # Need to override pydicom's behavior here to perform lazy
                # reading
                if self.number_of_frames == 1:
                    pixel_array = self.get_stored_frame(1)
                else:
                    pixel_array = self.get_stored_frames()
                self._pixel_array = pixel_array
            else:
                # pydicom will complain about missing PixelData even if
                # self._pixel_array is already cached
                return self._pixel_array

        # Defer to pydicom
        return super().pixel_array

    def __getstate__(self) -> dict[str, Any]:
        """Get the state for pickling.

        This is required to work around the fact that a sqlite3
        Connection object cannot be pickled.

        Returns
        -------
        Dict[str, Any]:
            State of the object.

        """
        state = super().__dict__.copy()

        db_data = self._serialize_db()

        del state['_db_con']
        state['db_data'] = db_data

        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Set the state of the object.

        This is required to work around the fact that a sqlite3
        Connection object cannot be pickled.

        Parameters
        ----------
        state: Dict[str, Any]
            State of the object.

        """
        self._db_con = sqlite3.connect(':memory:')
        with self._db_con:
            self._db_con.executescript(state['db_data'].decode('utf-8'))

        del state['db_data']

        self.__dict__.update(state)

    def _serialize_db(self) -> bytes:
        """Get a serialized copy of the internal database.

        Returns
        -------
        bytes:
            Serialized copy of the internal database.

        """
        return b''.join(
            [
                line.encode('utf-8')
                for line in self._db_con.iterdump()
            ]
        )

    @staticmethod
    def _standardize_lut_value(elem: DataElement):
        """Standardize a value of a data element to store in a LUT.

        Most values are returned unchanged, however sequences are assumed to
        represent codes and the code is returned as a single string.

        Parameters
        ----------
        elem: pydicom.DataElement
            Data Element

        Returns
        -------
        Any:
            Value from the element suitable for storing in SQL table.

        """
        v = elem.value

        # Interpret a sequence as a code
        if isinstance(v, DataElementSequence):
            return v[0].CodingSchemeDesignator + v[0].CodeValue

        return v

    def _build_luts(self) -> None:
        """Build lookup tables for efficient querying.

        Two lookup tables are currently constructed. The first maps the
        SOPInstanceUIDs of all datasets referenced in the image to a
        tuple containing the StudyInstanceUID, SeriesInstanceUID and
        SOPInstanceUID.

        The second look-up table contains information about each frame of the
        segmentation, including the segment it contains, the instance and frame
        from which it was derived (if these are unique), and its dimension
        index values.

        """
        if not hasattr(self, '_file_reader'):
            self._file_reader = None
        self._coordinate_system = get_image_coordinate_system(
            self
        )

        if is_multiframe_image(self):
            self._build_luts_multiframe()
        else:
            self._build_luts_single_frame()

    def _build_luts_single_frame(self) -> None:
        """Populates LUT information for a single frame image."""
        self._is_tiled_full = False
        self._dim_ind_pointers = []
        self._dim_ind_col_names = {}
        self._missing_reference_instances = []
        frame_references = []
        referenced_uids = self._get_ref_instance_uids()
        all_referenced_sops = {uids[2] for uids in referenced_uids}

        col_defs = []
        col_defs.append('FrameNumber INTEGER PRIMARY KEY')
        col_data = [[1]]

        if self._coordinate_system == CoordinateSystemNames.PATIENT:
            for t in [
                0x0020_0032,  # ImagePositionPatient
                0x0020_0037,  # ImageOrientionPatient
                0x0028_0030,  # PixelSpacing
                0x0018_0088,  # SpacingBetweenSlices
            ]:
                vr, vm_str, _, _, kw = get_entry(t)

                vm = int(vm_str)
                sql_type = _DCM_SQL_TYPE_MAP[vr]

                if kw in self:
                    v = self.get(kw)
                    if vm > 1:
                        for i, v in enumerate(v):
                            col_defs.append(f'{kw}_{i} {sql_type} NOT NULL')
                            col_data.append([v])
                    else:
                        col_defs.append(f'{kw} {sql_type} NOT NULL')
                        col_data.append([v])

        for source_image_item in self.get('SourceImageSequence', []):
            ref_uid = source_image_item.ReferencedSOPInstanceUID

            locations_preserved = source_image_item.get(
                'SpatialLocationsPreserved'
            )

            frame_number: int | None = None
            if 'ReferencedFrameNumber' in source_image_item:
                frame_number = source_image_item.ReferencedFrameNumber

            frame_references.append(
                (
                    1,
                    ref_uid,
                    frame_number,
                    locations_preserved,
                )
            )

            if ref_uid not in all_referenced_sops:
                self._missing_reference_instances.append(ref_uid)

        referenced_uids = self._get_ref_instance_uids()
        self._db_con = sqlite3.connect(":memory:")
        self._create_ref_instance_table(referenced_uids)

        self._create_frame_lut(col_defs, col_data)

    def _build_luts_multiframe(self) -> None:
        """Build lookup tables for efficient querying.

        Two lookup tables are currently constructed. The first maps the
        SOPInstanceUIDs of all datasets referenced in the image to a
        tuple containing the StudyInstanceUID, SeriesInstanceUID and
        SOPInstanceUID.

        The second look-up table contains information about each frame of the
        segmentation, including the segment it contains, the instance and frame
        from which it was derived (if these are unique), and its dimension
        index values.

        """
        referenced_uids = self._get_ref_instance_uids()
        all_referenced_sops = {uids[2] for uids in referenced_uids}

        self._is_tiled_full = (
            hasattr(self, 'DimensionOrganizationType') and
            self.DimensionOrganizationType == 'TILED_FULL'
        )

        self._dim_ind_pointers = []
        func_grp_pointers = {}
        dim_ind_positions = {}
        if 'DimensionIndexSequence' in self:
            self._dim_ind_pointers = [
                dim_ind.DimensionIndexPointer
                for dim_ind in self.DimensionIndexSequence
            ]
            for dim_ind in self.DimensionIndexSequence:
                ptr = dim_ind.DimensionIndexPointer
                if ptr in self._dim_ind_pointers:
                    grp_ptr = getattr(dim_ind, "FunctionalGroupPointer", None)
                    func_grp_pointers[ptr] = grp_ptr
            dim_ind_positions = {
                dim_ind.DimensionIndexPointer: i
                for i, dim_ind in enumerate(self.DimensionIndexSequence)
            }

        sfgs = None
        first_pffgs = None
        if 'SharedFunctionalGroupsSequence' in self:
            sfgs = self.SharedFunctionalGroupsSequence[0]
        if 'PerFrameFunctionalGroupsSequence' in self:
            first_pffgs = self.PerFrameFunctionalGroupsSequence[0]

        dim_indices: dict[int, list[int]] = {
            ptr: [] for ptr in self._dim_ind_pointers
        }
        dim_values: dict[int, list[Any]] = {
            ptr: [] for ptr in self._dim_ind_pointers
        }

        # Check for dimension index values in the shared functional groups
        if sfgs is not None:
            for ptr in self._dim_ind_pointers:
                grp_ptr = func_grp_pointers[ptr]
                dim_val = None
                if grp_ptr is not None:
                    try:
                        dim_val = sfgs[grp_ptr][0][ptr].value
                    except KeyError:
                        pass
                else:
                    try:
                        dim_val = sfgs[ptr].value
                    except KeyError:
                        pass
                if dim_val is not None:
                    dim_values[ptr] = [dim_val] * self.number_of_frames

        # Additional information that is not one of the indices
        extra_collection_pointers = []
        extra_collection_func_pointers = {}
        extra_collection_values: dict[int, list[Any]] = {}
        frame_references = []

        for grp_ptr, ptr in [
            # PlanePositionSequence/ImagePositionPatient
            (0x0020_9113, 0x0020_0032),
            # PlaneOrientationSequence/ImageOrientationPatient
            (0x0020_9116, 0x0020_0037),
            # PixelMeasuresSequence/PixelSpacing
            (0x0028_9110, 0x0028_0030),
            # PixelMeasuresSequence/SpacingBetweenSlices
            (0x0028_9110, 0x0018_0088),
            # FrameContentSequence/StackID
            (0x0020_9111, 0x0020_9056),
            # FrameContentSequence/InStackPositionNumber
            (0x0020_9111, 0x0020_9057),
            # RealWorldValueMappingSequence/LUTLabel
            (0x0040_9096, 0x0040_9210),
            # ConversionSourceAttributesSequence/ReferencedSOPInstanceUID
            (0x0020_9172, 0x0008_1155),
        ]:
            if ptr in self._dim_ind_pointers:
                # Skip if this attribute is already indexed due to being a
                # dimension index pointer
                continue

            found = False
            dim_val = None

            # Check whether the attribute is in the shared functional groups
            if sfgs is not None and grp_ptr in sfgs:
                grp_seq = None

                if grp_ptr is not None:
                    if grp_ptr in sfgs:
                        grp_seq = sfgs[grp_ptr].value[0]
                else:
                    grp_seq = sfgs

                if grp_seq is not None and ptr in grp_seq:
                    found = True

                    # Get the shared value
                    dim_val = self._standardize_lut_value(grp_seq[ptr])

            # Check whether the attribute is in the first per-frame functional
            # group. If so, assume that it is there for all per-frame functional
            # groups
            if first_pffgs is not None and grp_ptr in first_pffgs:
                grp_seq = None

                if grp_ptr is not None:
                    grp_seq = first_pffgs[grp_ptr].value[0]
                else:
                    grp_seq = first_pffgs

                if grp_seq is not None and ptr in grp_seq:
                    found = True

            if found:
                extra_collection_pointers.append(ptr)
                extra_collection_func_pointers[ptr] = grp_ptr
                if dim_val is not None:
                    # Use the shared value for all frames
                    extra_collection_values[ptr] = (
                        [dim_val] * self.number_of_frames
                    )
                else:
                    # Values will be collected later in loop through per-frame
                    # functional groups
                    extra_collection_values[ptr] = []

        slice_spacing_hint = None
        shared_pixel_spacing: list[float] | None = None

        # Get the shared orientation
        shared_image_orientation: list[float] | None = None
        if hasattr(self, 'ImageOrientationSlide'):
            shared_image_orientation = self.ImageOrientationSlide

        self._missing_reference_instances = []

        if self._is_tiled_full:
            # With TILED_FULL, there is no PerFrameFunctionalGroupsSequence,
            # so we have to deduce the per-frame information
            row_tag = 0x0048_021F  # RowPositionInTotalImagePixelMatrix
            col_tag = 0x0048_021E  # ColumnPositionInTotalImagePixelMatrix
            x_tag = 0x0040_072A  # XOffsetInSlideCoordinateSystem
            y_tag = 0x0040_073A  # YOffsetInSlideCoordinateSystem
            z_tag = 0x0040_074A  # ZOffsetInSlideCoordinateSystem
            tiled_full_dim_indices = {row_tag, col_tag}
            (
                channel_numbers,
                _,
                dim_values[col_tag],
                dim_values[row_tag],
                dim_values[x_tag],
                dim_values[y_tag],
                dim_values[z_tag],
            ) = (list(x) for x in zip(*iter_tiled_full_frame_data(self)))

            if (
                hasattr(self, 'SegmentSequence') and
                self.SegmentationType != 'LABELMAP'
            ):
                segment_tag = 0x0062_000B  # ReferencedSegmentNumber
                dim_values[segment_tag] = channel_numbers
                if len(self.SegmentSequence) > 1:
                    tiled_full_dim_indices |= {segment_tag}
            elif hasattr(self, 'OpticalPathSequence'):
                op_tag = 0x0048_0106  # OpticalPathIdentifier
                dim_values[op_tag] = channel_numbers
                if len(self.OpticalPathSequence) > 1:
                    tiled_full_dim_indices |= {op_tag}

            # If the image has a dimension index sequence, enforce that it
            # contains the expected indices
            if (
                'DimensionIndexSequence' in self and
                len(tiled_full_dim_indices - set(dim_indices.keys())) > 0
            ):
                expected_str = ", ".join(
                    keyword_for_tag(t) for t in tiled_full_dim_indices
                )
                raise RuntimeError(
                    'Expected images with '
                    '"DimensionOrganizationType" of "TILED_FULL" '
                    'to have the following dimension index pointers: '
                    f'{expected_str}.'
                )

            # Create indices for each of the dimensions
            for ptr, vals in dim_values.items():
                _, indices = np.unique(vals, return_inverse=True)
                dim_indices[ptr] = (indices + 1).tolist()

        else:
            # Some of the indexed pointers may be in the shared
            # functional groups
            if 'SharedFunctionalGroupsSequence' in self:
                sfgs = self.SharedFunctionalGroupsSequence[0]
                for ptr in extra_collection_pointers:
                    grp_ptr = extra_collection_func_pointers[ptr]

            for frame_number, frame_item in enumerate(
                self.get('PerFrameFunctionalGroupsSequence', []),
                1
            ):
                # Get dimension indices for this frame
                if len(self._dim_ind_pointers) > 0:
                    content_seq = frame_item.FrameContentSequence[0]
                    indices = content_seq.DimensionIndexValues
                    if not isinstance(indices, (MultiValue, list)):
                        # In case there is a single dimension index
                        indices = [indices]
                else:
                    indices = []

                if len(indices) != len(self._dim_ind_pointers):
                    raise RuntimeError(
                        'Unexpected mismatch between dimension index values in '
                        'per-frames functional groups sequence and items in '
                        'the dimension index sequence.'
                    )

                for ptr in self._dim_ind_pointers:
                    dim_indices[ptr].append(indices[dim_ind_positions[ptr]])

                    if len(dim_values[ptr]) >= self.number_of_frames:
                        # Values for this dimension were found in the shared
                        # functional groups
                        continue

                    grp_ptr = func_grp_pointers[ptr]
                    if grp_ptr is not None:
                        dim_val = self._standardize_lut_value(
                            frame_item[grp_ptr][0][ptr]
                        )
                    else:
                        dim_val = self._standardize_lut_value(
                            frame_item[ptr]
                        )
                    dim_values[ptr].append(dim_val)

                for ptr in extra_collection_pointers:
                    # Check this wasn't already found in the shared functional
                    # groups
                    if (
                        len(extra_collection_values[ptr]) ==
                        self.number_of_frames
                    ):
                        continue

                    grp_ptr = extra_collection_func_pointers[ptr]
                    if grp_ptr is not None:
                        dim_val = self._standardize_lut_value(
                            frame_item[grp_ptr][0][ptr]
                        )
                    else:
                        dim_val = self._standardize_lut_value(
                            frame_item[ptr]
                        )
                    extra_collection_values[ptr].append(dim_val)

                for der_im in getattr(
                    frame_item,
                    'DerivationImageSequence',
                    []
                ):
                    for source_image_item in der_im.get(
                        'SourceImageSequence',
                        []
                    ):
                        ref_uid = source_image_item.ReferencedSOPInstanceUID

                        locations_preserved = source_image_item.get(
                            'SpatialLocationsPreserved'
                        )

                        ref_frame_number: int | None = None
                        if 'ReferencedFrameNumber' in source_image_item:
                            ref_frame_number = (
                                source_image_item.ReferencedFrameNumber
                            )

                        frame_references.append(
                            (
                                frame_number,
                                ref_uid,
                                ref_frame_number,
                                locations_preserved,
                            )
                        )

                        if ref_uid not in all_referenced_sops:
                            self._missing_reference_instances.append(ref_uid)

                # Check that this doesn't have a conflicting orientation
                if shared_image_orientation is not None:
                    if hasattr(frame_item, 'PlaneOrientationSequence'):
                        iop = (
                            frame_item
                            .PlaneOrientationSequence[0]
                            .ImageOrientationPatient
                        )
                        if iop != shared_image_orientation:
                            shared_image_orientation = None

                    if hasattr(frame_item, 'PixelMeasuresSequence'):
                        measures = frame_item.PixelMeasuresSequence[0]

                        fm_slice_spacing = measures.get(
                            'SpacingBetweenSlices'
                        )
                        if (
                            slice_spacing_hint is not None and
                            fm_slice_spacing != slice_spacing_hint
                        ):
                            slice_spacing_hint = None

                        fm_pixel_spacing = measures.get('PixelSpacing')
                        if (
                            shared_pixel_spacing is not None and
                            fm_pixel_spacing != shared_pixel_spacing
                        ):
                            shared_pixel_spacing = None

        self._db_con = sqlite3.connect(":memory:")

        self._create_ref_instance_table(referenced_uids)

        # Construct the columns and values to put into a frame look-up table
        # table within sqlite. There will be one row per frame in the
        # image
        col_defs = []  # SQL column definitions
        col_data = []  # lists of column data

        # Frame number column
        col_defs.append('FrameNumber INTEGER PRIMARY KEY')
        col_data.append(list(range(1, self.number_of_frames + 1)))

        self._dim_ind_col_names = {}
        for i, t in enumerate(dim_indices.keys()):
            vr, vm_str, _, _, kw = get_entry(t)
            if kw == '':
                kw = f'UnknownDimensionIndex{i}'
            ind_col_name = kw + '_DimensionIndexValues'

            # Add column for dimension index
            col_defs.append(f'{ind_col_name} INTEGER NOT NULL')
            col_data.append(dim_indices[t])

            # Add column for dimension value
            # For this to be possible, must have a fixed VM
            # and a VR that we can map to a sqlite type
            # Otherwise, we just omit the data from the db
            if kw == 'ReferencedSegmentNumber':
                # Special case since this tag technically has VM 1-n
                vm = 1
            else:
                try:
                    vm = int(vm_str)
                except ValueError:
                    self._dim_ind_col_names[t] = (ind_col_name, None)
                    continue
            try:
                sql_type = _DCM_SQL_TYPE_MAP[vr]
            except KeyError:
                self._dim_ind_col_names[t] = (ind_col_name, None)
                continue

            if vm > 1:
                val_col_names = []
                for d in range(vm):
                    data = [el[d] for el in dim_values[t]]
                    col_name = f'{kw}_{d}'
                    col_defs.append(f'{col_name} {sql_type} NOT NULL')
                    col_data.append(data)
                    val_col_names.append(col_name)

                self._dim_ind_col_names[t] = (
                    ind_col_name,
                    tuple(val_col_names)
                )
            else:
                # Single column
                col_defs.append(f'{kw} {sql_type} NOT NULL')
                col_data.append(dim_values[t])
                self._dim_ind_col_names[t] = (ind_col_name, kw)

        for i, t in enumerate(extra_collection_pointers):
            vr, vm_str, _, _, kw = get_entry(t)

            if t == 0x0008_1155:
                # Special case for referenced sop instance uid to differentiate
                # from the derivation source sequence (those values are put
                # into a separate table)
                kw = 'ConversionSourceAttributesReferencedSOPInstanceUID'

            # Add column for dimension value
            # For this to be possible, must have a fixed VM
            # and a VR that we can map to a sqlite type
            # Otherwise, we just omit the data from the db
            vm = int(vm_str)
            sql_type = _DCM_SQL_TYPE_MAP[vr]

            if vm > 1:
                for d in range(vm):
                    data = [el[d] for el in extra_collection_values[t]]
                    col_name = f'{kw}_{d}'
                    col_defs.append(f'{col_name} {sql_type} NOT NULL')
                    col_data.append(data)
            else:
                # Single column
                col_defs.append(f'{kw} {sql_type} NOT NULL')
                col_data.append(extra_collection_values[t])

        self._create_frame_lut(col_defs, col_data)
        self._create_frame_references_lut(frame_references)

    def _get_frame_lut_col_type(
        self,
        table_name: str,
        column_name: str,
    ) -> str:
        """Get the SQL type of a column in the FrameLUT table.

        Parameters
        ----------
        table_name: str
            Name of a table in the database.
        column_name: str
            Name of a column, in the table specified by table_name, whose type
            is requested.

        Returns
        -------
        str:
            String representation of the SQL type used for this column.

        """
        query = (
            f"SELECT type FROM pragma_table_info('{table_name}') "
            f"WHERE name = '{column_name}'"
        )
        result = list(self._db_con.execute(query))
        if len(result) == 0:
            raise ValueError(
                f'No such column found in {table_name}: {column_name}'
            )
        return result[0][0]

    def _get_shared_frame_value(
        self,
        kw: str,
        vm: int = 1,
        filter: str | None = None,
        none_if_missing: bool = False
    ) -> Any:
        """Find the value of an attribute shared across frames.

        First checks whether the requested attribute is shared across all
        frames and raises an error if it is not.

        Parameters
        ----------
        kw: str
            Keyword of an attribute indexed in the LUT.
        vm: int
            Value multiplicity of the attribute.
        filter: str | None, optional
            SQL-syntax string of a filter to apply to frames.
        none_if_missing: bool
            Return ``None`` without raising an error if the attribute is not
            indexed.

        Returns
        -------
        Any:
            Value shared between all filtered frames.

        """
        if vm == 1:
            columns = [kw]
        else:
            columns = [f'{kw}_{n}' for n in range(vm)]

        for c in columns:
            # First check whether the column actually exists
            try:
                self._get_frame_lut_col_type('FrameLUT', c)
            except ValueError:
                if none_if_missing:
                    return None
                raise RuntimeError(
                    f'Requested attribute is not in the Frame LUT: {c}'
                )

        if filter is None:
            filter = ''

        all_columns = ','.join(columns)
        cur = self._db_con.execute(
            f'SELECT DISTINCT {all_columns} FROM FrameLUT {filter}'
        )
        vals = list(cur)
        if none_if_missing and len(vals) == 0:
            return None

        if len(vals) != 1:
            logger.info(f"Frames do not have a consistent {kw}.")
            raise RuntimeError(
                f'Frames do not have a consistent {kw}.'
            )
        if vm == 1:
            return vals[0][0]
        else:
            return vals[0]

    def _create_frame_lut(
        self,
        column_defs: list[str],
        column_data: list[list[Any]]
    ) -> None:
        """Create a SQL table containing frame information.

        Parameters
        ----------
        column_defs: list[str]
            String for each column containing SQL-syntax column definitions.
        column_data: list[list[Any]]
            Column data. Outer list contains columns, inner list contains
            values within that column.

        """
        # Build LUT from columns
        all_defs = ", ".join(column_defs)
        cmd = f'CREATE TABLE FrameLUT({all_defs})'
        placeholders = ', '.join(['?'] * len(column_data))
        with self._db_con:
            self._db_con.execute(cmd)
            self._db_con.executemany(
                f'INSERT INTO FrameLUT VALUES({placeholders})',
                zip(*column_data),
            )

    def _create_frame_references_lut(
        self,
        frame_references: list[tuple[int, str, int | None, str | None]],
    ) -> None:
        """Create a SQL table containing frame-level references.

        Parameters
        ----------
        frame_references: list[tuple[int, str, int | None, bool]]
            List of frame references. Each item is a tuple containing:

             * The (1-based) frame number of the frame
             * The SOPInstanceUID of the referenced image.
             * The (1-based) frame number of the referenced image if it is a
               mutiframe image, or None otherwise.
             * Optional str specifying whether spatial locations are preserved
               in the reference.

        """
        if len(frame_references) == 0:
            self._has_frame_references = False
            return

        self._has_frame_references = True
        defs = (
            'FrameNumber INTEGER NOT NULL, '
            'ReferencedSOPInstanceUID VARCHAR NOT NULL, '
            'ReferencedFrameNumber INTEGER, '
            'SpatialLocationsPreserved VARCHAR, '
            'FOREIGN KEY(ReferencedSOPInstanceUID) '
            'REFERENCES InstanceUIDs(SOPInstanceUID)'
        )
        cmd = f'CREATE TABLE FrameReferenceLUT({defs})'
        with self._db_con:
            self._db_con.execute(cmd)
            self._db_con.executemany(
                'INSERT INTO FrameReferenceLUT VALUES(?, ?, ?, ?)',
                frame_references,
            )

    def _get_ref_instance_uids(self) -> list[tuple[str, str, str]]:
        """List all instances referenced in the image.

        Returns
        -------
        List[Tuple[str, str, str]]
            List of all instances referenced in the image in the format
            (StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID).

        """
        instance_data = []

        def _include_sequence(seq):
            for ds in seq:
                if hasattr(ds, 'ReferencedSeriesSequence'):
                    for ref_series in ds.ReferencedSeriesSequence:

                        # Two different sequences are used here, depending on
                        # which particular top sequence level sequence we are
                        # in
                        if 'ReferencedSOPSequence' in ref_series:
                            instance_sequence = (
                                ref_series.ReferencedSOPSequence
                            )
                        elif 'ReferencedInstanceSequence' in ref_series:
                            instance_sequence = (
                                ref_series.ReferencedInstanceSequence
                            )
                        else:
                            # This is invalid according to the standard, but
                            # has been observed in some data
                            instance_sequence = []

                        for ref_ins in instance_sequence:
                            instance_data.append(
                                (
                                    ds.StudyInstanceUID,
                                    ref_series.SeriesInstanceUID,
                                    ref_ins.ReferencedSOPInstanceUID
                                )
                            )

        # Include the "main" referenced series sequence
        _include_sequence([self])
        for kw in [
            'StudiesContainingOtherReferencedInstancesSequence',
            'SourceImageEvidenceSequence'
        ]:
            if hasattr(self, kw):
                _include_sequence(getattr(self, kw))

        # There shouldn't be duplicates here, but there's no explicit rule
        # preventing it.
        # Since dictionary ordering is preserved, this trick deduplicates
        # the list without changing the order
        unique_instance_data = list(dict.fromkeys(instance_data))
        if len(unique_instance_data) != len(instance_data):
            counts = Counter(instance_data)
            duplicate_sop_uids = [
                f"'{key[2]}'" for key, value in counts.items() if value > 1
            ]
            display_str = ', '.join(duplicate_sop_uids)
            logger.warning(
                'Duplicate entries found in the ReferencedSeriesSequence. '
                f"SOP Instance UID: '{self.SOPInstanceUID}', "
                f'duplicated referenced SOP Instance UID items: {display_str}.'
            )

        return unique_instance_data

    def _check_indexing_with_source_frames(
        self,
        ignore_spatial_locations: bool,
        assert_missing_frames_are_empty: bool,
        source_sop_instance_uids: Sequence[str],
        source_frame_numbers: Sequence[int] | None = None,
    ) -> None:
        """Check if indexing by source frames is possible.

        Raise exceptions with useful messages otherwise.

        Parameters
        ----------
        ignore_spatial_locations: bool
            Whether to ignore the presence/value of the
            SpatialLocationsPreserved attribute in the references.
        assert_missing_frames_are_empty: bool
            Whether to allow frame numbers/instance UIDs that are not
            referenced and return blank frames for them.
        source_sop_instance_uids: Sequence[str]
            List of SOPInstanceUIDs. If source_frame_numbers is provided,
            should have length 1.
        source_frame_numbers: Sequence[int] | None
            List of referenced frame numbers.

        """
        # Checks that it is possible to index using source frames in this
        # dataset
        if self._is_tiled_full:
            raise RuntimeError(
                'Indexing via source frames is not possible when an '
                'image is stored using the DimensionOrganizationType '
                '"TILED_FULL".'
            )
        if not self._has_frame_references:
            raise RuntimeError(
                'Indexing via source frames is not possible because the '
                'image does not contain information about source frames.'
            )

        # Check that all frame numbers requested actually exist
        if not assert_missing_frames_are_empty:
            unique_uids = (
                self._get_unique_referenced_sop_instance_uids()
            )
            missing_uids = set(source_sop_instance_uids) - unique_uids
            if len(missing_uids) > 0:
                msg = (
                    f'SOP Instance UID(s) {list(missing_uids)} do not match '
                    'any referenced source instances. To return an array '
                    'of zeros in this situation, use the '
                    '"assert_missing_frames_are_empty" parameter.'
                )
                raise KeyError(msg)

            if source_frame_numbers is not None:
                max_frame_number = (
                    self._get_max_referenced_frame_number(
                        source_sop_instance_uids[0]
                    )
                )

                if max_frame_number is None:
                    raise RuntimeError(
                        "Image does not record referenced frame numbers "
                        "for the given instance."
                    )

                for f in source_frame_numbers:
                    if f > max_frame_number:
                        msg = (
                            f'Source frame number {f} is larger than any '
                            'referenced source frame, so highdicom cannot be '
                            'certain that it is valid. To return an array '
                            'of zeros in this situation, use the '
                            "'assert_missing_frames_are_empty' parameter."
                        )
                        raise ValueError(msg)

        if not ignore_spatial_locations:
            table_name = 'TemporaryFrameTable'
            column_defs = ['ReferencedSOPInstanceUID VARCHAR NOT NULL']
            join_cols = ['ReferencedSOPInstanceUID']

            if source_frame_numbers is None:
                column_data = [source_sop_instance_uids]
            else:
                column_defs.append('ReferencedFrameNumber INTEGER NOT NULL')
                join_cols.append('ReferencedSOPInstanceUID')
                column_data = [
                    [source_sop_instance_uids[0]] * len(source_frame_numbers),
                    source_frame_numbers,
                ]

            join_str = ' AND '.join(
                f'{table_name}.{c} = FrameReferenceLUT.{c}'
                for c in join_cols
            )

            temp_table = _SQLTableDefinition(
                table_name=table_name,
                column_defs=column_defs,
                column_data=zip(*column_data),
            )

            query = (
                'SELECT SpatialLocationsPreserved FROM FrameReferenceLUT '
                f'INNER JOIN {table_name} ON {join_str}'
            )

            with self._generate_temp_tables([temp_table]):
                locations_preserved = [
                    v[0] for v in self._db_con.execute(query)
                ]

            if any(v is not None and v != 'YES' for v in locations_preserved):
                raise RuntimeError(
                    'Indexing via source frames is not permissible since at '
                    'least one requested frame specifies that spatial '
                    'locations are not preserved in the course of deriving '
                    'the image from the source image. If you do not require '
                    'that spatial locations are preserved you may override  '
                    "wthis behavior ith the 'ignore_spatial_locations' "
                    'parameter.'
                )

            if any(v is None for v in locations_preserved):
                raise RuntimeError(
                    'Indexing via source frames is not permissible since at '
                    'least one requested frame does not specify that spatial '
                    'locations are preserved in the course of deriving the '
                    'image from the source image. If you are confident that '
                    'spatial locations are preserved, or do not require that '
                    'spatial locations are preserved, you may override this '
                    "behavior with the 'ignore_spatial_locations' parameter."
                )

    @property
    def dimension_index_pointers(self) -> list[BaseTag]:
        """List[pydicom.tag.BaseTag]:
            List of tags used as dimension indices.
        """
        return [BaseTag(t) for t in self._dim_ind_pointers]

    def _create_ref_instance_table(
        self,
        referenced_uids: list[tuple[str, str, str]],
    ) -> None:
        """Create a table of referenced instances.

        The resulting table (called InstanceUIDs) contains Study, Series and
        SOP instance UIDs for each instance referenced by the image.

        Parameters
        ----------
        referenced_uids: List[Tuple[str, str, str]]
            List of UIDs for each instance referenced in the image.
            Each tuple should be in the format
            (StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID).

        """
        with self._db_con:
            self._db_con.execute(
                "CREATE TABLE InstanceUIDs("
                "StudyInstanceUID VARCHAR NOT NULL, "
                "SeriesInstanceUID VARCHAR NOT NULL, "
                "SOPInstanceUID VARCHAR PRIMARY KEY"
                ")"
            )
            self._db_con.executemany(
                "INSERT INTO InstanceUIDs "
                "(StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID) "
                "VALUES(?, ?, ?)",
                referenced_uids,
            )

    def _do_columns_identify_unique_frames(
        self,
        columns: Sequence[tuple[str, str]],
        filter: str | None = None,
    ) -> bool:
        """Check if a list of columns uniquely identifies frames.

        For a given list of columns, check whether every combination of values
        for these column identifies a unique image frame. This is a
        pre-requisite for indexing frames using this list of columns.

        Parameters
        ----------
        columns: Sequence[tuple[str, str]]
            Columns specified by tuples of (table_name, column_name).
        filter: str
            A SQL-syntax filter to apply. If provided, determines whether the
            given columns are sufficient to identify frames within the filtered
            subset of frames only.

        Returns
        -------
        bool
            True if combination of columns is sufficient to identify unique
            frames.

        """
        cur = self._db_con.cursor()

        join_str = ''
        if any(t == 'FrameReferenceLUT' for (t, _) in columns):
            join_str = (
                'JOIN FrameReferenceLUT ON '
                'FrameLUT.FrameNumber = FrameReferenceLUT.FrameNumber'
            )

        if filter is not None and filter != '':
            total = cur.execute(
                f"SELECT COUNT(*) FROM FrameLUT {join_str} {filter}"
            ).fetchone()[0]
        else:
            total = self.number_of_frames
            filter = ''

        col_str = ", ".join([f'{t}.{c}' for (t, c) in columns])

        query = (
            "SELECT COUNT(*) FROM "
            f"(SELECT 1 FROM FrameLUT {join_str} {filter} GROUP BY {col_str})"
        )
        n_unique_combos = cur.execute(query).fetchone()[0]
        return n_unique_combos == total

    def are_dimension_indices_unique(
        self,
        dimension_index_pointers: Sequence[int | BaseTag | str],
    ) -> bool:
        """Check if a list of index pointers uniquely identifies frames.

        For a given list of dimension index pointers, check whether every
        combination of index values for these pointers identifies a unique
        image frame. This is a pre-requisite for indexing using this list of
        dimension index pointers.

        Parameters
        ----------
        Sequence[Union[int, pydicom.tag.BaseTag, str]]:
            Sequence of tags serving as dimension index pointers. If strings,
            the items are interpreted as keywords.

        Returns
        -------
        bool
            True if dimension indices are unique.

        """
        columns = []
        for ptr in dimension_index_pointers:
            if isinstance(ptr, str):
                t = tag_for_keyword(ptr)
                if t is None:
                    raise ValueError(
                        f"Keyword '{ptr}' is not a valid DICOM keyword."
                    )
                ptr = t
            columns.append(('FrameLUT', self._dim_ind_col_names[ptr][0]))
        return self._do_columns_identify_unique_frames(columns)

    def get_source_image_uids(self) -> list[tuple[UID, UID, UID]]:
        """Get UIDs of source image instances referenced in the image.

        Returns
        -------
        List[Tuple[highdicom.UID, highdicom.UID, highdicom.UID]]
            (Study Instance UID, Series Instance UID, SOP Instance UID) triplet
            for every image instance referenced in the image.

        """
        for ref_instance_uid in self._missing_reference_instances:
            logger.warning(
                f'SOP instances {ref_instance_uid} referenced in the source '
                'image sequence is not included in the Referenced Series '
                'Sequence, Source Image Evidence Sequence, or Studies '
                'Containing Other Referenced Instances Sequence. This is an '
                'error with the integrity of the object. This instance will '
                'be omitted from the returned list. '
            )
        cur = self._db_con.cursor()
        res = cur.execute(
            'SELECT StudyInstanceUID, SeriesInstanceUID, SOPInstanceUID '
            'FROM InstanceUIDs'
        )

        return [
            (UID(a), UID(b), UID(c)) for a, b, c in res.fetchall()
        ]

    def _get_unique_referenced_sop_instance_uids(self) -> set[str]:
        """Get set of unique Referenced SOP Instance UIDs.

        Returns
        -------
        Set[str]
            Set of unique Referenced SOP Instance UIDs.

        """
        cur = self._db_con.cursor()
        return {
            r[0] for r in
            cur.execute(
                'SELECT DISTINCT(SOPInstanceUID) from InstanceUIDs'
            )
        }

    def _get_max_referenced_frame_number(
        self,
        source_sop_instance_uid: str,
    ) -> int | None:
        """Get highest frame number of any referenced frame.

        Absent access to the referenced dataset itself, being less than this
        value is a sufficient condition for the existence of a frame number
        in the source image.

        Parameters
        ----------
        source_sop_instance_uid: str
            SOP instance UID of the referenced image for which the highest
            referenced frame number is requested.

        Returns
        -------
        int
            Highest frame number referenced in the image.

        """
        cur = self._db_con.cursor()
        return cur.execute(
            'SELECT MAX(ReferencedFrameNumber) FROM FrameReferenceLUT '
            f"WHERE ReferencedSOPInstanceUID='{source_sop_instance_uid}'"
        ).fetchone()[0]

    def is_indexable_as_total_pixel_matrix(self) -> bool:
        """Whether the image can be indexed as a total pixel matrix.

        Returns
        -------
        bool:
            True if the image may be indexed using row and column
            positions in the total pixel matrix. False otherwise.

        """
        row_pos_tag = tag_for_keyword('RowPositionInTotalImagePixelMatrix')
        col_pos_tag = tag_for_keyword('ColumnPositionInTotalImagePixelMatrix')
        return (
            row_pos_tag in self._dim_ind_col_names and
            col_pos_tag in self._dim_ind_col_names
        )

    def _get_unique_dim_index_values(
        self,
        dimension_index_pointers: Sequence[int],
    ) -> set[tuple[int, ...]]:
        """Get set of unique dimension index value combinations.

        Parameters
        ----------
        dimension_index_pointers: Sequence[int]
            List of dimension index pointers for which to find unique
            combinations of values.

        Returns
        -------
        Set[Tuple[int, ...]]:
            Set of unique dimension index value combinations for the given
            input dimension index pointers.

        """
        cols = [self._dim_ind_col_names[p][0] for p in dimension_index_pointers]
        cols_str = ', '.join(cols)
        cur = self._db_con.cursor()
        return {
            r for r in
            cur.execute(
                f'SELECT DISTINCT {cols_str} FROM FrameLUT'
            )
        }

    def _get_stacked_volume_geometry(
        self,
        rtol: float | None = None,
        atol: float | None = None,
        perpendicular_tol: float | None = None,
        allow_missing_positions: bool = False,
        allow_duplicate_positions: bool = True,
        filter: str | None = None,
        slice_start: int | None = None,
        slice_end: int | None = None,
        as_indices: bool = False,
    ) -> tuple[VolumeGeometry, list[tuple[int, int]]]:
        """Get geometry of a volume created by stacking frames.

        For this to succeed the image (or the filtered subset of its frames)
        must consist of a set of frames that are parallel and regularly spaced
        along their normal vectors within the frame-of-reference coordinate
        system.

        Parameters
        ----------
        rtol: float | None, optional
            Relative tolerance for determining spacing regularity. If slice
            spacings vary by less that this proportion of the average spacing,
            they are considered to be regular. If neither ``rtol`` or ``atol``
            are provided, a default relative tolerance of 0.01 is used.
        atol: float | None, optional
            Absolute tolerance for determining spacing regularity. If slice
            spacings vary by less that this value (in mm), they are considered
            to be regular. Incompatible with ``rtol``.
        perpendicular_tol: float | None, optional
            Tolerance used to determine whether slices are stacked
            perpendicular to their shared normal vector. The direction of
            stacking is considered perpendicular if the dot product of its unit
            vector with the slice normal is within ``perpendicular_tol`` of
            1.00. If ``None``, the default value of ``1e-3`` is used.
        allow_missing_positions: bool, optional
            Allow volume positions for which no frame exists in the image.
        allow_duplicate_positions: bool, optional
            Allow multiple slices to occupy the same position within the
            volume. If False, duplicated image positions will result in
            failure.
        filter: str | None, optional
            SQL-syntax string of a filter to apply before inferring the
            geometry.
        slice_start: int | none, optional
            zero-based index of the "volume position" of the first slice of the
            returned volume. the "volume position" refers to the position of
            slices after sorting spatially, and may correspond to any frame in
            the segmentation file, depending on its construction. may be
            negative, in which case standard python indexing behavior is
            followed (-1 corresponds to the last volume position, etc).
        slice_end: union[int, none], optional
            zero-based index of the "volume position" one beyond the last slice
            of the returned volume. the "volume position" refers to the
            position of slices after sorting spatially, and may correspond to
            any frame in the segmentation file, depending on its construction.
            may be negative, in which case standard python indexing behavior is
            followed (-1 corresponds to the last volume position, etc). if
            none, the last volume position is included as the last output
            slice.
        as_indices: bool, optional
            If true, interpret slice numbering parameters (``slice_start`` and
            ``slice_end``) as zero-based indices as opposed to the default
            one-based numbers used within dicom.

        Returns
        -------
        highdicom.VolumeGeometry:
            Resulting volume geometry created by stacking (filtered) frames.
        list[tuple[int, int]]:
            List of (1-based) frame numbers and the corresponding zero-based
            volume positions.

        """
        shared_image_orientation = self._get_shared_frame_value(
            'ImageOrientationPatient',
            vm=6,
            filter=filter,
        )
        shared_pixel_spacing = self._get_shared_frame_value(
            'PixelSpacing',
            vm=2,
            filter=filter,
        )
        slice_spacing_hint = self._get_shared_frame_value(
            'SpacingBetweenSlices',
            none_if_missing=True,
            filter=filter,
        )

        if filter is None:
            filter = ''

        query = f"""
            SELECT
                FrameNumber,
                ImagePositionPatient_0,
                ImagePositionPatient_1,
                ImagePositionPatient_2
            FROM FrameLUT {filter}
        """
        results = list(self._db_con.execute(query))

        image_positions = [r[1:] for r in results]
        frame_numbers = [r[0] for r in results]

        volume_spacing, volume_positions = get_volume_positions(
            image_positions=image_positions,
            image_orientation=shared_image_orientation,
            allow_missing_positions=allow_missing_positions,
            allow_duplicate_positions=allow_duplicate_positions,
            spacing_hint=slice_spacing_hint,
            rtol=rtol,
            atol=atol,
            perpendicular_tol=perpendicular_tol,
        )
        if volume_positions is None:
            raise RuntimeError(
                'Frame positions do not form a regularly-spaced '
                'volume.'
            )
        initial_number_of_slices = max(volume_positions) + 1

        slice_start, slice_end = self._standardize_slice_indices(
            slice_start=slice_start,
            slice_end=slice_end,
            as_indices=as_indices,
            n_vol_positions=initial_number_of_slices,
        )
        origin_slice_index = volume_positions.index(0)

        geometry = VolumeGeometry.from_attributes(
            image_position=image_positions[origin_slice_index],
            image_orientation=shared_image_orientation,
            rows=self.Rows,
            columns=self.Columns,
            pixel_spacing=shared_pixel_spacing,
            number_of_frames=initial_number_of_slices,
            spacing_between_slices=volume_spacing,
            coordinate_system=self._coordinate_system,
        )
        geometry = geometry[slice_start:slice_end]

        frame_positions = []

        # Filter to give volume positions within the requested range
        for f, vol_pos in zip(frame_numbers, volume_positions):
            if vol_pos >= slice_start and vol_pos < slice_end:
                frame_positions.append(
                    (
                        f,
                        vol_pos - slice_start,
                    )
                )

        return geometry, frame_positions

    def _prepare_volume_positions_table(
        self,
        rtol: float | None = None,
        atol: float | None = None,
        perpendicular_tol: float | None = None,
        allow_missing_positions: bool = False,
        filter: str | None = None,
        slice_start: int | None = None,
        slice_end: int | None = None,
        as_indices: bool = False,
    ) -> tuple[_SQLTableDefinition, VolumeGeometry]:
        """Get geometry of a volume created by stacking frames and prepare a
        SQL table mapping frame number to the resulting position in the volume
        stack.

        Parameters
        ----------
        rtol: float | None, optional
            Relative tolerance for determining spacing regularity. If slice
            spacings vary by less that this proportion of the average spacing,
            they are considered to be regular. If neither ``rtol`` or ``atol``
            are provided, a default relative tolerance of 0.01 is used.
        atol: float | None, optional
            Absolute tolerance for determining spacing regularity. If slice
            spacings vary by less that this value (in mm), they are considered
            to be regular. Incompatible with ``rtol``.
        perpendicular_tol: float | None, optional
            Tolerance used to determine whether slices are stacked
            perpendicular to their shared normal vector. The direction of
            stacking is considered perpendicular if the dot product of its unit
            vector with the slice normal is within ``perpendicular_tol`` of
            1.00. If ``None``, the default value of ``1e-3`` is used.
        allow_missing_positions: bool, optional
            Allow volume positions for which no frame exists in the image.
        filter: str | None, optional
            SQL-syntax string of a filter to apply before inferring the
            geometry.
        slice_start: int | none, optional
            zero-based index of the "volume position" of the first slice of the
            returned volume. the "volume position" refers to the position of
            slices after sorting spatially, and may correspond to any frame in
            the segmentation file, depending on its construction. may be
            negative, in which case standard python indexing behavior is
            followed (-1 corresponds to the last volume position, etc).
        slice_end: union[int, none], optional
            zero-based index of the "volume position" one beyond the last slice
            of the returned volume. the "volume position" refers to the
            position of slices after sorting spatially, and may correspond to
            any frame in the segmentation file, depending on its construction.
            may be negative, in which case standard python indexing behavior is
            followed (-1 corresponds to the last volume position, etc). if
            none, the last volume position is included as the last output
            slice.
        as_indices: bool, optional
            If true, interpret slice numbering parameters (``slice_start`` and
            ``slice_end``) as zero-based indices as opposed to the default
            one-based numbers used within dicom.

        Returns
        -------
        _SQLTableDefinition:
            Table definition that may be used to join with the main FrameLUT to
            provide the OutputFrameIndex corresponding to each FrameNumber such
            that the frames are stacked by geometry.
        highdicom.VolumeGeometry:
            Resulting volume geometry created by stacking (filtered) frames.

        """
        geometry, frame_positions = self._get_stacked_volume_geometry(
            rtol=rtol,
            atol=atol,
            perpendicular_tol=perpendicular_tol,
            allow_missing_positions=allow_missing_positions,
            filter=filter,
            slice_start=slice_start,
            slice_end=slice_end,
            as_indices=as_indices,
        )

        col_defs = [
            'FrameNumber INTEGER PRIMARY KEY',
            'OutputFrameIndex INTEGER NOT NULL',
        ]

        table_def = _SQLTableDefinition(
            table_name='TemporaryVolumePositionTable',
            column_defs=col_defs,
            column_data=frame_positions,
        )

        return table_def, geometry

    def get_volume_geometry(
        self,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        perpendicular_tol: float | None = None,
        allow_missing_positions: bool = False,
        allow_duplicate_positions: bool = True,
    ) -> VolumeGeometry | None:
        """Get geometry of the image in 3D space.

        This will succeed in two situations. Either the image is a consists of
        a set of frames that are stacked together to give a regularly-spaced 3D
        volume array (typical of CT, MRI, and PET) or the image is a tiled
        image consisting of a set of 2D tiles that are placed together in the
        same plane to form a total pixel matrix.

        A single frame image has a volume geometry if it provides any
        information about its position and orientation within a
        frame-of-reference coordinate system.

        Parameters
        ----------
        rtol: float | None, optional
            Relative tolerance for determining spacing regularity. If slice
            spacings vary by less that this proportion of the average spacing,
            they are considered to be regular. If neither ``rtol`` or ``atol``
            are provided, a default relative tolerance of 0.01 is used.
        atol: float | None, optional
            Absolute tolerance for determining spacing regularity. If slice
            spacings vary by less that this value (in mm), they are considered
            to be regular. Incompatible with ``rtol``.
        perpendicular_tol: float | None, optional
            Tolerance used to determine whether slices are stacked
            perpendicular to their shared normal vector. The direction of
            stacking is considered perpendicular if the dot product of its unit
            vector with the slice normal is within ``perpendicular_tol`` of
            1.00. If ``None``, the default value of ``1e-3`` is used.
        allow_missing_positions: bool, optional
            Allow volume positions for which no frame exists in the image.
        allow_duplicate_positions: bool, optional
            Allow multiple slices to occupy the same position within the
            volume. If False, duplicated image positions will result in
            failure.

        Returns
        -------
        highdicom.VolumeGeometry | None:
            Geometry of the volume if the image represents a regularly-spaced
            3D volume or tiled total pixel matrix. ``None`` otherwise.

        """
        try:
            return self._get_volume_geometry(
                atol=atol,
                rtol=rtol,
                perpendicular_tol=perpendicular_tol,
                allow_missing_positions=allow_missing_positions,
                allow_duplicate_positions=allow_duplicate_positions,
            )
        except RuntimeError as e:
            logger.info(
                "Image is not a volume due to the following error. Earlier "
                f"log messages may contain more information:\n {e}."
            )
            return None

    def _get_volume_geometry(
        self,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        perpendicular_tol: float | None = None,
        allow_missing_positions: bool = False,
        allow_duplicate_positions: bool = True,
    ) -> VolumeGeometry:
        """Get geometry of the image in 3D space.

        Parameters
        ----------
        rtol: float | None, optional
            Relative tolerance for determining spacing regularity. If slice
            spacings vary by less that this proportion of the average spacing,
            they are considered to be regular. If neither ``rtol`` or ``atol``
            are provided, a default relative tolerance of 0.01 is used.
        atol: float | None, optional
            Absolute tolerance for determining spacing regularity. If slice
            spacings vary by less that this value (in mm), they are considered
            to be regular. Incompatible with ``rtol``.
        perpendicular_tol: float | None, optional
            Tolerance used to determine whether slices are stacked
            perpendicular to their shared normal vector. The direction of
            stacking is considered perpendicular if the dot product of its unit
            vector with the slice normal is within ``perpendicular_tol`` of
            1.00. If ``None``, the default value of ``1e-3`` is used.
        allow_missing_positions: bool, optional
            Allow volume positions for which no frame exists in the image.
        allow_duplicate_positions: bool, optional
            Allow multiple slices to occupy the same position within the
            volume. If False, duplicated image positions will result in
            failure.

        Returns
        -------
        highdicom.VolumeGeometry:
            Geometry of the volume.

        """
        if self._coordinate_system is None:
            logger.info(
                "Image is not a volume because it has no FrameOfReferenceUID."
            )
            raise RuntimeError(
                "Image does not exist within a frame-of-reference "
                "coordinate system."
            )

        if is_multiframe_image(self):
            if (
                self.is_tiled and
                self._coordinate_system == CoordinateSystemNames.SLIDE
            ):
                pixel_spacing = self._get_shared_frame_value(
                    'PixelSpacing',
                    vm=2
                )
                slice_spacing = self._get_shared_frame_value(
                    'SpacingBetweenSlices',
                    none_if_missing=True,
                )
                if slice_spacing is None:
                    slice_spacing = 1.0

                origin_seq = self.TotalPixelMatrixOriginSequence[0]

                origin_position = [
                    origin_seq.XOffsetInSlideCoordinateSystem,
                    origin_seq.YOffsetInSlideCoordinateSystem,
                    origin_seq.get('ZOffsetInSlideCoordinateSystem', 0.0),
                ]
                shared_image_orientation = self.ImageOrientationSlide

                return VolumeGeometry.from_attributes(
                    image_position=origin_position,
                    image_orientation=shared_image_orientation,
                    rows=self.TotalPixelMatrixRows,
                    columns=self.TotalPixelMatrixColumns,
                    pixel_spacing=pixel_spacing,
                    number_of_frames=1,
                    spacing_between_slices=slice_spacing,
                    coordinate_system=self._coordinate_system,
                )

            if (self._coordinate_system == CoordinateSystemNames.PATIENT):
                geometry, _ = self._get_stacked_volume_geometry(
                    rtol=rtol,
                    atol=atol,
                    perpendicular_tol=perpendicular_tol,
                    allow_missing_positions=allow_missing_positions,
                    allow_duplicate_positions=allow_duplicate_positions,
                )
                return geometry
            else:
                logger.info(
                    "Image is not a volume because it exists in the slide "
                    "coordinate system but is not tiled."
                )
        else:
            # Single frame image, only supports patient coordinate system
            # currently
            if (
                self._coordinate_system is not None and
                self._coordinate_system == CoordinateSystemNames.PATIENT and
                'ImagePositionPatient' in self
            ):
                position = self.ImagePositionPatient
                orientation = self.ImageOrientationPatient

                return VolumeGeometry.from_attributes(
                    image_position=position,
                    image_orientation=orientation,
                    rows=self.Rows,
                    columns=self.Columns,
                    pixel_spacing=self.PixelSpacing,
                    number_of_frames=1,
                    spacing_between_slices=self.get(
                        'SpacingBetweenSlices',
                        1.0
                    ),
                    coordinate_system=self._coordinate_system,
                )
            else:
                logger.info(
                    "Image is not a volume because it does not contain image "
                    "position information."
                )

        raise RuntimeError(
            'Image does not represent a regularly-spaced volume.'
        )

    @contextmanager
    def _generate_temp_tables(
        self,
        table_defs: Sequence[_SQLTableDefinition],
    ) -> Generator[None, None, None]:
        """Context manager that handles multiple temporary table.

        The temporary tables are created with the specified information. Control
        flow then returns to code within the "with" block. After the "with"
        block has completed, the cleanup of the tables is automatically handled.

        Parameters
        ----------
        table_defs: Sequence[_SQLTableDefinition]
            Specifications of each table to create.

        Yields
        ------
        None:
            Yields control to the "with" block, with the temporary tables
            created.

        """
        for tdef in table_defs:
            # First check whether the table already exists and remove it if it
            # does. This shouldn't happen usually as the context manager should
            # ensure that the temporary tables are always cleared up. However
            # it does seem to happen when interactive REPLs such as ipython
            # handle errors within the context manager
            query = (
                "SELECT COUNT(*) FROM sqlite_master "
                f"WHERE type = 'table' AND name = '{tdef.table_name}'"
            )
            result = next(self._db_con.execute(query))[0]
            if result > 0:
                with self._db_con:
                    self._db_con.execute(f"DROP TABLE {tdef.table_name}")

            defs_str = ', '.join(tdef.column_defs)
            create_cmd = (f'CREATE TABLE {tdef.table_name}({defs_str})')
            placeholders = ', '.join(['?'] * len(tdef.column_defs))

            with self._db_con:
                self._db_con.execute(create_cmd)
                self._db_con.executemany(
                    f'INSERT INTO {tdef.table_name} VALUES({placeholders})',
                    tdef.column_data
                )

        # Return control flow to "with" block
        yield

        for tdef in table_defs:
            # Clean up the tables
            cmd = f'DROP TABLE {tdef.table_name}'
            with self._db_con:
                self._db_con.execute(cmd)

    @contextmanager
    def _generate_temp_view(
        self,
        view_name: str,
        select_statement: str,
    ) -> Generator[None, None, None]:
        """Create a database view that is cleaned up after exiting.

        Parameters
        ----------
        view_name: str
            The name of the view to be created.
        select_statement: str
            The SQL SELECT statement that defines the view.

        Yields
        ------
        None:
            Yields control to the "with" block, with the temporary tables
            created.

        """
        drop_cmd = f'DROP VIEW IF EXISTS {view_name}'
        create_cmd = f'CREATE VIEW {view_name} AS {select_statement}'
        with self._db_con:
            # Drop the view if it exists, this can happen if previous error was
            # handled
            self._db_con.execute(drop_cmd)
            self._db_con.execute(create_cmd)

        # Return control flow to "with" block
        yield

        # Clean up the view
        cmd = f'DROP VIEW {view_name}'
        with self._db_con:
            self._db_con.execute(cmd)

    def _get_pixels_by_frame(
        self,
        spatial_shape: int | tuple[int, int],
        indices_iterator: Iterator[
            tuple[
                int,
                tuple[slice | int, ...],
                tuple[slice | int, ...],
                tuple[int, ...],
            ]
        ],
        *,
        dtype: type | str | np.dtype = np.float64,
        channel_shape: tuple[int, ...] = (),
        apply_real_world_transform: bool | None = None,
        real_world_value_map_selector: int | str | Code | CodedConcept = 0,
        apply_modality_transform: bool | None = None,
        apply_voi_transform: bool | None = False,
        voi_transform_selector: int | str | VOILUTTransformation = 0,
        voi_output_range: tuple[float, float] = (0.0, 1.0),
        apply_presentation_lut: bool = True,
        apply_palette_color_lut: bool | None = None,
        remove_palette_color_values: Sequence[int] | None = None,
        palette_color_background_index: int = 0,
        apply_icc_profile: bool | None = None,
    ) -> np.ndarray:
        """Construct a pixel array given a sequence of frame numbers.

        The output array has 3 dimensions (frame, rows, columns), followed by 1
        for RGB color channels, if applicable, followed by one for each
        additional channel specified.

        Parameters
        ----------
        spatial_shape: Union[int, Tuple[int, int]]
            Spatial shape of the output array. If an integer, this is the
            number of frames in the output array and the number of rows and
            columns are taken to match those of each frame. If a tuple of
            integers, it contains the number of (rows, columns) in the output
            array and there is no frame dimension (this is the tiled case).
            Note in either case, the channel dimensions (if relevant) are
            omitted.
        indices_iterator: Iterator[Tuple[int, Tuple[Union[slice, int], ...], Tuple[Union[slice, int], ...], Tuple[int, ...]]]
            An iterable object that yields tuples of (frame_index,
            input_indexer, spatial_indexer, channel_indexer) that describes how
            to construct the desired output pixel array from the multiframe
            image's pixel array. 'frame_index' specifies the zero-based index
            of the input frame and 'input_indexer' is a tuple that may be used
            directly to index a region of that frame. 'spatial_indexer' is a
            tuple that may be used directly to index the output array to place
            a single frame's pixels into the output array (excluding the
            channel dimensions). The 'channel_indexer' indexes a channel of the
            output array into which the result should be placed. Note that in
            both cases the indexers access the frame, row and column dimensions
            of the relevant array, but not the channel dimension (if relevant).
        channel_shape: tuple[int, ...], optional
            Channel shape of the output array. The use of channels depends
            on image type, for example it may be segments in a segmentation,
            optical paths in a microscopy image, or B-values in an MRI.
        dtype: Union[type, str, numpy.dtype], optional
            Data type of the returned array.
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
        remove_palette_color_values: Sequence[int] | None, optional
            Remove values from the palette color LUT (if any) by altering the
            LUT so that these values map to the RGB value at position
            ``palette_color_background_index`` instead of their original value.
            This is intended to remove segments from a palette color labelmap
            segmentation.
        palette_color_background_index: int, optional
            The index (i.e. input) of the palette color LUT that corresponds to
            background. Relevant only if ``remove_palette_color_values`` is
            provided.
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
            Pixel array

        """  # noqa: E501
        shared_frame_transform = _CombinedPixelTransform(
            self,
            apply_real_world_transform=apply_real_world_transform,
            real_world_value_map_selector=real_world_value_map_selector,
            apply_modality_transform=apply_modality_transform,
            apply_voi_transform=apply_voi_transform,
            voi_transform_selector=voi_transform_selector,
            voi_output_range=voi_output_range,
            apply_presentation_lut=apply_presentation_lut,
            apply_palette_color_lut=apply_palette_color_lut,
            remove_palette_color_values=remove_palette_color_values,
            palette_color_background_index=palette_color_background_index,
            apply_icc_profile=apply_icc_profile,
            output_dtype=dtype,
        )

        # Initialize empty pixel array
        if isinstance(spatial_shape, tuple):
            initial_shape = spatial_shape
        else:
            initial_shape = (spatial_shape, self.Rows, self.Columns)
        color_frames = shared_frame_transform.color_output
        samples_shape = (3, ) if color_frames else ()

        full_output_shape = (
            *initial_shape,
            *samples_shape,
            *channel_shape,
        )

        out_array = np.zeros(
            full_output_shape,
            dtype=dtype
        )

        context_manager = (
            self._file_reader
            if self._file_reader is not None
            else nullcontext()
        )

        with context_manager:

            # loop through output frames
            for (
                frame_index,
                input_indexer,
                spatial_indexer,
                channel_indexer
            ) in indices_iterator:

                if shared_frame_transform.applies_to_all_frames:
                    frame_transform = shared_frame_transform
                else:
                    frame_transform = _CombinedPixelTransform(
                        self,
                        frame_index=frame_index,
                        apply_real_world_transform=apply_real_world_transform,
                        real_world_value_map_selector=real_world_value_map_selector,  # noqa: E501
                        apply_modality_transform=apply_modality_transform,
                        apply_voi_transform=apply_voi_transform,
                        voi_transform_selector=voi_transform_selector,
                        voi_output_range=voi_output_range,
                        apply_presentation_lut=apply_presentation_lut,
                        apply_palette_color_lut=apply_palette_color_lut,
                        apply_icc_profile=apply_icc_profile,
                        output_dtype=dtype,
                    )

                if color_frames:
                    # Include the sample dimension for color images
                    output_indexer = (
                        *spatial_indexer,
                        slice(None),
                        *channel_indexer
                    )
                else:
                    output_indexer = (*spatial_indexer, *channel_indexer)

                if self._pixel_array is None:
                    if self._file_reader is not None:
                        frame_bytes = self._file_reader.read_frame_raw(
                            frame_index
                        )
                    else:
                        frame_bytes = self.get_raw_frame(frame_index + 1)
                    frame = frame_transform(frame_bytes, frame_index)
                else:
                    if self.pixel_array.ndim == 2:
                        if frame_index == 0:
                            frame = self.pixel_array
                        else:
                            raise IndexError(
                                f'Index {frame_index} is out of bounds for '
                                'an image with a single frame.'
                            )
                    else:
                        frame = self.pixel_array[frame_index]
                    frame = frame_transform(frame, frame_index)

                out_array[output_indexer] = frame[input_indexer]

        return out_array

    def _normalize_dimension_queries(
        self,
        queries: dict[int | str, Any],
        use_indices: bool,
        multiple_values: bool,
        allow_missing_values: bool = False,
    ) -> dict[tuple[str, str], Any]:
        """Check and standardize queries used to specify dimensions.

        Parameters
        ----------
        queries: Dict[Union[int, str], Any]
            Dictionary defining a filter or index along a dimension. The keys
            define the dimensions used. They may be either the tags or keywords
            of attributes in the image's dimension index, or the special values
            'ReferencedSOPInstanceUID', 'ReferencedFrameNumber', and
            'SpatialLocationsPreserved'. The values of the dictionary give
            sequences of values of corresponding dimension that define each
            slice of the output array or a single value that is used to filter
            the frames. Note that multiple dimensions may be used, in which
            case a frame must match the values of all provided dimensions to be
            placed in the output array.
        use_indices: bool
            Whether indexing is done using (integer) dimension index values, as
            opposed to values themselves.
        multiple_values: bool
            Whether multiple values are expected for each dimension. If True,
            defines an index, if False, defines a filter.
        allow_missing_values: bool, optional
            Do not raise an error if some query values are not found in the
            dataset.

        Returns
        -------
        dict[tuple[str, str], Any]:
            Queries after validation, with keys of the form
            (TableName, ColumnName) from tables in the internal Sqlite
            database.

        """
        normalized_queries: dict[tuple[str, str], Any] = {}
        tag: BaseTag | None = None

        if len(queries) == 0:
            raise ValueError("Query definitions must not be empty.")

        if multiple_values:
            n_values = len(list(queries.values())[0])

        for p, value in queries.items():
            table_name = 'FrameLUT'  # default that may be overridden

            if isinstance(p, int):  # also covers BaseTag
                tag = BaseTag(p)

            elif isinstance(p, str):
                # Special cases
                if p == 'ReferencedSOPInstanceUID':
                    table_name = 'FrameReferenceLUT'
                    col_name = 'ReferencedSOPInstanceUID'
                    python_type = str
                elif p == 'ReferencedFrameNumber':
                    table_name = 'FrameReferenceLUT'
                    col_name = 'ReferencedFrameNumber'
                    python_type = int
                elif p == 'SpatialLocationsPreserved':
                    table_name = 'FrameReferenceLUT'
                    col_name = 'SpatialLocationsPreserved'
                    python_type = str
                elif p == 'ConversionSourceAttributesReferencedSOPInstanceUID':
                    table_name = 'FrameLUT'
                    col_name = (
                        'ConversionSourceAttributesReferencedSOPInstanceUID'
                    )
                    python_type = str
                else:
                    t = tag_for_keyword(p)

                    if t is None:
                        raise ValueError(
                            f'No attribute found with name {p}.'
                        )

                    tag = BaseTag(t)

            else:
                raise TypeError(
                    "Every item in 'stack_dimension_pointers' must be an "
                    'int, str, or pydicom.tag.BaseTag.'
                )

            if tag is None:
                if use_indices:
                    raise ValueError(
                        f'Cannot query by index value for column {p}.'
                    )
            else:
                vr, _, _, _, kw = get_entry(tag)
                if kw == '':
                    kw = '<unknown attribute>'

                try:
                    ind_col_name, val_col_name = self._dim_ind_col_names[tag]
                except KeyError as e:
                    msg = (
                        f'The tag {BaseTag(tag)} ({kw}) is not used as '
                        'a dimension index for this image.'
                    )
                    raise KeyError(msg) from e

                if use_indices:
                    col_name = ind_col_name
                    python_type = int
                else:
                    col_name = val_col_name
                    python_type = _DCM_PYTHON_TYPE_MAP[vr]
                    if col_name is None:
                        raise RuntimeError(
                            f'Cannot query attribute with tag {BaseTag(p)} '
                            'by value. Try querying by index value instead. '
                            'If you think this should be possible, please '
                            'report an issue to the highdicom maintainers.'
                        )
                    elif isinstance(col_name, tuple):
                        raise ValueError(
                            f'Cannot query attribute with tag {BaseTag(p)} '
                            'by value because it is a multi-valued attribute. '
                            'Try querying by index value instead. '
                        )

            allowed_values = {
                v[0] for v in self._db_con.execute(
                    f"SELECT DISTINCT({col_name}) FROM {table_name};"
                )
            }

            if multiple_values:
                if isinstance(value, np.ndarray):
                    if value.ndim != 1:
                        raise ValueError('Numpy array of invalid shape.')
                    value = value.tolist()
                else:
                    value = [
                        v.item() if isinstance(v, np.generic) else v
                        for v in value
                    ]

                if len(value) != n_values:
                    raise ValueError(
                        'Number of values along all dimensions must match.'
                    )
                for v in value:
                    if isinstance(v, np.generic):
                        # Change numpy to python type
                        v = v.item()
                    if not isinstance(v, python_type):
                        raise TypeError(
                            f'For dimension {p}, expected all values to be of '
                            f'type {python_type}.'
                        )

                if not allow_missing_values:
                    if not set(value) <= allowed_values:
                        raise ValueError(
                            f"One or more values for dimension {p} are not "
                            "present in the image."
                        )

            else:
                if isinstance(value, np.generic):
                    # Change numpy to python type
                    value = value.item()
                if not isinstance(value, python_type):
                    raise TypeError(
                        f'For dimension {p}, expected value to be of type '
                        f'{python_type}.'
                    )

                if not allow_missing_values:
                    if value not in allowed_values:
                        raise ValueError(
                            f"Value {value} for dimension {p} are not "
                            "present in the image."
                        )

            combined_name = (table_name, col_name)
            if combined_name in normalized_queries:
                raise ValueError('All dimensions must be unique.')
            normalized_queries[combined_name] = value

        return normalized_queries

    def _prepare_channel_tables(
        self,
        norm_channel_indices_list: list[dict[tuple[str, str], Any]],
        remap_channel_indices: Sequence[Sequence[int]] | None = None,
    ) -> tuple[list[str], list[str], list[_SQLTableDefinition]]:
        """Prepare query elements for a query involving output channels.

        This is common code shared between multiple query types that involve
        channels.

        Parameters
        ----------
        norm_channel_indices_list: list[dict[tuple[str, str], Any]]
            List of dictionaries defining the channel dimensions. The first
            item in the list corresponds to axis 3 of the output array, if any,
            the next to axis 4 and so so. Each dictionary has a format
            identical to that of ``stack_indices``, however the dimensions used
            must be distinct. Note that each item in the list may contain
            multiple items, provided that the number of items in each value
            matches within a single dictionary.
        remap_channel_indices: Sequence[Sequence[int]] | None, optional
            Use these values to remap the channel indices returned in the
            output iterator. The ith item applies to output channel i, and
            within that list index ``j`` is mapped to
            ``remap_channel_indices[i][j]``. Ignored if ``channel_indices`` is
            ``None``. If ``None``, or ``remap_channel_indices[i]`` is ``None``
            no mapping is performed for output channel ``i``.

        Returns
        -------
        list[str]:
            Channel selection strings for the query.
        list[str]:
            Channel join strings for the query.
        list[_SQLTableDefinition]:
            Temporary table definitions for the query.

        """
        selection_lines = []
        join_lines = []
        table_defs = []

        for i, channel_indices_dict in enumerate(
            norm_channel_indices_list
        ):
            channel_table_name = f'TemporaryChannelTable{i}'
            channel_column_defs = (
                [f'OutputChannelIndex{i} INTEGER UNIQUE NOT NULL'] +
                [
                    f'{c} {self._get_frame_lut_col_type(t, c)} NOT NULL'
                    for t, c in channel_indices_dict.keys()
                ]
            )

            selection_lines.append(
                f'{channel_table_name}.OutputChannelIndex{i}'
            )

            num_channels = len(list(channel_indices_dict.values())[0])
            if (
                remap_channel_indices is not None and
                remap_channel_indices[i] is not None
            ):
                rci = remap_channel_indices[i]
                if isinstance(rci, np.ndarray):
                    # Need to call tolist to ensure elements end up as standard
                    # python types
                    output_channel_indices: Iterable[int] = rci.tolist()
                else:
                    output_channel_indices = rci
            else:
                output_channel_indices = range(num_channels)

            channel_column_data = list(
                zip(
                    output_channel_indices,
                    *channel_indices_dict.values()
                )
            )

            table_defs.append(
                _SQLTableDefinition(
                    table_name=channel_table_name,
                    column_defs=channel_column_defs,
                    column_data=channel_column_data,
                )
            )

            channel_join_condition = ' AND '.join(
                f'{tab}.{col} = {channel_table_name}.{col}'
                for tab, col in channel_indices_dict.keys()
            )
            join_lines.append(
                f'INNER JOIN {channel_table_name} ON {channel_join_condition}'
            )

        return selection_lines, join_lines, table_defs

    def _prepare_filter_string(
        self,
        filters: dict[int | str, Any] | None = None,
        filters_use_indices: bool = False,
        allow_missing_values: bool = False,
    ) -> str:
        """Get a SQL-syntax filter string from filter definitions.

        Parameters
        ----------
        filters: Union[Dict[Union[int, str], Any], None], optional
            Filters to use to limit frames. Keys are the attributes used to
            define the filters, and values are the values that those attributes
            must match in order to pass the filter.
        filters_use_indices: bool, optional
            Whether the filters used dimension indices instead of the value
            itself.
        allow_missing_values: bool, optional
            Allow queries to include values that are not present in the dataset.
            Relevant parts of the output volume will be left blank.

        Returns
        -------
        str:
            SQL string implementing the requested filters.

        """
        if filters is not None:
            norm_filters = self._normalize_dimension_queries(
                filters,
                filters_use_indices,
                False,
                allow_missing_values=allow_missing_values,
            )

            filter_comparisons = []
            for (t, c), v in norm_filters.items():
                if isinstance(v, str):
                    v = f"'{v}'"
                filter_comparisons.append(f'{t}.{c} = {v}')

            filter_str = 'WHERE ' + ' AND '.join(filter_comparisons)

            return filter_str

        return ''

    @contextmanager
    def _iterate_indices_for_stack(
        self,
        stack_indices: dict[int | str, Sequence[Any]] | None = None,
        stack_dimension_use_indices: bool = False,
        stack_table_def: _SQLTableDefinition | None = None,
        channel_indices: list[dict[int | str, Sequence[Any]]] | None = None,
        channel_dimension_use_indices: bool = False,
        remap_channel_indices: Sequence[int] | None = None,
        filters: dict[int | str, Any] | None = None,
        filters_use_indices: bool = False,
        allow_missing_values: bool = False,
        allow_missing_combinations: bool = False,
    ) -> Generator[
            Iterator[
                tuple[
                    int,  # frame index
                    tuple[slice, slice],  # input indexer
                    tuple[int, slice, slice],  # output indexer
                    tuple[int, ...],  # channel indexer
                ]
            ],
            None,
            None,
        ]:
        """Get indices required to reconstruct pixels into a stack of frames.

        The frames will be stacked down dimension 0 of the returned array.
        There may optionally be a channel dimension at dimension 3.

        Parameters
        ----------
        stack_indices: Dict[Union[int, str], Sequence[Any]]
            Dictionary defining the stack dimension (axis 0 of the output
            array). The keys define the dimensions used. They may be either the
            tags or keywords of attributes in the image's dimension index, or
            the special values, 'ReferencedSOPInstanceUID',
            and 'ReferencedFrameNumber'. The values of the dictionary give
            sequences of values of corresponding dimension that define each
            slice of the output array. Note that multiple dimensions may be
            used, in which case a frame must match the values of all provided
            dimensions to be placed in the output array. Required unless
            stack_table_def is not None.
        stack_dimension_use_indices: bool, optional
            If True, the values in ``stack_indices`` are integer-valued
            dimension *index* values. If False the dimension values themselves
            are used, whose type depends on the choice of dimension.
        stack_table_def: _SQLTableDefinition, optional
            Use this pre-computed table for the definition of the stack axis.
            Allows incorporation of computed data (such as volume positions)
            into the definition of the stack axis. Must be a table containing
            an integer column OutputFrameIndex, and a second integer column
            FrameNumber, where the latter is used to join to the main LUT.
            Incompatible with stack_indices.
        channel_indices: Union[List[Dict[Union[int, str], Sequence[Any]], None]], optional
            List of dictionaries defining the channel dimensions. The first
            item in the list corresponds to axis 3 of the output array, if any,
            the next to axis 4 and so on. Each dictionary has a format
            identical to that of ``stack_indices``, however the dimensions used
            must be distinct. Note that each item in the list may contain
            multiple items, provided that the number of items in each value
            matches within a single dictionary.
        channel_dimension_use_indices: bool, optional
            As ``stack_dimension_use_indices`` but for the channel axis.
        remap_channel_indices: Union[Sequence[Union[Sequence[int], None], None], optional
            Use these values to remap the channel indices returned in the
            output iterator. The ith item applies to output channel i, and
            within that list index ``j`` is mapped to
            ``remap_channel_indices[i][j]``. Ignored if ``channel_indices`` is
            ``None``. If ``None``, or ``remap_channel_indices[i]`` is ``None``
            no mapping is performed for output channel ``i``.
        filters: Union[Dict[Union[int, str], Any], None], optional
            Additional filters to use to limit frames. Definition is similar to
            ``stack_indices`` except that the dictionary's values are single
            values rather than lists.
        filters_use_indices: bool, optional
            As ``stack_dimension_use_indices`` but for the filters.
        allow_missing_values: bool, optional
            Allow queries to include values that are not present in the dataset.
            Relevant parts of the output volume will be left blank.
        allow_missing_combinations: bool, optional
            Allow queries to contain combinations of values along multiple
            dimensions that are not found in the dataset and place blank frames
            into the output at these locations. Ignored if
            `allow_missing_values` is True.

        Yields
        ------
        Iterator[ Tuple[int, Tuple[slice, slice], Tuple[int, slice, slice], Tuple[int, ...]]]:
            Indices required to construct the requested mask. Each triplet
            denotes the (frame_index, input indexer, spatial indexer, channel
            indexer) representing a list of "instructions" to create the
            requested output array by copying frames from the image dataset and
            inserting them into the output array.

        """  # noqa: E501
        if allow_missing_values:
            allow_missing_combinations = True

        all_columns = []
        norm_stack_indices: dict[tuple[str, str], Any] | None = None
        if stack_indices is not None:
            norm_stack_indices = self._normalize_dimension_queries(
                stack_indices,
                stack_dimension_use_indices,
                True,
                allow_missing_values=allow_missing_values,
            )
            all_columns.extend(list(norm_stack_indices.keys()))
        elif stack_table_def is None:
            raise TypeError(
                "Either 'stack_indices' or 'stack_table_def' must "
                "be provided."
            )

        if channel_indices is not None:
            norm_channel_indices_list = [
                self._normalize_dimension_queries(
                    indices_dict,
                    channel_dimension_use_indices,
                    True,
                    allow_missing_values=allow_missing_values,
                ) for indices_dict in channel_indices
            ]
            for indices_dict in norm_channel_indices_list:
                all_columns.extend(list(indices_dict.keys()))
        else:
            norm_channel_indices_list = []

        all_dimensions = [
            c.replace('_DimensionIndexValues', '')
            for (_, c) in all_columns
        ]
        if len(set(all_dimensions)) != len(all_dimensions):
            raise ValueError(
                'Dimensions used for stack, channel, and filter must all be '
                'distinct.'
            )

        # Some queries will additionally require a join onto the
        # FrameReferenceLUT table
        require_frame_refs = any(
            t == 'FrameReferenceLUT' for (t, _) in all_columns
        )

        frame_ref_join_line = ''
        if require_frame_refs:
            frame_ref_join_line = (
                'INNER JOIN FrameReferenceLUT ON '
                'FrameReferenceLUT.FrameNumber = FrameLUT.FrameNumber'
            )

        filter_str = self._prepare_filter_string(
            filters=filters,
            filters_use_indices=filters_use_indices,
            allow_missing_values=allow_missing_values,
        )

        if stack_table_def is None:
            # Due to earlier logic
            norm_stack_indices = cast(
                dict[tuple[str, str], Any],
                norm_stack_indices
            )

            # Create temporary table of desired dimension indices
            stack_table_name = 'TemporaryStackTable'

            stack_column_defs = (
                ['OutputFrameIndex INTEGER UNIQUE NOT NULL'] +
                [
                    f'{c} {self._get_frame_lut_col_type(t, c)} NOT NULL'
                    for (t, c) in norm_stack_indices.keys()
                ]
            )
            stack_column_data = list(
                (i, *row)
                for i, row in enumerate(zip(*norm_stack_indices.values()))
            )

            stack_join_str = ' AND '.join(
                f'{stack_table_name}.{col} = {tab}.{col}'
                for tab, col in norm_stack_indices.keys()
            )

            stack_table_def = _SQLTableDefinition(
                table_name=stack_table_name,
                column_defs=stack_column_defs,
                column_data=stack_column_data,
            )
        else:
            stack_join_str = (
                f'{stack_table_def.table_name}.FrameNumber = '
                'FrameLUT.FrameNumber'
            )

        selection_lines = [
            # frame index of the output array
            f'{stack_table_def.table_name}.OutputFrameIndex',
            # frame *index* of the file
            'FrameLUT.FrameNumber - 1',
        ]

        (
            channel_selection_lines,
            channel_join_lines,
            channel_table_defs,
        ) = self._prepare_channel_tables(
            norm_channel_indices_list,
            remap_channel_indices,
        )

        selection_str = ', '.join(selection_lines + channel_selection_lines)

        # Construct the query. The ORDER BY is not logically necessary but
        # seems to improve performance of the downstream numpy operations,
        # presumably as it is more cache efficient
        select_stmt = (
            f'SELECT {selection_str} '
            f'FROM FrameLUT '
            f'{frame_ref_join_line} '
            f'INNER JOIN {stack_table_def.table_name} ON {stack_join_str} '
            f'{" ".join(channel_join_lines)} '
            f'{filter_str} '
            f'ORDER BY {stack_table_def.table_name}.OutputFrameIndex'
        )

        view_name = "SelectionView"

        with self._generate_temp_tables([stack_table_def] + channel_table_defs):
            with self._generate_temp_view(view_name, select_stmt):

                # Find max number of input frames per output frame/channel
                output_columns = [
                    'OutputFrameIndex',
                    *(c.split('.')[1] for c in channel_selection_lines)
                ]
                counting_query = (
                    f'SELECT MAX(GRP_SIZE) FROM( '
                    f'SELECT COUNT(*) AS GRP_SIZE FROM {view_name} '
                    f'GROUP BY {", ".join(output_columns)} )'
                )
                max_ip_frames = next(self._db_con.execute(counting_query))[0]

                # If output frames are not distinct, we have not identified a
                # single input frame for each output frame
                if max_ip_frames is not None and max_ip_frames > 1:
                    raise RuntimeError(
                        'The chosen dimensions do not uniquely identify frames '
                        'of the image. You may need to provide further '
                        'dimensions or a filter to disambiguate.'
                    )

                if not allow_missing_combinations:
                    # Use a query to find the number of input frames
                    counting_query = f'SELECT COUNT(*) FROM {view_name}'
                    total_rows = next(self._db_con.execute(counting_query))[0]

                    # Calculate the number of output frames
                    number_of_output_frames = len(stack_table_def.column_data)
                    for tdef in channel_table_defs:
                        number_of_output_frames *= len(tdef.column_data)

                    # If these two numbers are not the same, there are missing
                    # frames
                    if total_rows != number_of_output_frames:
                        raise RuntimeError(
                            'The requested set of frames includes frames that '
                            'are missing from the image. You may need to allow '
                            'missing combinations or add additional filters.'
                        )

                query = f'SELECT * FROM {view_name}'

                yield (
                    (
                        fi,
                        (slice(None), slice(None)),
                        (fo, slice(None), slice(None)),
                        tuple(channel),
                    )
                    for (fo, fi, *channel) in self._db_con.execute(query)
                )

    @staticmethod
    def _standardize_slice_indices(
        slice_start: int | None,
        slice_end: int | None,
        n_vol_positions: int,
        as_indices: bool = False,
    ) -> tuple[int, int]:
        """Standardize format of slice indices as given by the user.

        This includes interpretation of None values, and negatives.

        Parameters
        ----------
        slice_start: Optional[int]
            First slice.
        slice_end: Optional[int]
            One beyond last slice.
        n_vol_positions: int
            Total number of volume positions in this volume.
        as_indices: bool
            Interpret start and end parameters as zero-based indices (if True)
            or one-based numbers (if False).

        Returns
        -------
        slice_start: int
            First row as non-negative zero-based index.
        slice_end: int
            One beyond last slice First as non-negative zero-based index.

        """
        # Standardize on zero-based slice indices
        original_slice_end = slice_end
        if not as_indices:
            if slice_start is not None:
                if slice_start == 0:
                    raise ValueError(
                        "Value of 'slice_start' cannot be 0. Did you mean to "
                        "pass 'as_indices=True'?"
                    )
                elif slice_start > 0:
                    slice_start = slice_start - 1

            if slice_end is not None:
                if slice_start == 0:
                    raise ValueError()
                elif slice_end > 0:
                    slice_end = slice_end - 1

        if slice_start is None:
            slice_start = 0
        if slice_start < 0:
            slice_start = n_vol_positions + slice_start

        if slice_end is None:
            slice_end = n_vol_positions
        elif slice_end > n_vol_positions:
            raise IndexError(
                f"Value of {original_slice_end} is not valid for image with "
                f"{n_vol_positions} volume positions."
            )
        elif slice_end < 0:
            if slice_end < (- n_vol_positions):
                raise IndexError(
                    f"Value of {original_slice_end} is not valid for image "
                    f"with {n_vol_positions} volume positions."
                )
            slice_end = n_vol_positions + slice_end

        number_of_slices = cast(int, slice_end) - slice_start

        if number_of_slices < 1:
            raise ValueError(
                "The combination of 'slice_start' and 'slice_end' gives an "
                "empty volume."
            )

        return slice_start, slice_end

    @staticmethod
    def _standardize_row_column_indices(
        row_start: int | None,
        row_end: int | None,
        column_start: int | None,
        column_end: int | None,
        rows: int,
        columns: int,
        as_indices: bool = False,
        outputs_as_indices: bool = False,
    ) -> tuple[int, int, int, int]:
        """Standardize format of row/column indices as given by user.

        This includes interpretation of None values, and negatives.

        Parameters
        ----------
        row_start: Optional[int]
            First row.
        row_end: Optional[int]
            One beyond last row.
        column_start: Optional[int]
            First column.
        column_end: Optional[int]
            One beyond last column.
        rows: int
            Number of rows in image.
        columns: int
            Number of columns in image.
        as_indices: bool
            Interpret start and end parameters as zero-based indices (if True)
            or one-based numbers (if False).
        outputs_as_indices: bool
            Return start and end outputs as zero-based indices (if True) or
            one-based numbers (if False).

        Returns
        -------
        row_start: int
            First row as non-negative integer.
        row_end: int
            One beyond last row as non-negative integer.
        column_start: Optional[int]
            First column as non-negative integer.
        column_end: Optional[int]
            One beyond last column as non-negative integer.

        """
        # Store the passed values for use in error messages
        original_row_start = row_start
        original_row_end = row_end
        original_column_start = column_start
        original_column_end = column_end

        # Standardize on 1 based indices to use internally
        if as_indices:
            if row_start is not None and row_start >= 0:
                row_start = row_start + 1
            if row_end is not None and row_end >= 0:
                row_end = row_end + 1
            if column_start is not None and column_start >= 0:
                column_start = column_start + 1
            if column_end is not None and column_end >= 0:
                column_end = column_end + 1

        if row_start is None:
            row_start = 1
        if row_end is None:
            row_end = rows + 1
        if column_start is None:
            column_start = 1
        if column_end is None:
            column_end = columns + 1

        if column_start == 0 or row_start == 0:
            raise ValueError(
                'Arguments "row_start" and "column_start" may not be 0. '
                "Perhaps you meant to pass 'as_indices=True'?"
            )

        if row_start > rows:
            raise ValueError(
                f'Value of {original_row_start} for "row_start" is out '
                f'of range for image with {rows} '
                'rows in the total pixel matrix.'
            )
        elif row_start < 0:
            row_start = rows + row_start + 1
        if row_end > rows + 1:
            raise ValueError(
                f'Value of {original_row_end} for "row_end" is out '
                f'of range for image with {rows} '
                'rows in the total pixel matrix.'
            )
        elif row_end < 0:
            row_end = rows + row_end + 1

        if column_start > columns:
            raise ValueError(
                f'Value of {original_column_start} for "column_start" is out '
                f'of range for image with {columns} '
                'columns in the total pixel matrix.'
            )
        elif column_start < 0:
            column_start = columns + column_start + 1
        if column_end > columns + 1:
            raise ValueError(
                f'Value of {original_column_end} for "column_end" is out '
                f'of range for image with {columns} '
                'columns in the total pixel matrix.'
            )
        elif column_end < 0:
            column_end = columns + column_end + 1

        if outputs_as_indices:
            return (
                row_start - 1,
                row_end - 1,
                column_start - 1,
                column_end - 1
            )
        else:
            return row_start, row_end, column_start, column_end

    @contextmanager
    def _iterate_indices_for_tiled_region(
        self,
        row_start: int | None = None,
        row_end: int | None = None,
        column_start: int | None = None,
        column_end: int | None = None,
        as_indices: bool = False,
        channel_indices: list[dict[int | str, Sequence[Any]]] | None = None,
        channel_dimension_use_indices: bool = False,
        remap_channel_indices: Sequence[int] | None = None,
        filters: dict[int | str, Any] | None = None,
        filters_use_indices: bool = False,
        allow_missing_values: bool = False,
        allow_missing_combinations: bool = False,
    ) -> Generator[
            tuple[
                Iterator[
                    tuple[
                        int,
                        tuple[slice, slice],
                        tuple[slice, slice],
                        tuple[int, ...]
                    ]
                ],
                tuple[int, int],
            ],
            None,
            None,
        ]:
        """Iterate over segmentation frame indices for a given region of the
        image's total pixel matrix.

        This is intended for the case of an image that is stored as a tiled
        representation of total pixel matrix.

        This yields an iterator to the underlying database result that iterates
        over information on the steps required to construct the requested
        image from the stored frame.

        This method is intended to be used as a context manager that yields the
        requested iterator. The iterator is only valid while the context
        manager is active.

        Parameters
        ----------
        row_start: int, optional
            1-based row number in the total pixel matrix of the first row to
            include in the output array. Alternatively a zero-based row index
            if ``as_indices`` is True. May be negative, in which case the last
            row is considered index -1. If ``None``, the first row of the
            output is the first row of the total pixel matrix (regardless of
            the value of ``as_indices``).
        row_end: Union[int, None], optional
            1-based row index in the total pixel matrix of the first row beyond
            the last row to include in the output array. A ``row_end`` value of
            ``n`` will include rows ``n - 1`` and below, similar to standard
            Python indexing. If ``None``, rows up until the final row of the
            total pixel matrix are included. May be negative, in which case the
            last row is considered index -1.
        column_start: int, optional
            1-based column number in the total pixel matrix of the first column
            to include in the output array. Alternatively a zero-based column
            index if ``as_indices`` is True.May be negative, in which case the
            last column is considered index -1.
        column_end: Union[int, None], optional
            1-based column index in the total pixel matrix of the first column
            beyond the last column to include in the output array. A
            ``column_end`` value of ``n`` will include columns ``n - 1`` and
            below, similar to standard Python indexing. If ``None``, columns up
            until the final column of the total pixel matrix are included. May
            be negative, in which case the last column is considered index -1.
        as_indices: bool, optional
            If True, interpret all row/column numbering parameters
            (``row_start``, ``row_end``, ``column_start``, and ``column_end``)
            as zero-based indices as opposed to the default one-based numbers
            used within DICOM.
        channel_indices: Union[List[Dict[Union[int, str], Sequence[Any]], None]], optional
            List of dictionaries defining the channel dimensions. Within each
            dictionary, The keys define the dimensions used. They may be either
            the tags or keywords of attributes in the image's dimension index,
            or the special values 'ReferencedSOPInstanceUID',
            and 'ReferencedFrameNumber'. The values of the dictionary give
            sequences of values of corresponding dimension that define each
            slice of the output array. Note that multiple dimensions may be
            used, in which case a frame must match the values of all provided
            dimensions to be placed in the output array.The first item in the
            list corresponds to axis 3 of the output array, if any, the next to
            axis 4 and so so. Note that each item in the list may contain
            multiple items, provided that the number of items in each value
            matches within a single dictionary.
        channel_dimension_use_indices: bool, optional
            As ``stack_dimension_use_indices`` but for the channel axis.
        remap_channel_indices: Union[Sequence[int], None], optional
            Use these values to remap the channel indices returned in the
            output iterator. The ith item applies to output channel i, and
            within that list index ``j`` is mapped to
            ``remap_channel_indices[i][j]``. Ignored if ``channel_indices`` is
            ``None``. If ``None``, or ``remap_channel_indices[i]`` is ``None``
            no mapping is performed for output channel ``i``.
        filters: Union[Dict[Union[int, str], Any], None], optional
            Additional filters to use to limit frames. Definition is similar to
            ``stack_indices`` except that the dictionary's values are single
            values rather than lists.
        filters_use_indices: bool, optional
            As ``stack_dimension_use_indices`` but for the filters.
        allow_missing_values: bool, optional
            Allow queries to include values that are not present in the dataset.
            Relevant parts of the output volume will be left blank.
        allow_missing_combinations: bool, optional
            Allow queries to contain combinations of values along multiple
            dimensions that are not found in the dataset and place blank frames
            into the output at these locations. Ignored if
            `allow_missing_values` is True.

        Yields
        ------
        Iterator[Tuple[int, Tuple[slice, slice], Tuple[slice, slice], Tuple[int, ...]]]:
            Indices required to construct the requested mask. Each triplet
            denotes the (frame_index, input indexer, spatial indexer, channel
            indexer) representing a list of "instructions" to create the
            requested output array by copying frames from the image dataset and
            inserting them into the output array.
        tuple[int, int]:
            Output shape.

        """  # noqa: E501
        if allow_missing_values:
            allow_missing_combinations = True

        all_columns = [
            ('FrameLUT', 'RowPositionInTotalImagePixelMatrix'),
            ('FrameLUT', 'ColumnPositionInTotalImagePixelMatrix'),
        ]
        if channel_indices is not None:
            norm_channel_indices_list = [
                self._normalize_dimension_queries(
                    indices_dict,
                    channel_dimension_use_indices,
                    True,
                    allow_missing_values=allow_missing_values,
                ) for indices_dict in channel_indices
            ]
            for indices_dict in norm_channel_indices_list:
                all_columns.extend(list(indices_dict.keys()))
        else:
            norm_channel_indices_list = []

        filter_str = self._prepare_filter_string(
            filters=filters,
            filters_use_indices=filters_use_indices,
            allow_missing_values=allow_missing_values,
        )

        all_dimensions = [
            c.replace('_DimensionIndexValues', '')
            for (_, c) in all_columns
        ]
        if len(set(all_dimensions)) != len(all_dimensions):
            raise ValueError(
                'Dimensions used for tile position, channel, and filter '
                'must all be distinct.'
            )

        (
            row_start, row_end, column_start, column_end,
        ) = self._standardize_row_column_indices(
            row_start,
            row_end,
            column_start,
            column_end,
            rows=self.TotalPixelMatrixRows,
            columns=self.TotalPixelMatrixColumns,
            as_indices=as_indices,
            outputs_as_indices=False,
        )

        output_shape = (
            row_end - row_start,
            column_end - column_start,
        )

        th, tw = self.Rows, self.Columns

        oh = row_end - row_start
        ow = column_end - column_start

        row_offset_start = row_start - th + 1
        column_offset_start = column_start - tw + 1

        selection_lines = [
            'FrameLUT.RowPositionInTotalImagePixelMatrix',
            'FrameLUT.ColumnPositionInTotalImagePixelMatrix',
            'FrameLUT.FrameNumber - 1',
        ]

        (
            channel_selection_lines,
            channel_join_lines,
            channel_table_defs,
        ) = self._prepare_channel_tables(
            norm_channel_indices_list,
            remap_channel_indices,
        )

        selection_str = ', '.join(selection_lines + channel_selection_lines)

        # Construct the query The ORDER BY is not logically necessary
        # but seems to improve performance of the downstream numpy
        # operations, presumably as it is more cache efficient
        # Create temporary table of channel indices
        select_stmt = (
            f'SELECT {selection_str} '
            'FROM FrameLUT '
            f'{" ".join(channel_join_lines)} '
            'WHERE ('
            'FrameLUT.RowPositionInTotalImagePixelMatrix >= '
            f'    {row_offset_start} '
            f'AND FrameLUT.RowPositionInTotalImagePixelMatrix < {row_end} '
            ' AND FrameLUT.ColumnPositionInTotalImagePixelMatrix >= '
            f'    {column_offset_start} '
            'AND FrameLUT.ColumnPositionInTotalImagePixelMatrix < '
            f'{column_end} {filter_str.replace("WHERE", "AND")} '
            ') '
            'ORDER BY '
            '     FrameLUT.RowPositionInTotalImagePixelMatrix,'
            '     FrameLUT.ColumnPositionInTotalImagePixelMatrix'
        )

        view_name = 'SelectionView'

        with self._generate_temp_tables(channel_table_defs):
            with self._generate_temp_view(view_name, select_stmt):

                # Find max number of input frames per output frame/channel
                output_columns = [
                    'RowPositionInTotalImagePixelMatrix',
                    'ColumnPositionInTotalImagePixelMatrix',
                    *(c.split('.')[1] for c in channel_selection_lines)
                ]
                counting_query = (
                    f'SELECT MAX(GRP_SIZE) FROM( '
                    f'SELECT COUNT(*) AS GRP_SIZE FROM {view_name} '
                    f'GROUP BY {", ".join(output_columns)} )'
                )
                max_ip_frames = next(self._db_con.execute(counting_query))[0]

                # If output frames are not distinct, we have not identified a
                # single input frame for each output frame
                if max_ip_frames is not None and max_ip_frames > 1:
                    raise RuntimeError(
                        'The chosen dimensions do not uniquely identify frames '
                        'of the image. You may need to provide further '
                        'dimensions or a filter to disambiguate.'
                    )

                if (
                    not allow_missing_combinations and
                    self.get('DimensionOrganizationType', '') != "TILED_FULL"
                ):
                    counting_query = f'SELECT COUNT(*) FROM {view_name}'

                    # Calculate the number of output frames
                    v_frames = (
                        ((row_end - 2) // th) - ((row_start - 1) // th) +
                        1
                    )
                    h_frames = (
                        ((column_end - 2) // tw) - ((column_start - 1) // tw) +
                        1
                    )
                    number_of_output_frames = v_frames * h_frames
                    for tdef in channel_table_defs:
                        number_of_output_frames *= len(tdef.column_data)

                    # Use a query to find the number of input frames
                    found_number = next(self._db_con.execute(counting_query))[0]

                    # If these two numbers are not the same, there are missing
                    # frames
                    if found_number != number_of_output_frames:
                        raise RuntimeError(
                            'The requested set of frames includes frames that '
                            'are missing from the image. You may need to allow '
                            'missing frames or add additional filters.'
                        )

                query = f'SELECT * FROM {view_name}'

                yield (
                    (
                        fi,
                        (
                            slice(
                                max(row_start - rp, 0),
                                min(row_end - rp, th)
                            ),
                            slice(
                                max(column_start - cp, 0),
                                min(column_end - cp, tw)
                            ),
                        ),
                        (
                            slice(
                                max(rp - row_start, 0),
                                min(rp + th - row_start, oh)
                            ),
                            slice(
                                max(cp - column_start, 0),
                                min(cp + tw - column_start, ow)
                            ),
                        ),
                        tuple(channel),
                    )
                    for (rp, cp, fi, *channel) in self._db_con.execute(query)
                ), output_shape

    def _find_match_indices(
        self,
        geometry: Volume | VolumeGeometry,
        atol: float | None,
        rtol: float | None,
        perpendicular_tol: float | None,
        match_spacing_tol: float,
        match_position_tol: float,
        match_parallel_tol: float,
    ) -> tuple[
        int | None,
        int | None,
        int | None,
        int | None,
        int | None,
        int | None,
    ]:
        """Compute indices of the image's volume to match another geometry.

        Returns the indices of the image's volume geometry needed to create
        the given geometry from this image. If the given geometry extend outside
        the image's geometry along a given dimension, no padding is performed
        and the first/last index is returned as appropriate.

        Parameters
        ----------
        geometry: highdicom.Volume | highdicom.VolumeGeometry
            Geometry to match.
        rtol: float | None, optional
            Relative tolerance for determining spacing regularity. If slice
            spacings vary by less that this proportion of the average spacing,
            they are considered to be regular. If neither ``rtol`` or ``atol``
            are provided, a default relative tolerance of 0.01 is used.
        atol: float | None, optional
            Absolute tolerance for determining spacing regularity. If slice
            spacings vary by less that this value (in mm), they are considered
            to be regular. Incompatible with ``rtol``.
        perpendicular_tol: float | None, optional
            Tolerance used to determine whether slices are stacked
            perpendicular to their shared normal vector. The direction of
            stacking is considered perpendicular if the dot product of its unit
            vector with the slice normal is within ``perpendicular_tol`` of
            1.00. If ``None``, the default value of ``1e-3`` is used.
        match_spacing_tol: float, optional
            Relative tolerance on the ratio of voxel spacings between the two
            geometries along each axis, used when determining whether the image
            geometry can be manipulated via padding, cropping, flipping, and
            transposition to give the requested geometry. The ratio must be
            within ``match_spacing_tol * n`` of the nearest integer ``n``. See
            :meth:`highdicom.Volume.match_geometry`.
        match_position_tol: float, optional
            Tolerance on the translation between the two geometries along each
            axis, expressed as a fraction of a voxel. The same tolerance is
            applied to the misalignment at the far end of the target grid. See
            :meth:`highdicom.Volume.match_geometry`.
        match_parallel_tol: float, optional
            Tolerance used when deciding whether direction vectors of the two
            geometries are parallel. See
            :meth:`highdicom.Volume.match_geometry`.

        Returns
        -------
        slice_start: int | None
            0-based index for first slice.
        slice_end: int | None
            0-based index for one beyond last slice.
        row_start: int | None
            0-based index for first row.
        row_end: int | None
            0-based index for one beyond last row.
        column_start: int | None
            0-based index for first column.
        column_end: int | None
            0-based index for one beyond last column.

        """
        image_geometry = self._get_volume_geometry(
            atol=atol,
            rtol=rtol,
            perpendicular_tol=perpendicular_tol,
        )

        # We want to start with the "minimal" volume to avoid loading or
        # processing unnecessary frames. To do this find the operations needed
        # for the inverse mapping (other volume to the image volume) and use
        # the padding values as the cropping values when constructing the
        # volume
        _, pad_values, crop_slices = _get_match_operations(
            geometry,
            image_geometry,
            spacing_tol=match_spacing_tol,
            position_tol=match_position_tol,
            parallel_tol=match_parallel_tol,
        )

        def process_pad_values(
            pv: tuple[int, int],
            cs: slice,
        ) -> tuple[int, int | None]:
            # Process pad values to make them usable for cropping in the
            # inverse operation
            before, after = pv
            if cs.step == 1:
                # Simple case, need to negate "after" so it indexes backwards
                # from the end
                start = before
                end = -after
            elif cs.step == -1:
                # Order is reversed so as above but also need to swap start and
                # end
                start = after
                end = -before
            else:
                # Step may be an integer greater than one, meaning the reverse
                # operation is a downsample. But this implies upsampling the
                # image volume and is therefore not allowed
                raise RuntimeError(
                    "Non-integer scale factor required."
                )

            if end == 0:
                # If no padding at the end (after = 0), set to None since
                # -0 does not index up until the end
                end = None

            return start, end

        if pad_values is None:
            slice_start = None
            slice_end = None
            row_start = None
            row_end = None
            column_start = None
            column_end = None
        else:
            if crop_slices is None:
                crop_slices = [slice(None, None, 1)] * 3

            slice_start, slice_end = process_pad_values(
                pad_values[0],
                crop_slices[0],
            )
            row_start, row_end = process_pad_values(
                pad_values[1],
                crop_slices[1],
            )
            column_start, column_end = process_pad_values(
                pad_values[2],
                crop_slices[2],
            )

        return (
            slice_start,
            slice_end,
            row_start,
            row_end,
            column_start,
            column_end,
        )

    @classmethod
    def from_file(
        cls,
        fp: str | bytes | PathLike | BinaryIO,
        lazy_frame_retrieval: bool = False
    ) -> Self:
        """Read an image stored in DICOM File Format.

        Parameters
        ----------
        fp: Union[str, bytes, os.PathLike]
            Any file-like object representing a DICOM file containing an
            image.
        lazy_frame_retrieval: bool
            If True, the returned image will retrieve frames from the file as
            requested, rather than loading in the entire object to memory
            initially. This may be a good idea if file reading is slow and you
            are likely to need only a subset of the frames in the image.

        Returns
        -------
        Self:
            Image read from the file.

        """
        if lazy_frame_retrieval:
            if isinstance(fp, bytes):
                fp_: DicomIO | str | PathLike = DicomBytesIO(fp)
            elif not isinstance(fp, (str, PathLike, DicomIO)):
                # General BinaryIO object, wrap in DicomIO
                fp_ = DicomIO(fp)
            else:
                fp_ = fp

            reader = ImageFileReader(fp_)
            metadata = reader._change_metadata_ownership()
            image = cls.from_dataset(metadata, copy=False)
            image._file_reader = reader
        else:
            image = cls.from_dataset(_wrapped_dcmread(fp), copy=False)

        return image


class Image(_Image):

    """Class representing a general DICOM image.

    An "image" is any object representing an Image Information Entity.

    Note that this does not correspond to a particular SOP class in DICOM, but
    instead captures behavior that is common to a number of SOP classes. It
    provides various methods to access the frames in the image, apply
    transforms specified in the dataset to the pixels, and arrange them
    spatially.

    The class may not be instantiated directly, but should be created from an
    existing dataset.

    See :doc:`image` for an introduction to using this class.

    """

    def __init__(self, *args, **kwargs):
        """

        Instances of this class should not be directly instantiated. Use the
        from_dataset method or the imread function instead.

        """
        raise RuntimeError(
            'Instances of this class should not be directly instantiated. Use '
            'the from_dataset method or the imread function instead.'
        )

    def get_volume(
        self,
        *,
        slice_start: int | None = None,
        slice_end: int | None = None,
        row_start: int | None = None,
        row_end: int | None = None,
        column_start: int | None = None,
        column_end: int | None = None,
        as_indices: bool = False,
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
        allow_missing_positions: bool = False,
        rtol: float | None = None,
        atol: float | None = None,
        perpendicular_tol: float | None = None,
    ) -> Volume:
        """Create a :class:`highdicom.Volume` from the image.

        This is only possible in two situations: either the image represents a
        regularly-spaced 3D volume, or a tiled 2D total pixel matrix.

        Parameters
        ----------
        slice_start: int | none, optional
            1-based index of the "volume position" of the first slice of the
            returned volume. the "volume position" refers to the position of
            slices after sorting spatially, and may correspond to any frame in
            the segmentation file, depending on its construction. may be
            negative, in which case standard python indexing behavior is
            followed (-1 corresponds to the last volume position, etc).
        slice_end: union[int, none], optional
            1-based index of the "volume position" one beyond the last slice
            of the returned volume. the "volume position" refers to the
            position of slices after sorting spatially, and may correspond to
            any frame in the segmentation file, depending on its construction.
            may be negative, in which case standard python indexing behavior is
            followed (-1 corresponds to the last volume position, etc). if
            none, the last volume position is included as the last output
            slice.
        row_start: int, optional
            1-based row number in the total pixel matrix of the first row to
            include in the output array. alternatively a zero-based row index
            if ``as_indices`` is true. may be negative, in which case the last
            row is considered index -1. if ``none``, the first row of the
            output is the first row of the total pixel matrix (regardless of
            the value of ``as_indices``).
        row_end: union[int, none], optional
            1-based row index in the total pixel matrix of the first row beyond
            the last row to include in the output array. a ``row_end`` value of
            ``n`` will include rows ``n - 1`` and below, similar to standard
            python indexing. if ``none``, rows up until the final row of the
            total pixel matrix are included. may be negative, in which case the
            last row is considered index -1.
        column_start: int, optional
            1-based column number in the total pixel matrix of the first column
            to include in the output array. alternatively a zero-based column
            index if ``as_indices`` is true.may be negative, in which case the
            last column is considered index -1.
        column_end: union[int, none], optional
            1-based column index in the total pixel matrix of the first column
            beyond the last column to include in the output array. a
            ``column_end`` value of ``n`` will include columns ``n - 1`` and
            below, similar to standard python indexing. if ``none``, columns up
            until the final column of the total pixel matrix are included. may
            be negative, in which case the last column is considered index -1.
        as_indices: bool, optional
            if true, interpret all slice/row/column numbering parameters
            (``row_start``, ``row_end``, ``column_start``, and ``column_end``)
            as zero-based indices as opposed to the default one-based numbers
            used within dicom.
        dtype: Union[type, str, numpy.dtype], optional
            Data type of the returned array.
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
            or no VOI transform is included in the dataset.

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
        allow_missing_positions: bool, optional
            Allow spatial positions the output array to be blank because these
            frames are omitted from the image. If False and missing positions
            are found, an error is raised.
        rtol: float | None, optional
            Relative tolerance for determining spacing regularity. If slice
            spacings vary by less that this proportion of the average spacing,
            they are considered to be regular. If neither ``rtol`` or ``atol``
            are provided, a default relative tolerance of 0.01 is used.
        atol: float | None, optional
            Absolute tolerance for determining spacing regularity. If slice
            spacings vary by less that this value (in mm), they are considered
            to be regular. Incompatible with ``rtol``.
        perpendicular_tol: float | None, optional
            Tolerance used to determine whether slices are stacked perpendicular to
            their shared normal vector. The direction of stacking is considered
            perpendicular if the dot product of its unit vector with the slice
            normal is within ``perpendicular_tol`` of 1.00. If ``None``, the
            default value of ``1e-3`` is used.

        Returns
        -------
        highdicom.Volume:
            Volume formed from frames of the image.

        Note
        ----
        By default, this method uses 1-based indexing of rows and columns in
        order to match the conventions used in the DICOM standard. The first
        row of the total pixel matrix is row 1, and the last is
        ``self.TotalPixelMatrixRows``. This is is unlike standard Python and
        NumPy indexing which is 0-based. For negative indices, the two are
        equivalent with the final row/column having index -1. To switch to
        standard Python behavior, specify ``as_indices=True``.

        Note
        ----
        The parameters ``row_start``, ``row_end``, ``column_start`` and
        ``column_end`` are provided primarily for the case where the volume is
        formed from frames tiled into a total pixel matrix. In other scenarios,
        it will behave as expected, but will not reduce the number of frames
        that have to be decoded and transformed.

        """  # noqa: E501
        if self._coordinate_system is None:
            raise RuntimeError(
                "Image does not exist within a frame-of-reference "
                "coordinate system."
            )
        if self.is_tiled:
            total_rows = self.TotalPixelMatrixRows
            total_columns = self.TotalPixelMatrixColumns
        else:
            total_rows = self.Rows
            total_columns = self.Columns

        (
            row_start, row_end, column_start, column_end,
        ) = self._standardize_row_column_indices(
            row_start,
            row_end,
            column_start,
            column_end,
            rows=total_rows,
            columns=total_columns,
            as_indices=as_indices,
            outputs_as_indices=True,
        )

        channel_spec = None

        color_type = self._get_color_type()
        if (
            color_type == _ImageColorType.COLOR or
            (
                color_type == _ImageColorType.PALETTE_COLOR and
                (apply_palette_color_lut or apply_palette_color_lut is None)
            )
        ):
            channel_spec = {RGB_COLOR_CHANNEL_DESCRIPTOR: ['R', 'G', 'B']}

        if self.is_tiled:
            volume_geometry = self._get_volume_geometry(
                atol=atol,
                rtol=rtol,
                perpendicular_tol=perpendicular_tol,
            )

            slice_start, slice_end = self._standardize_slice_indices(
                slice_start=slice_start,
                slice_end=slice_end,
                as_indices=as_indices,
                n_vol_positions=volume_geometry.spatial_shape[0]
            )

            array = self.get_total_pixel_matrix(
                row_start=row_start,
                row_end=row_end,
                column_start=column_start,
                column_end=column_end,
                apply_real_world_transform=apply_real_world_transform,
                real_world_value_map_selector=real_world_value_map_selector,
                apply_modality_transform=apply_modality_transform,
                apply_voi_transform=apply_voi_transform,
                voi_transform_selector=voi_transform_selector,
                voi_output_range=voi_output_range,
                apply_presentation_lut=apply_presentation_lut,
                apply_palette_color_lut=apply_palette_color_lut,
                apply_icc_profile=apply_icc_profile,
                as_indices=True,  # standardized earlier as indices
                dtype=dtype,
            )[None]

            affine = volume_geometry[
                :,
                row_start:,
                column_start:,
            ].affine
        else:
            # Check that the combination of frame numbers uniquely identify
            # frames
            columns = [
                ('FrameLUT', 'ImagePositionPatient_0'),
                ('FrameLUT', 'ImagePositionPatient_1'),
                ('FrameLUT', 'ImagePositionPatient_2'),
            ]
            if not self._do_columns_identify_unique_frames(columns):
                raise RuntimeError(
                    'Multiple frames found at one or more plane positions.'
                )

            (
                stack_table_def,
                volume_geometry,
            ) = self._prepare_volume_positions_table(
                rtol=rtol,
                atol=atol,
                perpendicular_tol=perpendicular_tol,
                allow_missing_positions=allow_missing_positions,
                slice_start=slice_start,
                slice_end=slice_end,
                as_indices=as_indices,
            )

            with self._iterate_indices_for_stack(
                stack_table_def=stack_table_def,
            ) as indices:

                array = self._get_pixels_by_frame(
                    spatial_shape=volume_geometry.spatial_shape[0],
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

            array = array[:, row_start:row_end, column_start:column_end]
            affine = volume_geometry[
                :,
                row_start:row_end,
                column_start:column_end,
            ].affine

        return Volume(
            array=array,
            affine=affine,
            coordinate_system=self._coordinate_system,
            frame_of_reference_uid=self.FrameOfReferenceUID,
            channels=channel_spec,
        )

    def match_geometry(
        self,
        geometry: Volume | VolumeGeometry,
        *,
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
        allow_missing_positions: bool = False,
        rtol: float | None = None,
        atol: float | None = None,
        perpendicular_tol: float | None = None,
        pad_mode: PadModes = PadModes.CONSTANT,
        constant_value: float | Sequence[float] | np.ndarray = 0,
        pad_per_channel: bool = False,
        match_spacing_tol: float = 1e-3,
        match_position_tol: float = 1e-2,
        match_parallel_tol: float = _DEFAULT_PERPENDICULAR_TOLERANCE,
    ) -> Volume:
        """Get a volume with a given geometry from the image.

        This will form the requested volume without resampling, using some
        combination of axis permutations, crops, pads, and flips. If this is
        not possible, a ``RuntimeError`` will be raised.

        Importantly, only required frames will be accessed. For multiframe
        images where the requested volume is much smaller than the full volume
        contained within the image, this can therefore be much more efficient
        than retrieving the full volume and manipulating it to match the
        requested geometry.

        Parameters
        ----------
        geometry: highdicom.Volume | highdicom.VolumeGeometry
            Geometry of the requested volume. If this is a full Volume, only
            the geometry is relevant to this operation.
        dtype: Union[type, str, numpy.dtype], optional
            Data type of the returned array.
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
            or no VOI transform is included in the dataset.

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
        allow_missing_positions: bool, optional
            Allow spatial positions the output array to be blank because these
            frames are omitted from the image. If False and missing positions
            are found, an error is raised.
        rtol: float | None, optional
            Relative tolerance for determining spacing regularity. If slice
            spacings vary by less that this proportion of the average spacing,
            they are considered to be regular. If neither ``rtol`` or ``atol``
            are provided, a default relative tolerance of 0.01 is used.
        atol: float | None, optional
            Absolute tolerance for determining spacing regularity. If slice
            spacings vary by less that this value (in mm), they are considered
            to be regular. Incompatible with ``rtol``.
        perpendicular_tol: float | None, optional
            Tolerance used to determine whether slices are stacked
            perpendicular to their shared normal vector. The direction of
            stacking is considered perpendicular if the dot product of its unit
            vector with the slice normal is within ``perpendicular_tol`` of
            1.00. If ``None``, the default value of ``1e-3`` is used.
        pad_mode: highdicom.PadModes | str, optional
            Mode to use to pad the array if required to match the geometry. See
            :class:`highdicom.PadModes` for options. All padding operations
            occur after any pixel transforms have been applied.
        constant_value: float | Sequence[float] | numpy.ndarray, optional
            Value used to pad when mode is ``"CONSTANT"``. With other pad
            modes, this argument is ignored.
        pad_per_channel: bool, optional
            For padding modes that involve calculation of image statistics to
            determine the padding value (i.e. ``MINIMUM``, ``MAXIMUM``,
            ``MEAN``, ``MEDIAN``), pad each channel separately using the value
            calculated using that channel alone (rather than the statistics of
            the entire array). For other padding modes, this argument makes no
            difference. This should be True only if the volume has a channel
            dimension.
        match_spacing_tol: float, optional
            Relative tolerance on the ratio of voxel spacings between the two
            geometries along each axis, used when determining whether the image
            geometry can be manipulated via padding, cropping, flipping, and
            transposition to give the requested geometry. The ratio must be
            within ``match_spacing_tol * n`` of the nearest integer ``n``. See
            :meth:`highdicom.Volume.match_geometry`.
        match_position_tol: float, optional
            Tolerance on the translation between the two geometries along each
            axis, expressed as a fraction of a voxel. The same tolerance is
            applied to the misalignment at the far end of the target grid. See
            :meth:`highdicom.Volume.match_geometry`.
        match_parallel_tol: float, optional
            Tolerance used when deciding whether direction vectors of the two
            geometries are parallel. See
            :meth:`highdicom.Volume.match_geometry`.

        Returns
        -------
        highdicom.Volume:
            Volume retrieved from the image with the requested geometry.

        """  # noqa: E501
        (
            slice_start,
            slice_end,
            row_start,
            row_end,
            column_start,
            column_end,
        ) = self._find_match_indices(
            geometry,
            atol=atol,
            rtol=rtol,
            perpendicular_tol=perpendicular_tol,
            match_spacing_tol=match_spacing_tol,
            match_position_tol=match_position_tol,
            match_parallel_tol=match_parallel_tol,
        )

        return (
            self
            .get_volume(
                slice_start=slice_start,
                slice_end=slice_end,
                row_start=row_start,
                row_end=row_end,
                column_start=column_start,
                column_end=column_end,
                as_indices=True,
                allow_missing_positions=allow_missing_positions,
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
                atol=atol,
                rtol=rtol,
                perpendicular_tol=perpendicular_tol,
            )
            .match_geometry(
                geometry,
                spacing_tol=match_spacing_tol,
                position_tol=match_position_tol,
                parallel_tol=match_parallel_tol,
                mode=pad_mode,
                per_channel=pad_per_channel,
                constant_value=constant_value,
            )
        )

    def resample_to_geometry(
        self,
        geometry: Volume | VolumeGeometry,
        *,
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
        allow_missing_positions: bool = False,
        rtol: float | None = None,
        atol: float | None = None,
        perpendicular_tol: float | None = None,
        interpolator: InterpolationMethods | str = InterpolationMethods.LINEAR,
        pad_mode: PadModes = PadModes.CONSTANT,
        constant_value: float | Sequence[float] | np.ndarray = 0,
        pad_per_channel: bool = False,
    ) -> Volume:
        """Get a volume with a given geometry by resampling the image.

        Importantly, only required frames will be accessed. For multiframe
        images where the requested volume is much smaller than the full volume
        contained within the image, this can therefore be much more efficient
        than retrieving the full volume and resampling it to match the
        requested geometry.

        Parameters
        ----------
        geometry: highdicom.Volume | highdicom.VolumeGeometry
            Geometry of the requested volume. If this is a full Volume, only
            the geometry is relevant to this operation.
        dtype: Union[type, str, numpy.dtype], optional
            Data type of the returned array.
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
            or no VOI transform is included in the dataset.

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
        allow_missing_positions: bool, optional
            Allow spatial positions the output array to be blank because these
            frames are omitted from the image. If False and missing positions
            are found, an error is raised.
        rtol: float | None, optional
            Relative tolerance for determining spacing regularity. If slice
            spacings vary by less that this proportion of the average spacing,
            they are considered to be regular. If neither ``rtol`` or ``atol``
            are provided, a default relative tolerance of 0.01 is used.
        atol: float | None, optional
            Absolute tolerance for determining spacing regularity. If slice
            spacings vary by less that this value (in mm), they are considered
            to be regular. Incompatible with ``rtol``.
        perpendicular_tol: float | None, optional
            Tolerance used to determine whether slices are stacked
            perpendicular to their shared normal vector. The direction of
            stacking is considered perpendicular if the dot product of its unit
            vector with the slice normal is within ``perpendicular_tol`` of
            1.00. If ``None``, the default value of ``1e-3`` is used.
        interpolator: highdicom.enum.InterpolationMethods | str, optional
            Interpolation mode to use.
        pad_mode: highdicom.PadModes | str, optional
            Mode to use to pad the array if required to match the geometry. See
            :class:`highdicom.PadModes` for options.
        constant_value: float | Sequence[float] | numpy.ndarray, optional
            Value used to pad when mode is ``"CONSTANT"``. With other pad
            modes, this argument is ignored.
        pad_per_channel: bool, optional
            For padding modes that involve calculation of image statistics to
            determine the padding value (i.e. ``MINIMUM``, ``MAXIMUM``,
            ``MEAN``, ``MEDIAN``), pad each channel separately using the value
            calculated using that channel alone (rather than the statistics of
            the entire array). For other padding modes, this argument makes no
            difference. This should be True only if the volume has a channel
            dimension.

        Returns
        -------
        highdicom.Volume:
            Volume resampled from the image with the requested geometry.

        """  # noqa: E501
        interpolator = InterpolationMethods(interpolator)

        image_geometry = self._get_volume_geometry(
            atol=atol,
            rtol=rtol,
            perpendicular_tol=perpendicular_tol,
        )

        # Crop the full geometry of the image to the hull of the required
        # region to avoid the need to process unnecessary frames. Include a
        # buffer depending on the interpolator method, because some make use
        # of values beyond the minimal crop
        crop_buffer = 1 if interpolator == InterpolationMethods.CUBIC else 0

        geometry_to_extract = image_geometry.crop_or_pad_to_hull(
            geometry,
            crop_buffer=crop_buffer,
        )

        return (
            self
            .match_geometry(
                geometry_to_extract,
                allow_missing_positions=allow_missing_positions,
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
                atol=atol,
                rtol=rtol,
                perpendicular_tol=perpendicular_tol,
                pad_mode=pad_mode,
            )
            .resample_to_geometry(
                geometry,
                interpolator=interpolator,
                # No padding should be needed here since padding will have been
                # handled by the match. Therefore use 'EDGE' mode to remove
                # edge effects where the new geometry has a higher resolution
                pad_mode=PadModes.EDGE,
                constant_value=constant_value,
                per_channel=pad_per_channel,
            )
        )

    def get_total_pixel_matrix(
        self,
        row_start: int | None = None,
        row_end: int | None = None,
        column_start: int | None = None,
        column_end: int | None = None,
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
        as_indices: bool = False,
    ):
        """Get the pixel array as a (region of) the total pixel matrix.

        This is only possible for tiled images, which are images in which the
        frames are arranged over a 2D plane (like tiles over a floor) and
        typically occur in microscopy. This method is not relevant for other
        types of image.

        Parameters
        ----------
        row_start: int, optional
            1-based row number in the total pixel matrix of the first row to
            include in the output array. Alternatively a zero-based row index
            if ``as_indices`` is True. May be negative, in which case the last
            row is considered index -1. If ``None``, the first row of the
            output is the first row of the total pixel matrix (regardless of
            the value of ``as_indices``).
        row_end: Union[int, None], optional
            1-based row index in the total pixel matrix of the first row beyond
            the last row to include in the output array. A ``row_end`` value of
            ``n`` will include rows ``n - 1`` and below, similar to standard
            Python indexing. If ``None``, rows up until the final row of the
            total pixel matrix are included. May be negative, in which case the
            last row is considered index -1.
        column_start: int, optional
            1-based column number in the total pixel matrix of the first column
            to include in the output array. Alternatively a zero-based column
            index if ``as_indices`` is True.May be negative, in which case the
            last column is considered index -1.
        column_end: Union[int, None], optional
            1-based column index in the total pixel matrix of the first column
            beyond the last column to include in the output array. A
            ``column_end`` value of ``n`` will include columns ``n - 1`` and
            below, similar to standard Python indexing. If ``None``, columns up
            until the final column of the total pixel matrix are included. May
            be negative, in which case the last column is considered index -1.
        dtype: Union[type, str, numpy.dtype], optional
            Data type of the returned array.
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
        as_indices: bool, optional
            If True, interpret all row/column numbering parameters
            (``row_start``, ``row_end``, ``column_start``, and ``column_end``)
            as zero-based indices as opposed to the default one-based numbers
            used within DICOM.

        Returns
        -------
        pixel_array: numpy.ndarray
            Pixel array representing the image's total pixel matrix.

        Note
        ----
        By default, this method uses 1-based indexing of rows and columns in
        order to match the conventions used in the DICOM standard. The first
        row of the total pixel matrix is row 1, and the last is
        ``self.TotalPixelMatrixRows``. This is is unlike standard Python and
        NumPy indexing which is 0-based. For negative indices, the two are
        equivalent with the final row/column having index -1. To switch to
        standard Python behavior, specify ``as_indices=True``.

        """  # noqa: E501
        # Check whether this segmentation is appropriate for tile-based indexing
        if not self.is_tiled:
            raise RuntimeError("Image is not a tiled image.")
        if not self.is_indexable_as_total_pixel_matrix():
            raise RuntimeError(
                "Image does not have appropriate dimension indices "
                "to be indexed as a total pixel matrix."
            )

        with self._iterate_indices_for_tiled_region(
            row_start=row_start,
            row_end=row_end,
            column_start=column_start,
            column_end=column_end,
            as_indices=as_indices,
        ) as (indices, output_shape):

            return self._get_pixels_by_frame(
                spatial_shape=output_shape,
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

    def get_pixels_by_source_instance(
        self,
        source_sop_instance_uids: Sequence[str],
        ignore_spatial_locations: bool = False,
        assert_missing_frames_are_empty: bool = False,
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
        """Get a pixel array using instances that frames were derived from.

        This is intended to work for any image that is derived from a series of
        single-frame DICOM image instances, and therefore contains frame-wise
        references to the source instances.

        Parameters
        ----------
        source_sop_instance_uids: Sequence[str]
            SOP Instance UIDs of the source instances for which frames
            are requested. The requested frames are stacked down the first
            dimension of the returned array, in the order given here.
        source_sop_instance_uids: str
            SOP Instance UID of the source instances for which frames
            are requested. The requested frames are stacked dowm the first
            dimension of the output array in the order they appear in this list.
        ignore_spatial_locations: bool, optional
           Ignore whether or not spatial locations were preserved in the
           derivation of the frames from the source frames. In some images, the
           pixel locations in the frames may not correspond to pixel locations
           in the frames of the source image from which they were derived. The
           image may or may not specify whether or not spatial locations are
           preserved in this way through use of the optional (0028,135A)
           SpatialLocationsPreserved attribute. If this attribute specifies
           that spatial locations are not preserved, or is absent from the
           image, highdicom's default behavior is to disallow indexing by
           source frames. To override this behavior and retrieve pixels
           regardless of the presence or value of the spatial locations
           preserved attribute, set this parameter to True.
        assert_missing_frames_are_empty: bool, optional
            Assert that requested source frame numbers that are not referenced
            by the image contain no segments. If a source frame number is not
            referenced by the image, highdicom is unable to check that the
            frame number is valid in the source image. By default, highdicom
            will raise an error if any of the requested source frames are not
            referenced in the source image. To override this behavior and
            return a frame of all zeros for such frames, set this parameter to
            True.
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
            Pixel array representing the requested image frames.

        """  # noqa: E501
        # Checks on validity of the inputs
        if isinstance(source_sop_instance_uids, str):
            raise TypeError(
                'source_sop_instance_uids should be a sequence of UIDs, not a '
                'single UID'
            )
        if len(source_sop_instance_uids) == 0:
            raise ValueError(
                'Source SOP instance UIDs may not be empty.'
            )

        # Check that indexing in this way is possible
        self._check_indexing_with_source_frames(
            source_sop_instance_uids=source_sop_instance_uids,
            ignore_spatial_locations=ignore_spatial_locations,
            assert_missing_frames_are_empty=assert_missing_frames_are_empty,
        )

        filters: dict[str, str] | None = None
        if not ignore_spatial_locations:
            filters = {'SpatialLocationsPreserved': 'YES'}

        with self._iterate_indices_for_stack(
            stack_indices={
                'ReferencedSOPInstanceUID': source_sop_instance_uids
            },
            allow_missing_values=True,
            allow_missing_combinations=True,
            filters=filters,
        ) as indices:

            return self._get_pixels_by_frame(
                spatial_shape=len(source_sop_instance_uids),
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

    def get_pixels_by_source_frame(
        self,
        source_sop_instance_uid: str,
        source_frame_numbers: Sequence[int] | None = None,
        ignore_spatial_locations: bool = False,
        assert_missing_frames_are_empty: bool = False,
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
        """Get a pixel array using frame numbers that frames were derived from.

        This is intended to work for any image that is derived from a
        multi-frame DICOM image instance, and therefore contains frame-wise
        references to the source frames.

        Parameters
        ----------
        source_sop_instance_uid: str
            SOP Instance UID of the source instance that contains the source
            frames.
        source_frame_numbers: Sequence[int] | None, optional
            A sequence of frame numbers (1-based) within the source instance
            for which frames are requested. The requested frames are stacked
            dowm the first dimension of the output array in the order they
            appear in this list. If not specified, the consecutive frame
            numbers from 1 until the maximum number reference in this image
            (which may not necessarily be the number of frames in the source
            image) is used.
        ignore_spatial_locations: bool, optional
           Ignore whether or not spatial locations were preserved in the
           derivation of the frames from the source frames. In some images, the
           pixel locations in the frames may not correspond to pixel locations
           in the frames of the source image from which they were derived. The
           image may or may not specify whether or not spatial locations are
           preserved in this way through use of the optional (0028,135A)
           SpatialLocationsPreserved attribute. If this attribute specifies
           that spatial locations are not preserved, or is absent from the
           image, highdicom's default behavior is to disallow indexing by
           source frames. To override this behavior and retrieve pixels
           regardless of the presence or value of the spatial locations
           preserved attribute, set this parameter to True.
        assert_missing_frames_are_empty: bool, optional
            Assert that requested source frame numbers that are not referenced
            by the image contain no segments. If a source frame number is not
            referenced by the image, highdicom is unable to check that the
            frame number is valid in the source image. By default, highdicom
            will raise an error if any of the requested source frames are not
            referenced in the source image. To override this behavior and
            return a frame of all zeros for such frames, set this parameter to
            True.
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
            Pixel array representing the requested image frames.

        """  # noqa: E501
        # Checks on validity of the inputs
        if source_frame_numbers is not None:
            if len(source_frame_numbers) == 0:
                raise ValueError(
                    'Source frame numbers should not be empty.'
                )
            if not all(f > 0 for f in source_frame_numbers):
                raise ValueError(
                    'Frame numbers are 1-based indices and must be > 0.'
                )

        # Check that indexing in this way is possible
        self._check_indexing_with_source_frames(
            source_sop_instance_uids=[source_sop_instance_uid],
            source_frame_numbers=source_frame_numbers,
            ignore_spatial_locations=ignore_spatial_locations,
            assert_missing_frames_are_empty=assert_missing_frames_are_empty,
        )

        if source_frame_numbers is None:
            max_frame = self._get_max_referenced_frame_number(
                source_sop_instance_uid
            )
            max_frame = cast(int, max_frame)  # due to check_indexing_...
            source_frame_numbers = range(1, max_frame + 1)

        filters = None
        if not ignore_spatial_locations:
            filters = {'SpatialLocationsPreserved': 'YES'}

        with self._iterate_indices_for_stack(
            stack_indices={
                'ReferencedFrameNumber': list(source_frame_numbers),
                'ReferencedSOPInstanceUID': (
                    [source_sop_instance_uid] * len(source_frame_numbers)
                ),
            },
            allow_missing_values=True,
            allow_missing_combinations=True,
            filters=filters,
        ) as indices:

            return self._get_pixels_by_frame(
                spatial_shape=len(source_frame_numbers),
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


def imread(
    fp: str | bytes | PathLike | BinaryIO,
    lazy_frame_retrieval: bool = False
) -> Image:
    """Read an image stored in DICOM File Format.

    Parameters
    ----------
    fp: Union[str, bytes, os.PathLike]
        Any file-like object representing a DICOM file containing an
        image.
    lazy_frame_retrieval: bool
        If True, the returned image will retrieve frames from the file as
        requested, rather than loading in the entire object to memory
        initially. This may be a good idea if file reading is slow and you are
        likely to need only a subset of the frames in the image.

    Returns
    -------
    highdicom.Image:
        Image read from the file.

    """
    # This is essentially a convenience alias for the classmethod (which is
    # used so that it is inherited correctly by subclasses). It is used
    # because it follows the format of other similar functions around the
    # library
    return Image.from_file(fp, lazy_frame_retrieval=lazy_frame_retrieval)


def get_volume_from_series(
    series_datasets: Sequence[Dataset],
    *,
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
    atol: float | None = None,
    rtol: float | None = None,
    perpendicular_tol: float | None = None,
    orientation_tol: float | None = None,
) -> Volume:
    """Create volume from a series of single frame images.

    Parameters
    ----------
    series_datasets: Sequence[pydicom.Dataset]
        Series of single frame datasets. There is no requirement on the
        sorting of the datasets.
    dtype: Union[type, str, numpy.dtype], optional
        Data type of the returned array.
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
        Whether to apply the modality transform (if present in the dataset) to
        the frame. The modality transform maps stored pixel values to
        output values, either using a LUT or rescale slope and intercept.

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
    rtol: float | None, optional
        Relative tolerance for determining spacing regularity. If slice
        spacings vary by less that this proportion of the average spacing, they
        are considered to be regular. If neither ``rtol`` or ``atol`` are
        provided, a default relative tolerance of 0.01 is used.
    atol: float | None, optional
        Absolute tolerance for determining spacing regularity. If slice
        spacings vary by less that this value (in mm), they
        are considered to be regular. Incompatible with ``rtol``.
    perpendicular_tol: float | None, optional
        Tolerance used to determine whether slices are stacked perpendicular to
        their shared normal vector. The direction of stacking is considered
        perpendicular if the dot product of its unit vector with the slice
        normal is within ``perpendicular_tol`` of 1.00. If ``None``, the
        default value of ``1e-3`` is used.

    Returns
    -------
    highdicom.Volume:
        Volume created from the series.

    """  # noqa: E501
    coordinate_system = get_image_coordinate_system(series_datasets[0])
    if (
        coordinate_system is None or
        coordinate_system != CoordinateSystemNames.PATIENT
    ):
        raise ValueError(
            "Dataset should exist in the patient "
            "coordinate_system."
        )

    image_orientation = series_datasets[0].ImageOrientationPatient
    pixel_spacing = series_datasets[0].PixelSpacing

    frame_of_reference_uid = series_datasets[0].FrameOfReferenceUID
    series_instance_uid = series_datasets[0].SeriesInstanceUID
    if not all(
        ds.SeriesInstanceUID == series_instance_uid
        for ds in series_datasets
    ):
        raise ValueError('Images do not belong to the same series.')

    if not all(
        ds.FrameOfReferenceUID == frame_of_reference_uid
        for ds in series_datasets
    ):
        raise ValueError('Images do not share a frame of reference.')

    if orientation_tol is None:
        image_orientation = series_datasets[0].ImageOrientationPatient
        if not all(
            ds.ImageOrientationPatient == image_orientation
            for ds in series_datasets
        ):
            raise ValueError('Images do not have the same orientation.')
    else:
        image_orientation = _check_orientation_consistency(
            series_datasets, orientation_tol
        )
        if image_orientation is None:
            raise ValueError(
                'Orientations are not consistent within the specified '
                'tolerance.'
            )

    if not all(
        ds.PixelSpacing == pixel_spacing
        for ds in series_datasets
    ):
        raise ValueError('Images do not have the same spacing.')

    if len(series_datasets) == 1:
        slice_spacing = series_datasets[0].get('SpacingBetweenSlices', 1.0)
        sorted_datasets = series_datasets
    else:
        slice_spacing, vol_positions = get_series_volume_positions(
            series_datasets,
            atol=atol,
            rtol=rtol,
            perpendicular_tol=perpendicular_tol,
            orientation_tol=orientation_tol,
        )
        if slice_spacing is None:
            raise ValueError('Series is not a regularly-spaced volume.')

        vol_positions = cast(list[int], vol_positions)

        sorted_datasets = [
            series_datasets[vol_positions.index(i)]
            for i in range(len(series_datasets))
        ]

    frames = []
    for ds in sorted_datasets:
        frame = ds.pixel_array
        transf = _CombinedPixelTransform(
            ds,
            output_dtype=dtype,
            apply_real_world_transform=apply_real_world_transform,
            real_world_value_map_selector=real_world_value_map_selector,
            apply_modality_transform=apply_modality_transform,
            apply_voi_transform=apply_voi_transform,
            voi_transform_selector=voi_transform_selector,
            voi_output_range=voi_output_range,
            apply_presentation_lut=apply_presentation_lut,
            apply_palette_color_lut=apply_palette_color_lut,
            apply_icc_profile=apply_icc_profile,
        )

        frame = transf(frame)
        frames.append(frame)

    array = np.stack(frames)

    channels = None
    if array.ndim == 4:
        channels = {RGB_COLOR_CHANNEL_DESCRIPTOR: ['R', 'G', 'B']}

    coordinate_system = get_image_coordinate_system(series_datasets[0])

    if coordinate_system is None:
        raise ValueError("Cannot infer coordinate system from the image.")

    first_ds = sorted_datasets[0]

    return Volume.from_attributes(
        array=array,
        frame_of_reference_uid=frame_of_reference_uid,
        image_position=first_ds.ImagePositionPatient,
        image_orientation=image_orientation,
        pixel_spacing=pixel_spacing,
        spacing_between_slices=slice_spacing,
        channels=channels,
        coordinate_system=coordinate_system,
    )
