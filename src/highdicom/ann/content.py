"""Content that is specific to Annotation IODs."""
from copy import deepcopy
from enum import Enum
from typing import cast
import warnings
from collections.abc import Sequence
from typing_extensions import Self

import numpy as np
from pydicom.dataset import Dataset
from pydicom.sr.coding import Code

from highdicom.ann.enum import (
    AnnotationCoordinateTypeValues,
    AnnotationGroupGenerationTypeValues,
    GraphicTypeValues,
)
from highdicom.color import CIELabColor
from highdicom.content import (
    AlgorithmIdentificationSequence,
    AnatomicRegion,
    PrimaryAnatomicStructure,
)
from highdicom.sr.coding import CodedConcept, _ModifiedCodedConcept
from highdicom.uid import UID
from highdicom._standard_utils import check_required_attributes


class _PointIndexEncoding(Enum):

    """Possible encodings of a Long Primitive Point Index List."""

    VALID = 'VALID'
    LEGACY = 'LEGACY'
    AMBIGUOUS = 'AMBIGUOUS'


class Measurements(Dataset):

    """Dataset describing measurements of annotations."""

    def __init__(
        self,
        name: Code | CodedConcept,
        values: np.ndarray,
        unit: Code | CodedConcept
    ) -> None:
        """
        Parameters
        ----------
        name: Union[highdicom.sr.CodedConcept, pydicom.sr.coding.Code]
            Concept name
        values: numpy.ndarray
            One-dimensional array of floating-point values. Some values may be
            NaN (``numpy.nan``) if no measurement is available for a given
            annotation, but at least one value must not be NaN. Values must be
            sorted such that the *n*-th value represents the measurement for
            the *n*-th annotation.
        unit: Union[highdicom.sr.CodedConcept, pydicom.sr.coding.Code], optional
            Coded units of measurement (see :dcm:`CID 7181 <part16/sect_CID_7181.html>`
            "Abstract Multi-dimensional Image Model Component Units")

        """  # noqa: E501
        super().__init__()

        if isinstance(name, Code):
            name = CodedConcept.from_code(name)
        self.ConceptNameCodeSequence = [name]

        if isinstance(unit, Code):
            unit = CodedConcept.from_code(unit)
        self.MeasurementUnitsCodeSequence = [unit]

        is_nan = np.isnan(values)
        if np.all(is_nan):
            # Floating Point Values is a Type 1 attribute, so there must be
            # at least one value to store.
            raise ValueError(
                'Argument "values" must contain at least one value that is '
                'not NaN.'
            )
        stored_values = np.array(values[~is_nan], np.float32)
        item = Dataset()
        item.FloatingPointValues = stored_values.tobytes()
        if np.any(is_nan):
            stored_indices = (np.where(~is_nan)[0] + 1).astype(np.uint32)
            item.AnnotationIndexList = stored_indices.tobytes()
        self.MeasurementValuesSequence = [item]

    @property
    def name(self) -> CodedConcept:
        """highdicom.sr.CodedConcept: coded name"""
        return self.ConceptNameCodeSequence[0]

    @property
    def unit(self) -> CodedConcept:
        """highdicom.sr.CodedConcept: coded unit"""
        return self.MeasurementUnitsCodeSequence[0]

    def get_values(self, number_of_annotations: int) -> np.ndarray:
        """Get measured values for annotations.

        Parameters
        ----------
        number_of_annotations: int
            Number of annotations in the annotation group

        Returns
        -------
        numpy.ndarray
            One-dimensional array of floating-point numbers of length
            `number_of_annotations`. The array may be sparse and annotations
            for which no measurements are available have value ``numpy.nan``.

        Raises
        ------
        IndexError
            In case the measured values cannot be indexed given the indices
            stored in the Annotation Index List.

        """
        item = self.MeasurementValuesSequence[0]
        values = np.zeros((number_of_annotations, ), np.float32)
        values[:] = np.float32(np.nan)
        if not item.FloatingPointValues:
            # Floating Point Values is a Type 1 attribute, so a file in which
            # it is empty is not standard-compliant. Highdicom 0.29.1 and
            # earlier wrote such files for a measurement that was missing for
            # every annotation (pydicom reads the empty value as None).
            warnings.warn(
                'The Floating Point Values of the measurement are empty, so '
                'this file is not standard-compliant. It may have been '
                'created with highdicom 0.29.1 or earlier. Consider '
                're-creating the file and omitting the measurements. For '
                'more information visit '
                'https://highdicom.readthedocs.io/en/latest/release_notes.html'
                '#empty-annotation-measurements',
                UserWarning,
                stacklevel=2,
            )
        stored_values = np.frombuffer(
            item.FloatingPointValues or b'',
            np.float32
        )
        if hasattr(item, 'AnnotationIndexList'):
            stored_indices = np.frombuffer(
                item.AnnotationIndexList or b'',
                np.uint32
            )
            # Convert from DICOM one-based to Python zero-based indexing
            stored_indices = stored_indices - 1
        else:
            stored_indices = np.arange(number_of_annotations)
        try:
            values[stored_indices] = stored_values
        except IndexError as error:
            raise IndexError(
                'Could not get values of measurements because of incorrect '
                f'annotation indices: {error}. This may either be due to '
                'incorrect encoding of the measurements or due to incorrectly '
                'specified "number_of_annotations".'
            ) from error
        return values

    @classmethod
    def from_dataset(
        cls,
        dataset: Dataset,
        copy: bool = True
    ) -> Self:
        """Construct instance from an existing dataset.

        Parameters
        ----------
        dataset: pydicom.dataset.Dataset
            Dataset representing an item of the Measurements Sequence.
        copy: bool
            If True, the underlying dataset is deep-copied such that the
            original dataset remains intact. If False, this operation will
            alter the original dataset in place.

        Returns
        -------
        highdicom.ann.Measurements
            Item of the Measurements Sequence

        """
        if not isinstance(dataset, Dataset):
            raise TypeError(
                'Dataset must be of type pydicom.dataset.Dataset.'
            )
        check_required_attributes(
            dataset,
            module='microscopy-bulk-simple-annotations',
            base_path=['AnnotationGroupSequence', 'MeasurementsSequence'],
        )
        if copy:
            measurements = deepcopy(dataset)
        else:
            measurements = dataset
        measurements.__class__ = cls

        measurements.ConceptNameCodeSequence = [
            CodedConcept.from_dataset(
                measurements.ConceptNameCodeSequence[0],
                copy=copy,
            )
        ]
        measurements.MeasurementUnitsCodeSequence = [
            CodedConcept.from_dataset(
                measurements.MeasurementUnitsCodeSequence[0],
                copy=copy,
            )
        ]

        return cast(Self, measurements)


class AnnotatedPropertyType(_ModifiedCodedConcept):
    """Dataset describing the property that an annotation group represents.

    This class may be used instead of a plain
    :class:`highdicom.sr.CodedConcept` in order to include modifier codes that
    describe characteristics of the annotated property.

    See :dcm:`CID 8135 <part16/sect_CID_8135.html>` "Microscopy Annotation
    Property Types" for the appropriate context group for the root concept.
    No context group is defined for modifier codes.

    """
    _MODIFIER_SEQUENCE_NAME = "AnnotationPropertyTypeModifierCodeSequence"


class AnnotationGroup(Dataset):

    """Dataset describing a group of annotations."""

    def __init__(
        self,
        number: int,
        uid: str,
        label: str,
        annotated_property_category: Code | CodedConcept,
        annotated_property_type: Code | CodedConcept | AnnotatedPropertyType,
        graphic_type: str | GraphicTypeValues,
        graphic_data: Sequence[np.ndarray],
        algorithm_type: str | AnnotationGroupGenerationTypeValues,
        algorithm_identification: None | (
            AlgorithmIdentificationSequence
        ) = None,
        measurements: Sequence[Measurements] | None = None,
        description: str | None = None,
        anatomic_regions: None | (
            Sequence[Code | CodedConcept | AnatomicRegion]
        ) = None,
        primary_anatomic_structures: None | (
            Sequence[Code | CodedConcept | PrimaryAnatomicStructure]
        ) = None,
        display_color: CIELabColor | None = None,
    ):
        """
        Parameters
        ----------
        number: int
            One-based number for identification of the annotation group
        uid: str
            Unique identifier of the annotation group
        label: str
            User-defined label for identification of the annotation group
        annotated_property_category: Union[pydicom.sr.coding.Code, highdicom.sr.CodedConcept]
            Category of the property the annotated regions of interest
            represents, e.g.,
            ``Code("49755003", "SCT", "Morphologically Abnormal Structure")``
            (see :dcm:`CID 7150 <part16/sect_CID_7150.html>`
            "Segmentation Property Categories")
        annotated_property_type: Union[pydicom.sr.coding.Code, highdicom.sr.CodedConcept, highdicom.ann.AnnotatedPropertyType]
            Property the annotated regions of interest represents, e.g.,
            ``Code("108369006", "SCT", "Neoplasm")``
            (see :dcm:`CID 8135 <part16/sect_CID_8135.html>`
            "Microscopy Annotation Property Types"). Use a
            :class:`highdicom.ann.AnnotatedPropertyType` to additionally
            specify modifier codes, such as laterality.
        graphic_type: Union[str, highdicom.ann.GraphicTypeValues]
            Graphic type of annotated regions of interest
        graphic_data: Sequence[numpy.ndarray]
            Array of ordered spatial coordinates, where each row of an array
            represents a (Column,Row) coordinate pair or (X,Y,Z) coordinate
            triplet. Arrays may have an integer data type or data type
            ``numpy.float16``, ``numpy.float32``, or ``numpy.float64``.
            Coordinates of type ``numpy.float32`` and ``numpy.float64`` are
            stored without conversion as 32-bit and 64-bit floating-point
            numbers, respectively. Integer and ``numpy.float16`` coordinates
            are stored as 32-bit floating-point numbers, so integers with a
            magnitude above 2^24 may be rounded. A ``TypeError`` is raised for
            any other data type, including ``numpy.longdouble`` where it has
            more than 64 bits. If the arrays have different data types, the
            data type that results from concatenating them is used.
        algorithm_type: Union[str, highdicom.ann.AnnotationGroupGenerationTypeValues]
            Type of algorithm that was used to generate the annotation
        algorithm_identification: Union[highdicom.AlgorithmIdentificationSequence, None], optional
            Information useful for identification of the algorithm, such
            as its name or version. Required unless the `algorithm_type` is
            ``"MANUAL"``
        measurements: Union[Sequence[highdicom.ann.Measurements], None], optional
            One or more sets of measurements for annotated regions of
            interest
        description: Union[str, None], optional
            Description of the annotation group
        anatomic_regions: Union[Sequence[Union[pydicom.sr.coding.Code, highdicom.sr.CodedConcept, highdicom.AnatomicRegion]], None], optional
            Anatomic region(s) into which annotations fall. Use
            :class:`highdicom.AnatomicRegion` to include modifier codes.
        primary_anatomic_structures: Union[Sequence[Union[pydicom.sr.coding.Code, highdicom.sr.CodedConcept, highdicom.PrimaryAnatomicStructure]], None], optional
            Anatomic structure(s) the annotations represent
            (see CIDs for domain-specific primary anatomic structures). Use
            :class:`highdicom.PrimaryAnatomicStructure` to include modifier
            codes.
        display_color: Union[highdicom.color.CIELabColor, None], optional
            A recommended color to render this annotation group.

        """  # noqa: E501
        super().__init__()

        if not isinstance(number, int):
            raise TypeError('Argument "number" must be an integer.')
        if number < 1:
            raise ValueError('Argument "number" must be a positive integer.')

        self.AnnotationGroupNumber = number
        self.AnnotationGroupUID = str(uid)
        self.AnnotationGroupLabel = str(label)
        if description is not None:
            self.AnnotationGroupDescription = description

        algorithm_type = AnnotationGroupGenerationTypeValues(algorithm_type)
        self.AnnotationGroupGenerationType = algorithm_type.value
        if algorithm_type != AnnotationGroupGenerationTypeValues.MANUAL:
            if algorithm_identification is None:
                raise TypeError(
                    'Argument "algorithm_identification" must be provided if '
                    f'argument "algorithm_type" is "{algorithm_type.value}".'
                )
            if not isinstance(
                algorithm_identification,
                AlgorithmIdentificationSequence
            ):
                raise TypeError(
                    'Argument "algorithm_identification" must have type '
                    'AlgorithmIdentificationSequence.'
                )
            self.AnnotationGroupAlgorithmIdentificationSequence = \
                algorithm_identification

        if isinstance(annotated_property_category, _ModifiedCodedConcept):
            raise TypeError(
                "Argument 'annotated_property_category' should not have "
                f"type {annotated_property_category.__class__.__name__}."
            )
        if isinstance(annotated_property_category, Code):
            self.AnnotationPropertyCategoryCodeSequence = [
                CodedConcept.from_code(annotated_property_category)
            ]
        else:
            self.AnnotationPropertyCategoryCodeSequence = [
                annotated_property_category,
            ]

        if (
            isinstance(annotated_property_type, _ModifiedCodedConcept) and not
            isinstance(annotated_property_type, AnnotatedPropertyType)
        ):
            raise TypeError(
                "Argument 'annotated_property_type' should not have "
                f"type {annotated_property_type.__class__.__name__}."
            )
        if not isinstance(annotated_property_type, AnnotatedPropertyType):
            annotated_property_type = AnnotatedPropertyType(
                annotated_property_type
            )
        self.AnnotationPropertyTypeCodeSequence = [annotated_property_type]

        self.NumberOfAnnotations = len(graphic_data)
        graphic_type = GraphicTypeValues(graphic_type)
        self.GraphicType = graphic_type.value

        if display_color is not None:
            if not isinstance(display_color, CIELabColor):
                raise TypeError(
                    '"display_color" must be of type '
                    'highdicom.color.CIELabColor.'
                )
            self.RecommendedDisplayCIELabValue = list(
                display_color.value
            )

        for i in range(len(graphic_data)):
            num_coords = graphic_data[i].shape[0]
            if graphic_type == GraphicTypeValues.POINT:
                if num_coords != 1:
                    raise ValueError(
                        f'Graphic data of annotation #{i + 1} of graphic type '
                        '"POINT" must be a single coordinate.'
                    )
            elif graphic_type == GraphicTypeValues.RECTANGLE:
                if num_coords != 4:
                    raise ValueError(
                        f'Graphic data of annotation #{i + 1} of graphic type '
                        '"RECTANGLE" must be four coordinates.'
                    )
            elif graphic_type == GraphicTypeValues.ELLIPSE:
                if num_coords != 4:
                    raise ValueError(
                        f'Graphic data of annotation #{i + 1} of graphic type '
                        '"ELLIPSE" must be four coordinates.'
                    )
            elif graphic_type == GraphicTypeValues.POLYLINE:
                if num_coords < 2:
                    raise ValueError(
                        f'Graphic data of annotation #{i + 1} of graphic type '
                        '"POLYLINE" must be at least two coordinates.'
                    )
            elif graphic_type == GraphicTypeValues.POLYGON:
                if num_coords < 3:
                    raise ValueError(
                        f'Graphic data of annotation #{i + 1} of graphic type '
                        '"POLYGON" must be at least three coordinates.'
                    )
                if np.array_equal(graphic_data[i][0], graphic_data[i][-1]):
                    raise ValueError(
                        'The first and last coordinate of graphic data of '
                        f'annotation #{i + 1} of graphic type "POLYGON" '
                        'must not be identical. '
                        'Note that the ANN Graphic Type is different in this '
                        'respect from the corresponding SR Graphic Type.'
                    )
            else:
                raise ValueError(
                    f'Graphic data of annotation #{i + 1} has an unknown '
                    'graphic type.'
                )

        try:
            coordinates = np.concatenate(graphic_data, axis=0)
        except ValueError as e:
            raise ValueError(
                'Items of argument "graphic_data" must be arrays with the '
                'same dimensions.'
            ) from e

        # Coordinates can only be stored as 32-bit or 64-bit floating-point
        # numbers.
        if (
            coordinates.dtype.kind in ('u', 'i') or
            coordinates.dtype == np.float16
        ):
            coordinates = coordinates.astype(np.float32)
        elif coordinates.dtype not in (np.float32, np.float64):
            raise TypeError(
                'Items of argument "graphic_data" must be arrays of integers '
                'or of 16-bit, 32-bit, or 64-bit floating-point numbers. Got '
                f'data type "{coordinates.dtype}". Convert the arrays to a '
                'supported data type first.'
            )

        if coordinates.ndim != 2:
            raise ValueError(
                'Items of argument "graphic_data" must be two-dimensional '
                'arrays.'
            )

        if coordinates.shape[1] not in (2, 3):
            raise ValueError(
                'Items of argument "graphic_data" must be two-dimensional '
                'arrays where the second array dimension has size 2 or 3.'
            )
        coordinate_type = AnnotationCoordinateTypeValues.SCOORD
        if coordinates.shape[1] == 3:
            coordinate_type = AnnotationCoordinateTypeValues.SCOORD3D

        if not np.all(np.isfinite(coordinates)):
            raise ValueError(
                'Items of argument "graphic_data" must be arrays of finite '
                'floating-point numbers. Some values are not finite, '
                'i.e., are either NaN, +inf, or -inf.'
            )

        if coordinates.shape[1] == 3:
            unique_z_values = np.unique(coordinates[:, 2])
            if len(unique_z_values) == 1:
                self.CommonZCoordinateValue = unique_z_values.item()
                coordinates_data = coordinates[:, 0:2].flatten()
            else:
                coordinates_data = coordinates.flatten()
        else:
            coordinates_data = coordinates.flatten()

        if coordinates.dtype == np.double:
            self.DoublePointCoordinatesData = coordinates_data.tobytes()
        else:
            self.PointCoordinatesData = coordinates_data.tobytes()

        self._graphic_data = {coordinate_type: graphic_data}

        if graphic_type in (
            GraphicTypeValues.POLYGON,
            GraphicTypeValues.POLYLINE,
        ):
            # One-based index of the first point (coordinate tuple, not
            # individual coordinate value) of each annotation
            spans = [item.shape[0] for item in graphic_data]
            point_indices = np.cumsum(spans, dtype=np.uint32) + 1
            point_indices = np.concatenate([
                np.array([1], dtype=np.uint32),
                point_indices[:-1]
            ])
            self.LongPrimitivePointIndexList = point_indices.tobytes()

        if coordinate_type == AnnotationCoordinateTypeValues.SCOORD3D:
            self.AnnotationAppliesToAllZPlanes = 'NO'
        self.AnnotationAppliesToAllOpticalPaths = 'YES'

        if measurements is not None:
            self.MeasurementsSequence = []
            for i, item in enumerate(measurements):
                if not isinstance(item, Measurements):
                    raise TypeError(
                        f'Item #{i} of argument "measurements" must have '
                        'type Measurements.'
                    )
                error_message = (
                    f'The number of values of item #{i} of argument '
                    '"measurements" must match the number of annotations.'
                )
                try:
                    measured_values = item.get_values(self.NumberOfAnnotations)
                except IndexError as e:
                    raise ValueError(error_message) from e
                if len(measured_values) != self.NumberOfAnnotations:
                    # This should not occur, but safety first.
                    raise ValueError(error_message)
                self.MeasurementsSequence.append(item)

        if anatomic_regions is not None:
            checked_regions = []
            for region in anatomic_regions:
                if (
                    isinstance(region, _ModifiedCodedConcept) and not
                    isinstance(region, AnatomicRegion)
                ):
                    raise TypeError(
                        "Items of 'anatomic_regions' should not have "
                        f"type {region.__class__.__name__}."
                    )
                checked_regions.append(AnatomicRegion.from_code(region))

            self.AnatomicRegionSequence = checked_regions

        if primary_anatomic_structures is not None:
            checked_structures = []
            for structure in primary_anatomic_structures:
                if (
                    isinstance(structure, _ModifiedCodedConcept) and not
                    isinstance(structure, PrimaryAnatomicStructure)
                ):
                    raise TypeError(
                        "Items of 'primary_anatomic_structures' should not "
                        f"have type {structure.__class__.__name__}."
                    )
                checked_structures.append(
                    PrimaryAnatomicStructure.from_code(structure)
                )

            self.PrimaryAnatomicStructureSequence = checked_structures

    @property
    def label(self) -> str:
        """str: label"""
        return str(self.AnnotationGroupLabel)

    @property
    def number(self) -> int:
        """int: one-based identification number"""
        return int(self.AnnotationGroupNumber)

    @property
    def uid(self) -> UID:
        """highdicom.UID: unique identifier"""
        return UID(self.AnnotationGroupUID)

    @property
    def graphic_type(self) -> GraphicTypeValues:
        """highdicom.ann.GraphicTypeValues: graphic type"""
        return GraphicTypeValues(self.GraphicType)

    @property
    def annotated_property_category(self) -> CodedConcept:
        """highdicom.sr.CodedConcept: coded annotated property category"""
        return self.AnnotationPropertyCategoryCodeSequence[0]

    @property
    def annotated_property_type(self) -> AnnotatedPropertyType:
        """highdicom.ann.AnnotatedPropertyType: coded annotated property type
        """
        return self.AnnotationPropertyTypeCodeSequence[0]

    @property
    def algorithm_type(self) -> AnnotationGroupGenerationTypeValues:
        """highdicom.ann.AnnotationGroupGenerationTypeValues: algorithm type"""
        return AnnotationGroupGenerationTypeValues(
            self.AnnotationGroupGenerationType
        )

    @property
    def algorithm_identification(
        self
    ) -> AlgorithmIdentificationSequence | None:
        """Union[highdicom.AlgorithmIdentificationSequence, None]:
            Information useful for identification of the algorithm, if any.

        """
        if hasattr(self, 'AnnotationGroupAlgorithmIdentificationSequence'):
            return self.AnnotationGroupAlgorithmIdentificationSequence
        return None

    @property
    def anatomic_regions(self) -> list[AnatomicRegion]:
        """List[highdicom.AnatomicRegion]:
            List of anatomic regions into which the annotations fall.
            May be empty.

        """
        if not hasattr(self, 'AnatomicRegionSequence'):
            return []
        return list(self.AnatomicRegionSequence)

    @property
    def primary_anatomic_structures(self) -> list[PrimaryAnatomicStructure]:
        """List[highdicom.PrimaryAnatomicStructure]:
            List of anatomic structures the annotations represent.
            May be empty.

        """
        if not hasattr(self, 'PrimaryAnatomicStructureSequence'):
            return []
        return list(self.PrimaryAnatomicStructureSequence)

    def get_graphic_data(
        self,
        coordinate_type: str | AnnotationCoordinateTypeValues
    ) -> list[np.ndarray]:
        """Get spatial coordinates of all graphical annotations.

        Parameters
        ----------
        coordinate_type: Union[str, highdicom.ann.AnnotationCoordinateTypeValues]
            Coordinate type of annotations

        Returns
        -------
        List[numpy.ndarray]
            Two-dimensional array of floating-point values representing either
            2D or 3D spatial coordinates for each graphical annotation

        """  # noqa: E501
        coordinate_type = AnnotationCoordinateTypeValues(coordinate_type)
        if len(self._graphic_data) > 0:
            if coordinate_type not in self._graphic_data:
                raise ValueError(
                    'Graphic data is not available for Annotation Coordinate '
                    f'Type "{coordinate_type.value}".'
                )
        else:
            if coordinate_type == AnnotationCoordinateTypeValues.SCOORD:
                coordinate_dimensionality = 2
            else:
                coordinate_dimensionality = 3

            try:
                coordinates_data = self.DoublePointCoordinatesData
                coordinates_dtype = np.float64
            except AttributeError:
                coordinates_data = self.PointCoordinatesData
                coordinates_dtype = np.float32
            decoded_coordinates_data = np.frombuffer(
                coordinates_data,
                coordinates_dtype
            )

            if hasattr(self, 'CommonZCoordinateValue'):
                stored_coordinate_dimensionality = 2
            else:
                stored_coordinate_dimensionality = coordinate_dimensionality

            # Reshape array to stack of points
            decoded_coordinates_data = decoded_coordinates_data.reshape(
                -1,
                stored_coordinate_dimensionality
            )

            if hasattr(self, 'CommonZCoordinateValue'):
                # Add in a column for the shared z coordinate
                z_values = np.full(
                    shape=(decoded_coordinates_data.shape[0], 1),
                    fill_value=self.CommonZCoordinateValue,
                    dtype=coordinates_dtype
                )
                decoded_coordinates_data = np.concatenate(
                    [decoded_coordinates_data, z_values],
                    axis=1
                )

            # Split into objects down the first dimension
            graphic_type = self.graphic_type
            if graphic_type in (
                GraphicTypeValues.RECTANGLE,
                GraphicTypeValues.ELLIPSE,
            ):
                # Fixed 4 coordinates per object
                split_param: (
                    int |
                    Sequence[int]
                ) = len(decoded_coordinates_data) // 4
            elif graphic_type == GraphicTypeValues.POINT:
                # Fixed 1 coordinate per object
                split_param = len(decoded_coordinates_data)
            elif graphic_type in (
                GraphicTypeValues.POLYLINE,
                GraphicTypeValues.POLYGON,
            ):
                # Variable number of coordinates per point
                split_param = self._get_point_offsets(
                    number_of_points=len(decoded_coordinates_data),
                    stored_coordinate_dimensionality=(
                        stored_coordinate_dimensionality
                    ),
                )[1:]
            else:
                raise ValueError(
                    'Encountered unexpected graphic type '
                    f'"{graphic_type.value}".'
                )

            graphic_data = np.split(
                decoded_coordinates_data,
                indices_or_sections=split_param
            )

            self._graphic_data = {coordinate_type: graphic_data}

        return self._graphic_data[coordinate_type]

    def get_coordinates(
        self,
        annotation_number: int,
        coordinate_type: str | AnnotationCoordinateTypeValues
    ) -> np.ndarray:
        """Get spatial coordinates of a graphical annotation.

        Parameters
        ----------
        annotation_number: int
            One-based identification number of the annotation
        coordinate_type: Union[str, highdicom.ann.AnnotationCoordinateTypeValues]
            Coordinate type of annotation

        Returns
        -------
        numpy.ndarray
            Two-dimensional array of floating-point values representing either
            2D or 3D spatial coordinates of a graphical annotation

        """  # noqa: E501
        if annotation_number < 1:
            raise ValueError(
                'Parameter "annotation_number" must be an integer greater '
                ' than 1.'
            )
        graphic_data = self.get_graphic_data(coordinate_type)
        annotation_index = annotation_number - 1
        return graphic_data[annotation_index]

    @property
    def number_of_annotations(self) -> int:
        """int: Number of annotations in group"""
        return int(self.NumberOfAnnotations)

    def get_measurements(
        self,
        name: Code | CodedConcept | None = None
    ) -> tuple[
        list[CodedConcept], np.ndarray, list[CodedConcept]
    ]:
        """Get measurements.

        Parameters
        ----------
        name: Union[pydicom.sr.coding.Code, highdicom.sr.CodedConcept, None], optional
            Name by which measurements should be filtered

        Returns
        -------
        names: List[highdicom.sr.CodedConcept]
            Names of measurements
        values: numpy.ndarray
            Two-dimensional array of measurement floating point values. The
            array has shape n x m, where where *n* is the number of annotations
            and *m* is the number of measurements. The array may contain
            ``numpy.nan`` values in case a measurement is not available for a
            given annotation.
        units: List[highdicom.sr.CodedConcept]
            Units of measurements

        """  # noqa: E501
        number_of_annotations = self.number_of_annotations
        if hasattr(self, 'MeasurementsSequence'):
            values = [
                item.get_values(number_of_annotations)
                for item in self.MeasurementsSequence
                if name is None or item.name == name
            ]
            if len(values) > 0:
                value_array = np.vstack(values).T
            else:
                value_array = np.empty((number_of_annotations, 0), np.float32)
            names = [
                item.name for item in self.MeasurementsSequence
                if name is None or item.name == name
            ]
            units = [
                item.unit for item in self.MeasurementsSequence
                if name is None or item.name == name
            ]
        else:
            value_array = np.empty((number_of_annotations, 0), np.float32)
            names = []
            units = []
        return (names, value_array, units)

    def _read_point_offsets(
        self,
        number_of_points: int,
        stored_coordinate_dimensionality: int,
    ) -> tuple[np.ndarray, _PointIndexEncoding]:
        """Get offsets of the first point of each annotation.

        Values of Long Primitive Point Index List index points (coordinate
        tuples), not individual coordinate values. However, highdicom
        versions before 0.30.0 (and possibly other implementations) encoded
        the index of the first coordinate value instead.

        Parameters
        ----------
        number_of_points: int
            Total number of points (coordinate tuples) in the group
        stored_coordinate_dimensionality: int
            Number of coordinate values stored per point

        Returns
        -------
        offsets: numpy.ndarray
            One-dimensional array of zero-based offsets of the first point of
            each annotation. Legacy encodings are converted to point offsets.
        encoding: highdicom.ann.content._PointIndexEncoding
            VALID if the values can only be point indices, LEGACY if they can
            only be coordinate value indices, or AMBIGUOUS if they are valid
            under both encodings (in which case `offsets` assumes point
            indices).

        """
        offsets = np.frombuffer(
            self.LongPrimitivePointIndexList,
            dtype=np.uint32
        ).astype(np.int64) - 1

        if len(offsets) == 0 or offsets[0] != 0:
            raise ValueError(
                'Invalid Long Primitive Point Index List: first value must '
                'be 1.'
            )
        if np.any(np.diff(offsets) <= 0):
            raise ValueError(
                'Invalid Long Primitive Point Index List: values must be '
                'strictly increasing.'
            )

        divisible = np.all(offsets % stored_coordinate_dimensionality == 0)

        if offsets[-1] >= number_of_points:
            # Not a valid point index. Check whether the values index
            # coordinate values instead (legacy encoding).
            if (
                offsets[-1] <
                number_of_points * stored_coordinate_dimensionality
            ) and divisible:
                return (
                    offsets // stored_coordinate_dimensionality,
                    _PointIndexEncoding.LEGACY,
                )
            raise ValueError(
                'Invalid Long Primitive Point Index List: values exceed '
                'the number of points.'
            )

        if divisible and len(offsets) > 1:
            # Valid under both interpretations
            return offsets, _PointIndexEncoding.AMBIGUOUS

        return offsets, _PointIndexEncoding.VALID

    def _get_point_offsets(
        self,
        number_of_points: int,
        stored_coordinate_dimensionality: int,
    ) -> np.ndarray:
        """Get offsets of the first point of each annotation.

        Legacy encodings (see :meth:`_read_point_offsets`) are detected and
        decoded with a warning, where possible. Legacy values that are also
        valid point indices cannot be distinguished and are interpreted as
        point indices.

        """
        offsets, encoding = self._read_point_offsets(
            number_of_points,
            stored_coordinate_dimensionality,
        )
        if encoding == _PointIndexEncoding.LEGACY:
            warnings.warn(
                'Values of Long Primitive Point Index List appear to '
                'index individual coordinate values rather than points. '
                'This non-standard encoding was used by highdicom '
                'versions before 0.30.0. The values will be '
                'interpreted accordingly. It is recommended to correct '
                'your existing files. See https://highdicom.readthedocs.io/'
                'en/latest/release_notes.html#ann-point-index-list for '
                'more information.',
                UserWarning,
            )
        return offsets

    def _get_point_index_encoding(
        self,
        coordinate_type: AnnotationCoordinateTypeValues,
    ) -> _PointIndexEncoding | None:
        """Determine the encoding of the Long Primitive Point Index List.

        Returns None if the group does not use the list (graphic types other
        than POLYGON and POLYLINE).

        """
        if self.graphic_type not in (
            GraphicTypeValues.POLYLINE,
            GraphicTypeValues.POLYGON,
        ):
            return None
        number_of_points, dim = self._get_point_count_and_dimensionality(
            coordinate_type
        )
        return self._read_point_offsets(number_of_points, dim)[1]

    def _get_point_count_and_dimensionality(
        self,
        coordinate_type: AnnotationCoordinateTypeValues,
    ) -> tuple[int, int]:
        if (
            hasattr(self, 'CommonZCoordinateValue') or
            coordinate_type == AnnotationCoordinateTypeValues.SCOORD
        ):
            dim = 2
        else:
            dim = 3
        try:
            data = self.DoublePointCoordinatesData
            itemsize = 8
        except AttributeError:
            data = self.PointCoordinatesData
            itemsize = 4
        return len(data) // (itemsize * dim), dim

    def _convert_legacy_point_indices(
        self,
        coordinate_type: AnnotationCoordinateTypeValues,
    ) -> None:
        """Rewrite a value-based index list as a point-based one in place."""
        number_of_points, dim = self._get_point_count_and_dimensionality(
            coordinate_type
        )
        # Raw (legacy) values, converted to zero-based point offsets
        raw = np.frombuffer(
            self.LongPrimitivePointIndexList,
            dtype=np.uint32
        ).astype(np.int64) - 1
        if raw[-1] >= number_of_points * dim or np.any(raw % dim != 0):
            raise ValueError(
                'Long Primitive Point Index List cannot be interpreted as '
                'a legacy encoding.'
            )
        self.LongPrimitivePointIndexList = (
            (raw // dim) + 1
        ).astype(np.uint32).tobytes()
        self._graphic_data = {}

    @classmethod
    def from_dataset(
        cls,
        dataset: Dataset,
        copy: bool = True,
    ) -> Self:
        """Construct instance from an existing dataset.

        Parameters
        ----------
        dataset: pydicom.dataset.Dataset
            Dataset representing an item of the Annotation Group Sequence.
        copy: bool
            If True, the underlying dataset is deep-copied such that the
            original dataset remains intact. If False, this operation will
            alter the original dataset in place.

        Returns
        -------
        highdicom.ann.AnnotationGroup
            Item of the Annotation Group Sequence

        """  # noqa: E501
        if not isinstance(dataset, Dataset):
            raise TypeError(
                'Dataset must be of type pydicom.dataset.Dataset.'
            )
        check_required_attributes(
            dataset,
            module='microscopy-bulk-simple-annotations',
            base_path=['AnnotationGroupSequence'],
        )
        if copy:
            group = deepcopy(dataset)
        else:
            group = dataset
        group.__class__ = cls
        group._graphic_data = {}  # will be handled by get_graphic_data()

        group.AnnotationPropertyCategoryCodeSequence = [
            CodedConcept.from_dataset(
                group.AnnotationPropertyCategoryCodeSequence[0],
                copy=copy,
            )
        ]
        group.AnnotationPropertyTypeCodeSequence = [
            AnnotatedPropertyType.from_dataset(
                group.AnnotationPropertyTypeCodeSequence[0],
                copy=copy,
            )
        ]
        if hasattr(group, 'AnnotationGroupAlgorithmIdentificationSequence'):
            group.AnnotationGroupAlgorithmIdentificationSequence = \
                AlgorithmIdentificationSequence.from_sequence(
                    group.AnnotationGroupAlgorithmIdentificationSequence,
                    copy=copy,
                )
        if hasattr(group, 'MeasurementsSequence'):
            group.MeasurementsSequence = [
                Measurements.from_dataset(ds, copy=copy)
                for ds in group.MeasurementsSequence
            ]
        if hasattr(group, 'AnatomicRegionSequence'):
            group.AnatomicRegionSequence = [
                AnatomicRegion.from_dataset(ds, copy=copy)
                for ds in group.AnatomicRegionSequence
            ]
        if hasattr(group, 'PrimaryAnatomicStructureSequence'):
            group.PrimaryAnatomicStructureSequence = [
                PrimaryAnatomicStructure.from_dataset(ds, copy=copy)
                for ds in group.PrimaryAnatomicStructureSequence
            ]

        return cast(Self, group)
