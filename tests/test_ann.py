import unittest
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from packaging.version import Version
from pydicom.dataset import Dataset
from pydicom.filereader import dcmread
from pydicom.sr.codedict import codes
from pydicom.sr.coding import Code

from highdicom import AnatomicRegion, PrimaryAnatomicStructure
from highdicom.ann.content import (
    AnnotatedPropertyType,
    AnnotationGroup,
    Measurements,
)
from highdicom.ann.enum import (
    AnnotationCoordinateTypeValues,
    AnnotationGroupGenerationTypeValues,
    GraphicTypeValues,
)
from highdicom.ann.sop import MicroscopyBulkSimpleAnnotations, annread
from highdicom.content import AlgorithmIdentificationSequence
from highdicom.color import CIELabColor
from highdicom.sr.coding import CodedConcept
from highdicom.uid import UID
from highdicom.version import __version__

from tests.utils import write_and_read_dataset


class TestMeasurements(unittest.TestCase):

    def test_construction(self):
        name = codes.SCT.Area
        num_total = 10
        missing_indices = np.array([1, 3, 6, 7])
        values = np.random.random((num_total, ))
        values[missing_indices] = np.nan
        unit = codes.UCUM.SquareMicrometer
        measurements = Measurements(
            name=name,
            values=values,
            unit=unit
        )

        assert measurements.name == name
        assert measurements.unit == unit
        np.testing.assert_allclose(
            measurements.get_values(num_total),
            values
        )

        assert measurements.ConceptNameCodeSequence[0] == name
        assert measurements.MeasurementUnitsCodeSequence[0] == unit
        item = measurements.MeasurementValuesSequence[0]
        num_stored = len(values) - len(missing_indices)
        stored_indices = np.setdiff1d(np.arange(num_total), missing_indices)
        retrieved_values = np.frombuffer(item.FloatingPointValues, np.float32)
        retrieved_indices = np.frombuffer(item.AnnotationIndexList, np.int32)
        assert len(retrieved_values) == num_stored
        assert len(retrieved_indices) == num_stored
        np.testing.assert_array_equal(
            retrieved_indices,
            stored_indices + 1
        )
        np.testing.assert_allclose(
            retrieved_values,
            values[stored_indices]
        )

    def test_construction_missing_name(self):
        with pytest.raises(TypeError):
            Measurements(
                values=np.ones((10, ), dtype=np.float32),
                unit=codes.UCUM.Millimeter
            )

    def test_construction_missing_unit(self):
        with pytest.raises(TypeError):
            Measurements(
                name=codes.SCT.Diameter,
                values=np.ones((10, ), dtype=np.float32),
            )

    def test_construction_missing_values(self):
        with pytest.raises(TypeError):
            Measurements(
                name=codes.SCT.Diameter,
                unit=codes.UCUM.Millimeter
            )

    def test_construction_all_values_nan(self):
        with pytest.raises(ValueError, match='at least one value'):
            Measurements(
                name=codes.SCT.Area,
                values=np.array([np.nan, np.nan]),
                unit=codes.UCUM.SquareMicrometer
            )

    def test_get_values_empty_after_read(self):
        # As written by highdicom 0.29.1 and earlier for a measurement that
        # was missing for every annotation. This is not standards-compliant,
        # since Floating Point Values is a Type 1 attribute.
        dataset = Dataset()
        name = Dataset()
        name.CodeValue = '42798000'
        name.CodingSchemeDesignator = 'SCT'
        name.CodeMeaning = 'Area'
        dataset.ConceptNameCodeSequence = [name]
        unit = Dataset()
        unit.CodeValue = 'um2'
        unit.CodingSchemeDesignator = 'UCUM'
        unit.CodeMeaning = 'Square micrometer'
        dataset.MeasurementUnitsCodeSequence = [unit]
        measurement_values = Dataset()
        measurement_values.FloatingPointValues = b''
        measurement_values.AnnotationIndexList = b''
        dataset.MeasurementValuesSequence = [measurement_values]
        dataset = write_and_read_dataset(dataset)

        measurements = Measurements.from_dataset(dataset)

        with pytest.warns(UserWarning, match='not standard-compliant'):
            values = measurements.get_values(2)
        assert values.shape == (2, )
        assert np.all(np.isnan(values))

    def test_alternative_construction_from_dataset(self):
        dataset = Dataset()
        name = Dataset()
        name.CodeValue = '81827009'
        name.CodingSchemeDesignator = 'SCT'
        name.CodeMeaning = 'Diameter'
        dataset.ConceptNameCodeSequence = [name]
        unit = Dataset()
        unit.CodeValue = 'mm'
        unit.CodingSchemeDesignator = 'UCUM'
        unit.CodeMeaning = 'Millimeter'
        dataset.MeasurementUnitsCodeSequence = [unit]
        values = np.array([1.4, 1.2, 0.5], np.float32)
        index = np.array([1, 2, 3], np.int32)
        measurement_values = Dataset()
        measurement_values.FloatingPointValues = values.tobytes()
        measurement_values.AnnotationIndexList = index.tobytes()
        dataset.MeasurementValuesSequence = [measurement_values]

        measurements = Measurements.from_dataset(dataset)

        assert measurements.name == CodedConcept.from_dataset(name)
        assert measurements.unit == CodedConcept.from_dataset(unit)
        np.testing.assert_allclose(measurements.get_values(3), values)


class TestAnnotationGroup(unittest.TestCase):

    def setUp(self):
        super().setUp()
        self._property_category = Code(
            '91723000',
            'SCT',
            'Anatomical Structure'
        )
        self._property_type = Code(
            '4421005',
            'SCT',
            'Cell'
        )
        self._algorithm_type = AnnotationGroupGenerationTypeValues.AUTOMATIC
        self._algorithm_identification = AlgorithmIdentificationSequence(
            name='test',
            family=codes.DCM.ArtificialIntelligence,
            version='1.0'
        )
        self._anatomic_region = codes.SCT.Thorax
        self._anatomic_structure = codes.SCT.Lung

    def test_construction(self):
        number = 1
        label = 'first'
        uid = UID()
        graphic_type = GraphicTypeValues.POLYGON
        graphic_data = [
            np.array([
                [1.0, 1.0, 0.0],
                [0.5, 3.0, 0.0],
                [1.0, 3.0, 0.0],
            ]),
            np.array([
                [1.0, 1.0, 0.0],
                [1.0, 2.0, 0.0],
                [2.0, 2.0, 0.0],
                [2.0, 1.0, 0.0],
            ]),
        ]

        measurement_values = np.array([[0.5], [1.0]])
        measurement_names = [codes.SCT.Area]
        measurement_units = [codes.UCUM.SquareMicrometer]
        measurements = [
            Measurements(
                name=measurement_names[0],
                unit=measurement_units[0],
                values=measurement_values
            ),
        ]

        color = CIELabColor(40.0, 50.0, 6.0)

        group = AnnotationGroup(
            number=number,
            uid=uid,
            label=label,
            annotated_property_category=self._property_category,
            annotated_property_type=self._property_type,
            graphic_type=graphic_type,
            graphic_data=graphic_data,
            algorithm_type=self._algorithm_type,
            algorithm_identification=self._algorithm_identification,
            measurements=measurements,
            description='annotation',
            anatomic_regions=[self._anatomic_region],
            primary_anatomic_structures=[self._anatomic_structure],
            display_color=color,
        )

        assert group.graphic_type == graphic_type
        assert group.annotated_property_category == self._property_category
        assert group.annotated_property_type == self._property_type
        assert group.algorithm_type == self._algorithm_type
        assert group.algorithm_identification == self._algorithm_identification
        assert group.anatomic_regions[0] == self._anatomic_region
        assert len(group.PrimaryAnatomicStructureSequence) == 1
        assert group.primary_anatomic_structures[0] == self._anatomic_structure
        assert group.CommonZCoordinateValue == 0.0
        assert hasattr(group, 'AnnotationAppliesToAllZPlanes')

        decoded_graphic_data = group.get_graphic_data(coordinate_type='3D')
        assert len(decoded_graphic_data) == len(graphic_data)
        for i in range(len(decoded_graphic_data)):
            np.testing.assert_allclose(
                decoded_graphic_data[i],
                graphic_data[i]
            )
        np.testing.assert_allclose(
            group.get_coordinates(annotation_number=1, coordinate_type='3D'),
            graphic_data[0]
        )
        np.testing.assert_allclose(
            group.get_coordinates(annotation_number=2, coordinate_type='3D'),
            graphic_data[1]
        )

        names, values, units = group.get_measurements()
        assert len(names) == 1
        assert names[0] == measurement_names[0]
        assert len(units) == 1
        assert units[0] == measurement_units[0]
        assert values.dtype == np.float32
        assert values.shape == (2, 1)
        np.testing.assert_allclose(values, measurement_values)

        names, values, units = group.get_measurements(
            name=measurement_names[0]
        )
        assert len(names) == 1
        assert names[0] == measurement_names[0]
        assert len(units) == 1
        assert units[0] == measurement_units[0]
        assert values.dtype == np.float32
        assert values.shape == (2, 1)
        np.testing.assert_allclose(values, measurement_values)

        names, values, units = group.get_measurements(
            name=codes.SCT.Volume
        )
        assert names == []
        assert units == []
        assert values.size == 0
        assert values.dtype == np.float32
        assert values.shape == (2, 0)
        assert group.RecommendedDisplayCIELabValue == list(color.value)

    def test_construction_2d(self):
        number = 1
        label = 'first'
        uid = UID()
        graphic_type = GraphicTypeValues.POLYGON
        graphic_data = [
            np.array([
                [1.0, 1.0],
                [0.5, 3.0],
                [1.0, 3.0],
            ]),
            np.array([
                [1.0, 1.0],
                [1.0, 2.0],
                [2.0, 2.0],
                [2.0, 1.0],
            ]),
        ]

        measurement_values = np.array([[0.5], [1.0]])
        measurement_names = [codes.SCT.Area]
        measurement_units = [codes.UCUM.SquareMicrometer]
        measurements = [
            Measurements(
                name=measurement_names[0],
                unit=measurement_units[0],
                values=measurement_values
            ),
        ]

        group = AnnotationGroup(
            number=number,
            uid=uid,
            label=label,
            annotated_property_category=self._property_category,
            annotated_property_type=self._property_type,
            graphic_type=graphic_type,
            graphic_data=graphic_data,
            algorithm_type=self._algorithm_type,
            algorithm_identification=self._algorithm_identification,
            measurements=measurements,
            description='annotation',
            anatomic_regions=[self._anatomic_region],
            primary_anatomic_structures=[self._anatomic_structure]
        )

        assert group.graphic_type == graphic_type
        assert group.annotated_property_category == self._property_category
        assert group.annotated_property_type == self._property_type
        assert group.algorithm_type == self._algorithm_type
        assert group.algorithm_identification == self._algorithm_identification
        assert group.anatomic_regions[0] == self._anatomic_region
        assert len(group.PrimaryAnatomicStructureSequence) == 1
        assert group.primary_anatomic_structures[0] == self._anatomic_structure
        assert not hasattr(group, 'CommonZCoordinateValue')
        assert not hasattr(group, 'AnnotationAppliesToAllZPlanes')

        decoded_graphic_data = group.get_graphic_data(coordinate_type='2D')
        assert len(decoded_graphic_data) == len(graphic_data)
        for i in range(len(decoded_graphic_data)):
            np.testing.assert_allclose(
                decoded_graphic_data[i],
                graphic_data[i]
            )
        np.testing.assert_allclose(
            group.get_coordinates(annotation_number=1, coordinate_type='2D'),
            graphic_data[0]
        )
        np.testing.assert_allclose(
            group.get_coordinates(annotation_number=2, coordinate_type='2D'),
            graphic_data[1]
        )

        names, values, units = group.get_measurements()
        assert len(names) == 1
        assert names[0] == measurement_names[0]
        assert len(units) == 1
        assert units[0] == measurement_units[0]
        assert values.dtype == np.float32
        assert values.shape == (2, 1)
        np.testing.assert_allclose(values, measurement_values)

        names, values, units = group.get_measurements(
            name=measurement_names[0]
        )
        assert len(names) == 1
        assert names[0] == measurement_names[0]
        assert len(units) == 1
        assert units[0] == measurement_units[0]
        assert values.dtype == np.float32
        assert values.shape == (2, 1)
        np.testing.assert_allclose(values, measurement_values)

        names, values, units = group.get_measurements(
            name=codes.SCT.Volume
        )
        assert names == []
        assert units == []
        assert values.size == 0
        assert values.dtype == np.float32
        assert values.shape == (2, 0)

    def test_alternative_construction_from_dataset(self):
        coordinates_data = np.array(
            [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            dtype=np.double
        )
        dataset = Dataset()
        dataset.AnnotationGroupNumber = 1
        dataset.AnnotationGroupUID = str(UID())
        dataset.AnnotationGroupLabel = 'one'
        dataset.AnnotationGroupDescription = 'first group'
        dataset.AnnotationGroupGenerationType = 'MANUAL'
        annotated_category = Dataset()
        annotated_category.CodeValue = '91723000'
        annotated_category.CodingSchemeDesignator = 'SCT'
        annotated_category.CodeMeaning = 'Anatomical Structure'
        dataset.AnnotationPropertyCategoryCodeSequence = [annotated_category]
        annotated_type = Dataset()
        annotated_type.CodeValue = '4421005'
        annotated_type.CodingSchemeDesignator = 'SCT'
        annotated_type.CodeMeaning = 'Cell'
        dataset.AnnotationPropertyTypeCodeSequence = [annotated_type]
        dataset.NumberOfAnnotations = 3
        dataset.GraphicType = 'POINT'
        dataset.DoublePointCoordinatesData = coordinates_data.tobytes()
        dataset.AnnotationAppliesToAllZPlanes = 'NO'
        dataset.AnnotationAppliesToAllOpticalPaths = 'YES'

        group = AnnotationGroup.from_dataset(dataset)
        assert isinstance(group, AnnotationGroup)
        assert isinstance(group.graphic_type, GraphicTypeValues)
        assert isinstance(
            group.algorithm_type,
            AnnotationGroupGenerationTypeValues
        )
        assert group.algorithm_identification is None
        assert isinstance(group.annotated_property_category, CodedConcept)
        assert isinstance(group.annotated_property_type, CodedConcept)
        assert isinstance(group.annotated_property_type, AnnotatedPropertyType)

        graphic_data = group.get_graphic_data(
            coordinate_type=AnnotationCoordinateTypeValues.SCOORD
        )
        assert isinstance(graphic_data, list)
        assert len(graphic_data) == 3
        assert graphic_data[0].dtype == np.double
        assert graphic_data[0].shape[1] == 2
        assert graphic_data[0].shape[0] == 1
        assert np.array_equal(
            graphic_data[0],
            np.array([[1.0, 1.0]], dtype=np.double)
        )

        names, values, units = group.get_measurements()
        assert names == []
        assert units == []
        assert values.size == 0
        assert values.dtype == np.float32
        assert values.shape == (3, 0)

    def _make_group(self, **kwargs):
        args = dict(
            number=1,
            uid=UID(),
            label='group',
            annotated_property_category=self._property_category,
            annotated_property_type=self._property_type,
            graphic_type=GraphicTypeValues.POINT,
            graphic_data=[np.array([[1.0, 2.0, 0.0]])],
            algorithm_type=self._algorithm_type,
            algorithm_identification=self._algorithm_identification,
        )
        args.update(kwargs)
        return AnnotationGroup(**args)

    def test_modified_codes_plain_codes_converted(self):
        group = self._make_group(
            anatomic_regions=[self._anatomic_region],
            primary_anatomic_structures=[self._anatomic_structure],
        )
        assert isinstance(group.annotated_property_type, AnnotatedPropertyType)
        assert group.annotated_property_type.modifiers == ()
        assert isinstance(group.anatomic_regions[0], AnatomicRegion)
        assert isinstance(
            group.primary_anatomic_structures[0], PrimaryAnatomicStructure
        )
        assert group.annotated_property_type == self._property_type

    def test_modified_codes_with_modifiers(self):
        group = self._make_group(
            annotated_property_type=AnnotatedPropertyType(
                self._property_type, modifiers=[codes.SCT.Left]
            ),
            anatomic_regions=[
                AnatomicRegion(codes.SCT.Thorax, modifiers=[codes.SCT.Right]),
                codes.SCT.Abdomen,
            ],
            primary_anatomic_structures=[
                PrimaryAnatomicStructure(
                    codes.SCT.Lung, modifiers=[codes.SCT.Left]
                ),
            ],
        )
        ptype = group.annotated_property_type
        assert ptype.modifiers == (codes.SCT.Left, )
        assert ptype.unmodified == self._property_type
        assert len(
            group.AnnotationPropertyTypeCodeSequence[0]
            .AnnotationPropertyTypeModifierCodeSequence
        ) == 1
        assert group.anatomic_regions[0].modifiers == (codes.SCT.Right, )
        assert group.anatomic_regions[1].modifiers == ()
        assert len(
            group.AnatomicRegionSequence[0].AnatomicRegionModifierSequence
        ) == 1
        assert group.primary_anatomic_structures[0].modifiers == (
            codes.SCT.Left,
        )

    def test_modified_codes_wrong_types(self):
        with pytest.raises(TypeError):
            self._make_group(
                annotated_property_category=AnnotatedPropertyType(
                    self._property_category
                )
            )
        with pytest.raises(TypeError):
            self._make_group(
                annotated_property_type=AnatomicRegion(self._property_type)
            )
        with pytest.raises(TypeError):
            self._make_group(
                anatomic_regions=[PrimaryAnatomicStructure(codes.SCT.Lung)]
            )
        with pytest.raises(TypeError):
            self._make_group(
                primary_anatomic_structures=[AnatomicRegion(codes.SCT.Lung)]
            )

    def test_modified_codes_from_dataset_round_trip(self):
        group = self._make_group(
            annotated_property_type=AnnotatedPropertyType(
                self._property_type, modifiers=[codes.SCT.Left]
            ),
            anatomic_regions=[
                AnatomicRegion(codes.SCT.Thorax, modifiers=[codes.SCT.Right]),
            ],
            primary_anatomic_structures=[
                PrimaryAnatomicStructure(
                    codes.SCT.Lung, modifiers=[codes.SCT.Left]
                ),
            ],
        )
        ds = Dataset()
        ds.AnnotationGroupSequence = [group]
        ds = write_and_read_dataset(ds)
        read = AnnotationGroup.from_dataset(ds.AnnotationGroupSequence[0])

        assert isinstance(read.annotated_property_type, AnnotatedPropertyType)
        assert read.annotated_property_type.modifiers == (codes.SCT.Left, )
        assert isinstance(read.anatomic_regions[0], AnatomicRegion)
        assert read.anatomic_regions[0].modifiers == (codes.SCT.Right, )
        assert isinstance(
            read.primary_anatomic_structures[0], PrimaryAnatomicStructure
        )
        assert read.primary_anatomic_structures[0].modifiers == (
            codes.SCT.Left,
        )

    def test_alternative_construction_from_dataset_missing_attributes(self):
        dataset = Dataset()
        with pytest.raises(AttributeError):
            AnnotationGroup.from_dataset(dataset)

    def test_construction_graphic_data_types(self):
        graphic_data = [
            np.array([[10.0, 20.0]]),
            np.array([[100.0, 200.0]]),
        ]
        for dtype, stored_dtype in [
            (np.int64, np.float32),
            (np.float16, np.float32),
            (np.float32, np.float32),
            (np.float64, np.float64),
        ]:
            with self.subTest(dtype=dtype):
                group = AnnotationGroup(
                    number=1,
                    uid=UID(),
                    label='first',
                    annotated_property_category=codes.SCT.AnatomicalStructure,
                    annotated_property_type=codes.SCT.Cell,
                    algorithm_type=AnnotationGroupGenerationTypeValues.MANUAL,
                    graphic_type=GraphicTypeValues.POINT,
                    graphic_data=[item.astype(dtype) for item in graphic_data],
                )

                # Decode the stored values rather than the original arrays
                parsed_group = AnnotationGroup.from_dataset(group)
                decoded = parsed_group.get_graphic_data(coordinate_type='2D')
                assert len(decoded) == len(graphic_data)
                for item, expected in zip(decoded, graphic_data):
                    assert item.dtype == stored_dtype
                    np.testing.assert_array_equal(item, expected)

    def test_construction_unsupported_graphic_data_types(self):
        unsupported_dtypes = [np.bool_, np.complex64]
        if np.dtype(np.longdouble).itemsize > 8:
            # On some platforms, this is the same as np.float64
            unsupported_dtypes.append(np.longdouble)

        for dtype in unsupported_dtypes:
            with self.subTest(dtype=dtype):
                with pytest.raises(TypeError, match='Got data type'):
                    AnnotationGroup(
                        number=1,
                        uid=UID(),
                        label='first',
                        annotated_property_category=(
                            codes.SCT.AnatomicalStructure
                        ),
                        annotated_property_type=codes.SCT.Cell,
                        algorithm_type=(
                            AnnotationGroupGenerationTypeValues.MANUAL
                        ),
                        graphic_type=GraphicTypeValues.POINT,
                        graphic_data=[np.array([[10, 20]], dtype=dtype)],
                    )

    def test_construction_with_wrong_graphic_data_point(self):
        with pytest.raises(ValueError):
            AnnotationGroup(
                number=1,
                uid=UID(),
                label='foo',
                annotated_property_category=self._property_category,
                annotated_property_type=self._property_type,
                graphic_type=GraphicTypeValues.POINT,
                graphic_data=[
                    np.array([
                        [1.0, 1.0, 0.0],
                        [0.5, 3.0, 0.0],
                        [1.0, 3.0, 0.0],
                    ]),
                    np.array([
                        [1.0, 1.0, 0.0],
                        [1.0, 2.0, 0.0],
                        [2.0, 2.0, 0.0],
                        [2.0, 1.0, 0.0],
                    ]),
                ],
                algorithm_type=self._algorithm_type,
                algorithm_identification=self._algorithm_identification,
                description='annotation'
            )

    def test_construction_with_wrong_graphic_data_polygon(self):
        with pytest.raises(ValueError):
            AnnotationGroup(
                number=1,
                uid=UID(),
                label='foo',
                annotated_property_category=self._property_category,
                annotated_property_type=self._property_type,
                graphic_type=GraphicTypeValues.POLYGON,
                graphic_data=[
                    np.array([
                        [1.0, 1.0, 0.0],
                        [0.5, 3.0, 0.0],
                    ]),
                    np.array([
                        [1.0, 1.0, 0.0],
                        [1.0, 2.0, 0.0],
                        [2.0, 2.0, 0.0],
                        [2.0, 1.0, 0.0],
                    ]),
                ],
                algorithm_type=self._algorithm_type,
                algorithm_identification=self._algorithm_identification,
                description='annotation'
            )

    def test_construction_with_wrong_graphic_data_rectangle(self):
        with pytest.raises(ValueError):
            AnnotationGroup(
                number=1,
                uid=UID(),
                label='foo',
                annotated_property_category=self._property_category,
                annotated_property_type=self._property_type,
                graphic_type=GraphicTypeValues.RECTANGLE,
                graphic_data=[
                    np.array([
                        [1.0, 1.0, 0.0],
                        [0.5, 3.0, 0.0],
                        [1.0, 3.0, 0.0],
                    ]),
                    np.array([
                        [1.0, 1.0, 0.0],
                        [1.0, 2.0, 0.0],
                        [2.0, 2.0, 0.0],
                        [2.0, 1.0, 0.0],
                    ]),
                ],
                algorithm_type=self._algorithm_type,
                algorithm_identification=self._algorithm_identification,
                description='annotation'
            )


class TestAnnotationGroupPointIndexList:

    # First annotation has 4 points, second has 3 points
    _graphic_data_2d = [
        np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]),
        np.array([[20.0, 20.0], [30.0, 20.0], [25.0, 30.0]]),
    ]
    _graphic_data_3d_common_z = [
        np.array([
            [0.0, 0.0, 5.0],
            [10.0, 0.0, 5.0],
            [10.0, 10.0, 5.0],
            [0.0, 10.0, 5.0],
        ]),
        np.array([[20.0, 20.0, 5.0], [30.0, 20.0, 5.0], [25.0, 30.0, 5.0]]),
    ]
    _graphic_data_3d = [
        np.array([
            [0.0, 0.0, 1.0],
            [10.0, 0.0, 2.0],
            [10.0, 10.0, 3.0],
            [0.0, 10.0, 4.0],
        ]),
        np.array([[20.0, 20.0, 1.0], [30.0, 20.0, 1.0], [25.0, 30.0, 1.0]]),
    ]

    @staticmethod
    def _create_group(graphic_data, graphic_type=GraphicTypeValues.POLYGON):
        return AnnotationGroup(
            number=1,
            uid=UID(),
            label='foo',
            annotated_property_category=codes.SCT.MorphologicallyAbnormalStructure,  # noqa: E501
            annotated_property_type=codes.SCT.Neoplasm,
            graphic_type=graphic_type,
            graphic_data=graphic_data,
            algorithm_type=AnnotationGroupGenerationTypeValues.MANUAL,
        )

    @staticmethod
    def _reread(group):
        return AnnotationGroup.from_dataset(Dataset(group))

    @pytest.mark.parametrize(
        'graphic_data,coordinate_type,stored_dimensionality',
        [
            (_graphic_data_2d, '2D', 2),
            (_graphic_data_3d_common_z, '3D', 2),
            (_graphic_data_3d, '3D', 3),
        ]
    )
    @pytest.mark.parametrize(
        'graphic_type',
        [GraphicTypeValues.POLYGON, GraphicTypeValues.POLYLINE]
    )
    def test_encoding(
        self,
        graphic_data,
        coordinate_type,
        stored_dimensionality,
        graphic_type,
    ):
        group = self._create_group(graphic_data, graphic_type)

        # Values index points (coordinate tuples), not coordinate values,
        # irrespective of the number of values stored per point
        point_indices = np.frombuffer(
            group.LongPrimitivePointIndexList,
            dtype=np.int32
        )
        np.testing.assert_array_equal(point_indices, [1, 5])

        coordinates = np.frombuffer(
            group.DoublePointCoordinatesData,
            dtype=np.float64
        )
        assert coordinates.size == 7 * stored_dimensionality

        decoded = self._reread(group).get_graphic_data(coordinate_type)
        assert len(decoded) == len(graphic_data)
        for retrieved, expected in zip(decoded, graphic_data):
            np.testing.assert_array_equal(retrieved, expected)

    @pytest.mark.parametrize(
        'graphic_data,coordinate_type,legacy_point_indices',
        [
            (_graphic_data_2d, '2D', [1, 9]),
            (_graphic_data_3d_common_z, '3D', [1, 9]),
            (_graphic_data_3d, '3D', [1, 13]),
        ]
    )
    def test_decoding_legacy_encoding(
        self,
        graphic_data,
        coordinate_type,
        legacy_point_indices,
    ):
        group = self._create_group(graphic_data)
        group.LongPrimitivePointIndexList = np.array(
            legacy_point_indices,
            dtype=np.int32
        ).tobytes()

        with pytest.warns(UserWarning, match='Long Primitive Point Index'):
            decoded = self._reread(group).get_graphic_data(coordinate_type)

        assert len(decoded) == len(graphic_data)
        for retrieved, expected in zip(decoded, graphic_data):
            np.testing.assert_array_equal(retrieved, expected)

    @pytest.mark.parametrize(
        'point_indices',
        [
            [2, 5],   # does not start at 1
            [1, 1],   # not strictly increasing
            [1, 8],   # neither a valid point index nor value index
            [1, 15],  # exceeds number of values
        ]
    )
    def test_decoding_invalid(self, point_indices):
        group = self._create_group(self._graphic_data_2d)
        group.LongPrimitivePointIndexList = np.array(
            point_indices,
            dtype=np.int32
        ).tobytes()

        with pytest.raises(ValueError, match='Long Primitive Point Index'):
            self._reread(group).get_graphic_data('2D')


class TestMicroscopyBulkSimpleAnnotations:

    @pytest.fixture(autouse=True)
    def setUp(self):
        file_path = Path(__file__)
        data_dir = file_path.parent.parent.joinpath('data')
        self._sm_image = dcmread(
            str(data_dir.joinpath('test_files', 'sm_image.dcm'))
        )

    @staticmethod
    @pytest.fixture(
        params=[
            AnnotationCoordinateTypeValues.SCOORD,
            AnnotationCoordinateTypeValues.SCOORD3D,
        ]
    )
    def annotation_coordinate_type(request):
        return request.param

    def test_construction(self, annotation_coordinate_type):
        property_category = Code('91723000', 'SCT', 'Anatomical Structure')
        algorithm_type = AnnotationGroupGenerationTypeValues.AUTOMATIC
        algorithm_identification = AlgorithmIdentificationSequence(
            name='test',
            family=codes.DCM.ArtificialIntelligence,
            version='1.0'
        )

        first_property_type = Code('4421005', 'SCT', 'Cell')
        first_label = 'cells'
        first_uid = UID()
        first_graphic_type = GraphicTypeValues.POLYGON

        second_property_type = Code('84640000', 'SCT', 'Nucleus')
        second_label = 'nuclei'
        second_uid = UID()
        second_graphic_type = GraphicTypeValues.POINT

        if annotation_coordinate_type == AnnotationCoordinateTypeValues.SCOORD:
            first_graphic_data = [
                np.array([
                    [1.0, 1.0],
                    [0.5, 3.0],
                    [1.0, 3.0],
                ]),
                np.array([
                    [1.0, 1.0],
                    [1.0, 2.0],
                    [2.0, 2.0],
                    [2.0, 1.0],
                ]),
            ]
            second_graphic_data = [
                np.array([[0.84, 2.34]]),
                np.array([[1.5, 1.5]]),
            ]
        else:
            first_graphic_data = [
                np.array([
                    [1.0, 1.0, 0.0],
                    [0.5, 3.0, 0.0],
                    [1.0, 3.0, 0.0],
                ]),
                np.array([
                    [1.0, 1.0, 0.0],
                    [1.0, 2.0, 0.0],
                    [2.0, 2.0, 0.0],
                    [2.0, 1.0, 0.0],
                ]),
            ]
            second_graphic_data = [
                np.array([[0.84, 2.34, 0.0]]),
                np.array([[1.5, 1.5, 0.0]]),
            ]

        groups = [
            AnnotationGroup(
                number=1,
                uid=first_uid,
                label=first_label,
                annotated_property_category=property_category,
                annotated_property_type=first_property_type,
                graphic_type=first_graphic_type,
                graphic_data=first_graphic_data,
                algorithm_type=algorithm_type,
                algorithm_identification=algorithm_identification,
                description='first group'
            ),
            AnnotationGroup(
                number=2,
                uid=second_uid,
                label=second_label,
                annotated_property_category=property_category,
                annotated_property_type=second_property_type,
                graphic_type=second_graphic_type,
                graphic_data=second_graphic_data,
                algorithm_type=algorithm_type,
                algorithm_identification=algorithm_identification,
                description='second group'
            ),
        ]
        annotations = MicroscopyBulkSimpleAnnotations(
            source_images=[self._sm_image],
            annotation_coordinate_type=annotation_coordinate_type,
            annotation_groups=groups,
            series_instance_uid=UID(),
            series_number=2,
            sop_instance_uid=UID(),
            instance_number=1,
            manufacturer='highdicom',
            manufacturer_model_name='test',
            software_versions='0.1.0rc',
            device_serial_number='XYZ'
        )

        dataset = write_and_read_dataset(annotations)

        annotations_read = MicroscopyBulkSimpleAnnotations.from_dataset(dataset)
        assert isinstance(annotations_read, MicroscopyBulkSimpleAnnotations)

        with BytesIO() as fp:
            annotations.save_as(fp)
            fp.seek(0)
            annotations = annread(fp)

        assert isinstance(
            annotations.annotation_coordinate_type,
            AnnotationCoordinateTypeValues
        )
        assert (
            annotations.annotation_coordinate_type ==
            annotation_coordinate_type
        )

        retrieved_groups = annotations.get_annotation_groups()
        assert len(retrieved_groups) == 2

        first_retrieved_group = retrieved_groups[0]
        first_retrieved_graphic_data = first_retrieved_group.get_graphic_data(
            coordinate_type=annotation_coordinate_type
        )
        assert len(first_retrieved_graphic_data) == len(first_graphic_data)
        for i in range(len(first_retrieved_graphic_data)):
            np.testing.assert_allclose(
                first_retrieved_graphic_data[i],
                first_graphic_data[i]
            )

        second_retrieved_group = retrieved_groups[1]
        second_retrieved_graphic_data = second_retrieved_group.get_graphic_data(
            coordinate_type=annotation_coordinate_type
        )
        assert len(second_retrieved_graphic_data) == len(second_graphic_data)
        for i in range(len(second_retrieved_graphic_data)):
            np.testing.assert_allclose(
                second_retrieved_graphic_data[i],
                second_graphic_data[i]
            )

        kw = 'CommonZCoordinateValue'
        first_group_has_common_z = hasattr(first_retrieved_group, kw)
        second_group_has_common_z = hasattr(second_retrieved_group, kw)
        if annotation_coordinate_type.value == '2D':
            assert not first_group_has_common_z
            assert not second_group_has_common_z
        else:
            assert first_group_has_common_z
            assert second_group_has_common_z

        retrieved_groups = annotations.get_annotation_groups(
            graphic_type=GraphicTypeValues.POINT
        )
        assert len(retrieved_groups) == 1

        retrieved_groups = annotations.get_annotation_groups(
            graphic_type=GraphicTypeValues.POLYGON
        )
        assert len(retrieved_groups) == 1

        retrieved_groups = annotations.get_annotation_groups(
            graphic_type=second_graphic_type,
            annotated_property_type=first_property_type
        )
        assert len(retrieved_groups) == 0

        retrieved_groups = annotations.get_annotation_groups(
            graphic_type=first_graphic_type,
            annotated_property_type=first_property_type
        )
        assert len(retrieved_groups) == 1

        retrieved_group = annotations.get_annotation_group(number=1)
        assert isinstance(retrieved_group, AnnotationGroup)
        assert retrieved_group.number == 1
        assert retrieved_group.label == first_label

        retrieved_group = annotations.get_annotation_group(uid=first_uid)
        assert isinstance(retrieved_group, AnnotationGroup)
        assert retrieved_group.number == 1
        assert retrieved_group.label == first_label

    def _modified_type_annotations(self):
        """Annotations with groups whose property types have modifiers.

        Group 1: Cell (no modifiers)
        Group 2: Cell + Left
        Group 3: Cell + Left + Posterior
        Group 4: Nucleus + Left
        """
        category = Code('91723000', 'SCT', 'Anatomical Structure')
        cell = Code('4421005', 'SCT', 'Cell')
        nucleus = Code('84640000', 'SCT', 'Nucleus')
        types = [
            cell,
            AnnotatedPropertyType(cell, modifiers=[codes.SCT.Left]),
            AnnotatedPropertyType(
                cell, modifiers=[codes.SCT.Left, codes.SCT.Posterior]
            ),
            AnnotatedPropertyType(nucleus, modifiers=[codes.SCT.Left]),
        ]
        groups = [
            AnnotationGroup(
                number=i + 1,
                uid=UID(),
                label=f'group{i + 1}',
                annotated_property_category=category,
                annotated_property_type=ptype,
                graphic_type=GraphicTypeValues.POINT,
                graphic_data=[np.array([[1.0, 2.0]])],
                algorithm_type=AnnotationGroupGenerationTypeValues.MANUAL,
            )
            for i, ptype in enumerate(types)
        ]
        annotations = MicroscopyBulkSimpleAnnotations(
            source_images=[self._sm_image],
            annotation_coordinate_type=AnnotationCoordinateTypeValues.SCOORD,
            annotation_groups=groups,
            series_instance_uid=UID(),
            series_number=2,
            sop_instance_uid=UID(),
            instance_number=1,
            manufacturer='highdicom',
            manufacturer_model_name='test',
            software_versions='0.1.0rc',
            device_serial_number='XYZ'
        )
        # Round trip so that parsing is covered too
        with BytesIO() as fp:
            annotations.save_as(fp)
            fp.seek(0)
            return annread(fp)

    @staticmethod
    def _numbers(groups):
        return [g.number for g in groups]

    def test_get_annotation_groups_plain_code_ignores_modifiers(self):
        annotations = self._modified_type_annotations()
        for query in [
            codes.SCT.Cell,
            CodedConcept.from_code(codes.SCT.Cell),
        ]:
            groups = annotations.get_annotation_groups(
                annotated_property_type=query
            )
            assert self._numbers(groups) == [1, 2, 3]

        groups = annotations.get_annotation_groups(
            annotated_property_type=codes.SCT.Nucleus,
        )
        assert self._numbers(groups) == [4]

        groups = annotations.get_annotation_groups(
            annotated_property_type=Code('53982002', 'SCT', 'Cell membrane')
        )
        assert groups == []

    def test_get_annotation_groups_modified_type_no_modifiers(self):
        annotations = self._modified_type_annotations()
        groups = annotations.get_annotation_groups(
            annotated_property_type=AnnotatedPropertyType(
                codes.SCT.Cell,
            )
        )
        assert self._numbers(groups) == [1]

    def test_get_annotation_groups_modified_type_modifiers(self):
        annotations = self._modified_type_annotations()
        cell = codes.SCT.Cell

        groups = annotations.get_annotation_groups(
            annotated_property_type=AnnotatedPropertyType(
                cell, modifiers=[codes.SCT.Left]
            )
        )
        assert self._numbers(groups) == [2]

        # Order of modifiers is not significant
        for modifiers in (
            [codes.SCT.Left, codes.SCT.Posterior],
            [codes.SCT.Posterior, codes.SCT.Left],
        ):
            groups = annotations.get_annotation_groups(
                annotated_property_type=AnnotatedPropertyType(
                    cell, modifiers=modifiers
                )
            )
            assert self._numbers(groups) == [3]

    def test_get_annotation_groups_modified_type_no_match(self):
        annotations = self._modified_type_annotations()
        cell = codes.SCT.Cell

        # Modifier not present on any group
        assert annotations.get_annotation_groups(
            annotated_property_type=AnnotatedPropertyType(
                cell, modifiers=[codes.SCT.Right]
            )
        ) == []
        # Superset of a group's modifiers
        assert annotations.get_annotation_groups(
            annotated_property_type=AnnotatedPropertyType(
                cell,
                modifiers=[
                    codes.SCT.Left, codes.SCT.Posterior, codes.SCT.Right
                ],
            )
        ) == []
        # Wrong root code
        assert annotations.get_annotation_groups(
            annotated_property_type=AnnotatedPropertyType(
                Code('53982002', 'SCT', 'Cell membrane'),
                modifiers=[codes.SCT.Left],
            )
        ) == []

    def test_get_annotation_groups_modified_type_combined_filters(self):
        annotations = self._modified_type_annotations()
        nucleus = Code('84640000', 'SCT', 'Nucleus')
        groups = annotations.get_annotation_groups(
            annotated_property_category=codes.SCT.AnatomicalStructure,
            annotated_property_type=AnnotatedPropertyType(
                nucleus, modifiers=[codes.SCT.Left]
            ),
            graphic_type=GraphicTypeValues.POINT,
        )
        assert self._numbers(groups) == [4]

        groups = annotations.get_annotation_groups(
            annotated_property_type=AnnotatedPropertyType(
                nucleus, modifiers=[codes.SCT.Left]
            ),
            label='group1',
        )
        assert groups == []

    def test_parsed_groups_have_modified_types(self):
        annotations = self._modified_type_annotations()
        for group in annotations.get_annotation_groups():
            assert isinstance(
                group.annotated_property_type, AnnotatedPropertyType
            )
        group = annotations.get_annotation_group(number=3)
        assert len(group.annotated_property_type.modifiers) == 2


class TestFixLegacyPointIndices:

    # 2D polylines of 2 and 4 points: legacy [1, 5] is also a valid point
    # index list (ambiguous), correct is [1, 3]
    _ambiguous_data = [
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 6.0]]),
    ]
    # polygons of 4 and 3 points: legacy [1, 9] is unambiguous
    _unambiguous_data = [
        np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]),
        np.array([[20.0, 20.0], [30.0, 20.0], [25.0, 30.0]]),
    ]

    @pytest.fixture(autouse=True)
    def setUp(self):
        data_dir = Path(__file__).parent.parent.joinpath('data')
        self._sm_image = dcmread(
            str(data_dir.joinpath('test_files', 'sm_image.dcm'))
        )

    def _create(
        self,
        graphic_data,
        graphic_type,
        version,
        legacy_indices,
        coordinate_type='2D',
    ):
        """Create an object that looks like it was made by `version`."""
        groups = [
            AnnotationGroup(
                number=1,
                uid=UID(),
                label='foo',
                annotated_property_category=codes.SCT.MorphologicallyAbnormalStructure,  # noqa: E501
                annotated_property_type=codes.SCT.Neoplasm,
                graphic_type=graphic_type,
                graphic_data=graphic_data,
                algorithm_type=AnnotationGroupGenerationTypeValues.MANUAL,
            ),
        ]
        ann = MicroscopyBulkSimpleAnnotations(
            source_images=[self._sm_image],
            annotation_coordinate_type=coordinate_type,
            annotation_groups=groups,
            series_instance_uid=UID(),
            series_number=2,
            sop_instance_uid=UID(),
            instance_number=1,
            manufacturer='highdicom',
            manufacturer_model_name='test',
            software_versions='0.1.0rc',
            device_serial_number='XYZ'
        )
        if legacy_indices is not None:
            ann.AnnotationGroupSequence[0].LongPrimitivePointIndexList = (
                np.array(legacy_indices, dtype=np.uint32).tobytes()
            )
        if version is None:
            del ann.ContributingEquipmentSequence
            del ann.file_meta.ImplementationVersionName
        else:
            for item in ann.ContributingEquipmentSequence:
                if item.ManufacturerModelName == 'highdicom':
                    item.SoftwareVersions = version
            ann.file_meta.ImplementationVersionName = f'highdicom{version}'
        return write_and_read_dataset_as_ann(ann)

    @staticmethod
    def _raw(ann):
        return np.frombuffer(
            ann.AnnotationGroupSequence[0].LongPrimitivePointIndexList,
            dtype=np.uint32,
        ).tolist()

    def test_unambiguous_legacy(self):
        ann = self._create(
            self._unambiguous_data, GraphicTypeValues.POLYGON, '0.27.0',
            [1, 9],
        )
        fixed = ann.fix_legacy_point_indices()
        assert self._raw(fixed) == [1, 5]
        assert self._raw(ann) == [1, 9]  # original untouched
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            data = fixed.get_annotation_group(1).get_graphic_data('2D')
        for a, b in zip(data, self._unambiguous_data):
            np.testing.assert_array_equal(a, b)

    def test_already_correct(self):
        # correct values [1, 4] are unambiguously point indices
        ann = self._create(
            self._unambiguous_data[::-1], GraphicTypeValues.POLYGON, '0.27.0',
            None,
        )
        assert self._raw(ann) == [1, 4]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert self._raw(ann.fix_legacy_point_indices()) == [1, 4]

    def test_non_polygon_untouched(self):
        # Only POLYGON and POLYLINE require any fixes
        ann = self._create(
            [np.array([[0.0, 0.0]]), np.array([[1.0, 1.0]])],
            GraphicTypeValues.POINT, '0.27.0', None,
        )
        fixed = ann.fix_legacy_point_indices()
        assert not hasattr(
            fixed.AnnotationGroupSequence[0],
            'LongPrimitivePointIndexList'
        )

    @pytest.mark.parametrize('version', ['0.27.0', '0.20.0'])
    def test_ambiguous_old_version(self, version):
        # 0.20.0 has no contrbtuing equipment sequence in reality, but the file
        # meta fallback is tested separately below
        ann = self._create(
            self._ambiguous_data, GraphicTypeValues.POLYLINE, version,
            [1, 5],
        )
        fixed = ann.fix_legacy_point_indices()
        assert self._raw(fixed) == [1, 3]

    def test_ambiguous_old_version_file_meta_only(self):
        ann = self._create(
            self._ambiguous_data, GraphicTypeValues.POLYLINE, '0.25.0',
            [1, 5],
        )
        del ann.ContributingEquipmentSequence
        assert ann.get_highdicom_version() == Version('0.25.0')
        assert self._raw(ann.fix_legacy_point_indices()) == [1, 3]

    @pytest.mark.parametrize('version', ['0.30.0', None])
    def test_ambiguous_new_or_unknown_version(self, version):
        ann = self._create(
            self._ambiguous_data, GraphicTypeValues.POLYLINE, version,
            None,
        )
        with pytest.warns(UserWarning, match='cannot be determined'):
            fixed = ann.fix_legacy_point_indices()
        assert self._raw(fixed) == [1, 3]  # untouched (already correct)

    def test_ambiguous_force(self):
        ann = self._create(
            self._ambiguous_data, GraphicTypeValues.POLYLINE, None,
            [1, 5],
        )
        fixed = ann.fix_legacy_point_indices(force=True)
        assert self._raw(fixed) == [1, 3]

    def test_new_uids(self):
        ann = self._create(
            self._unambiguous_data, GraphicTypeValues.POLYGON, '0.27.0',
            [1, 9],
        )
        series_uid, sop_uid = UID(), UID()
        fixed = ann.fix_legacy_point_indices(
            series_instance_uid=series_uid,
            sop_instance_uid=sop_uid,
        )
        assert fixed.SeriesInstanceUID == series_uid
        assert fixed.SOPInstanceUID == sop_uid
        assert fixed.file_meta.MediaStorageSOPInstanceUID == sop_uid
        assert ann.SOPInstanceUID != sop_uid

    def test_fixed_marked_as_modified(self):
        ann = self._create(
            self._unambiguous_data, GraphicTypeValues.POLYGON, '0.27.0',
            [1, 9],
        )
        fixed = ann.fix_legacy_point_indices()
        assert fixed.file_meta.ImplementationVersionName == (
            f'highdicom{__version__}'
        )
        assert len(fixed.ContributingEquipmentSequence) == (
            len(ann.ContributingEquipmentSequence) + 1
        )

    def _create_two_groups(self, indices_1, indices_2, version='0.27.0'):
        """A POLYGON and a POLYLINE group: data of 4 and 3 points, and of
        2 and 4 points, with the given raw index lists."""
        data = [self._unambiguous_data, self._ambiguous_data]
        graphic_types = [
            GraphicTypeValues.POLYGON,
            GraphicTypeValues.POLYLINE,
        ]
        groups = [
            AnnotationGroup(
                number=i + 1,
                uid=UID(),
                label=f'g{i}',
                annotated_property_category=codes.SCT.MorphologicallyAbnormalStructure,  # noqa: E501
                annotated_property_type=codes.SCT.Neoplasm,
                graphic_type=gt,
                graphic_data=d,
                algorithm_type=AnnotationGroupGenerationTypeValues.MANUAL,
            )
            for i, (d, gt) in enumerate(zip(data, graphic_types))
        ]
        for g, idx in zip(groups, [indices_1, indices_2]):
            if idx is not None:
                g.LongPrimitivePointIndexList = np.array(
                    idx, dtype=np.uint32
                ).tobytes()
        ann = MicroscopyBulkSimpleAnnotations(
            source_images=[self._sm_image],
            annotation_coordinate_type='2D',
            annotation_groups=groups,
            series_instance_uid=UID(),
            series_number=2,
            sop_instance_uid=UID(),
            instance_number=1,
            manufacturer='highdicom',
            manufacturer_model_name='test',
            software_versions='0.1.0rc',
            device_serial_number='XYZ'
        )
        for item in ann.ContributingEquipmentSequence:
            if item.ManufacturerModelName == 'highdicom':
                item.SoftwareVersions = version
        ann.file_meta.ImplementationVersionName = f'highdicom{version}'
        return write_and_read_dataset_as_ann(ann)

    @staticmethod
    def _raws(ann):
        return [
            np.frombuffer(
                g.LongPrimitivePointIndexList, dtype=np.uint32
            ).tolist()
            for g in ann.AnnotationGroupSequence
        ]

    def test_legacy_group_fixes_ambiguous_group_too(self):
        # group 1 unambiguously legacy, group 2 ambiguous: fix both, even
        # for a new highdicom version
        ann = self._create_two_groups([1, 9], [1, 5], version='0.31.0')
        fixed = ann.fix_legacy_point_indices()
        assert self._raws(fixed) == [[1, 5], [1, 3]]

    def test_valid_group_protects_ambiguous_group(self):
        # group 1 unambiguously correct, group 2 ambiguous: change nothing,
        # even for an old version or with force
        # (raw values set directly so that group 1 is unambiguous)
        ann = self._create_two_groups([1, 4], [1, 3], version='0.27.0')
        fixed = ann.fix_legacy_point_indices()
        assert self._raws(fixed) == [[1, 4], [1, 3]]
        with pytest.raises(ValueError, match='force'):
            ann.fix_legacy_point_indices(force=True)

    def test_inconsistent_groups(self):
        ann = self._create_two_groups([1, 9], None, version='0.27.0')
        ann.AnnotationGroupSequence[1].LongPrimitivePointIndexList = (
            np.array([1, 4], dtype=np.uint32).tobytes()
        )
        with pytest.raises(ValueError, match='inconsistent'):
            ann.fix_legacy_point_indices()

    def test_all_ambiguous_old_version(self):
        ann = self._create_two_groups([1, 5], [1, 5], version='0.27.0')
        # second group's correct data is [1, 3] but raw is legacy [1, 5]
        # group 1 is [1, 9]-legacy unambiguous normally; here we force
        # group 1 raw to an ambiguous value to test file-level handling
        ann.AnnotationGroupSequence[0].LongPrimitivePointIndexList = (
            np.array([1, 5], dtype=np.uint32).tobytes()
        )
        fixed = ann.fix_legacy_point_indices()
        assert self._raws(fixed) == [[1, 3], [1, 3]]

    # 3D data stored with three coordinate values per point
    _unambiguous_data_3d = [
        np.array([
            [0.0, 0.0, 1.0],
            [10.0, 0.0, 2.0],
            [10.0, 10.0, 3.0],
            [0.0, 10.0, 4.0],
        ]),
        np.array([[20.0, 20.0, 1.0], [30.0, 20.0, 1.0], [25.0, 30.0, 1.0]]),
    ]
    # polylines of 2 and 5 points: the legacy list [1, 7] is also a valid
    # point index list (ambiguous), the correct list is [1, 3]
    _ambiguous_data_3d = [
        np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 2.0]]),
        np.array([
            [5.0, 5.0, 1.0],
            [6.0, 5.0, 2.0],
            [6.0, 6.0, 3.0],
            [5.0, 6.0, 4.0],
            [4.0, 4.0, 5.0],
        ]),
    ]
    # Same as the 2D data but with a shared z coordinate, so that only two
    # coordinate values are stored per point
    _unambiguous_data_common_z = [
        np.hstack([d, np.full((len(d), 1), 5.0)])
        for d in _unambiguous_data
    ]
    _ambiguous_data_common_z = [
        np.hstack([d, np.full((len(d), 1), 5.0)])
        for d in _ambiguous_data
    ]

    @staticmethod
    def _assert_graphic_data(ann, expected):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            data = ann.get_annotation_group(1).get_graphic_data('3D')
        assert len(data) == len(expected)
        for a, b in zip(data, expected):
            np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize(
        'data,legacy_indices,stored_dim',
        [
            ('_unambiguous_data_3d', [1, 13], 3),
            ('_unambiguous_data_common_z', [1, 9], 2),
        ]
    )
    def test_unambiguous_legacy_3d(self, data, legacy_indices, stored_dim):
        data = getattr(self, data)
        ann = self._create(
            data, GraphicTypeValues.POLYGON, '0.27.0', legacy_indices,
            coordinate_type='3D',
        )
        group = ann.AnnotationGroupSequence[0]
        assert hasattr(group, 'CommonZCoordinateValue') == (stored_dim == 2)
        assert self._raw(ann) == legacy_indices
        fixed = ann.fix_legacy_point_indices()
        assert self._raw(fixed) == [1, 5]
        assert self._raw(ann) == legacy_indices  # original untouched
        self._assert_graphic_data(fixed, data)

    @pytest.mark.parametrize(
        'data,legacy_indices,correct_indices',
        [
            ('_ambiguous_data_3d', [1, 7], [1, 3]),
            ('_ambiguous_data_common_z', [1, 5], [1, 3]),
        ]
    )
    def test_ambiguous_old_version_3d(
        self,
        data,
        legacy_indices,
        correct_indices,
    ):
        data = getattr(self, data)
        ann = self._create(
            data, GraphicTypeValues.POLYLINE, '0.27.0', legacy_indices,
            coordinate_type='3D',
        )
        fixed = ann.fix_legacy_point_indices()
        assert self._raw(fixed) == correct_indices
        self._assert_graphic_data(fixed, data)

    @pytest.mark.parametrize(
        'data,legacy_indices,correct_indices',
        [
            ('_ambiguous_data_3d', [1, 7], [1, 3]),
            ('_ambiguous_data_common_z', [1, 5], [1, 3]),
        ]
    )
    def test_ambiguous_new_version_3d(
        self,
        data,
        legacy_indices,
        correct_indices,
    ):
        data = getattr(self, data)
        # Without information about the version, ambiguous data is left
        # alone with a warning, unless forced
        ann = self._create(
            data, GraphicTypeValues.POLYLINE, '0.31.0', legacy_indices,
            coordinate_type='3D',
        )
        with pytest.warns(UserWarning, match='cannot be determined'):
            fixed = ann.fix_legacy_point_indices()
        assert self._raw(fixed) == legacy_indices

        fixed = ann.fix_legacy_point_indices(force=True)
        assert self._raw(fixed) == correct_indices
        self._assert_graphic_data(fixed, data)

    @pytest.mark.parametrize(
        'data',
        ['_unambiguous_data_3d', '_unambiguous_data_common_z']
    )
    def test_already_correct_3d(self, data):
        # Correct list [1, 5] is unambiguous for 3D data with 3 stored values
        # per point, but ambiguous for common-z data with 2
        data = getattr(self, data)
        ann = self._create(
            data, GraphicTypeValues.POLYGON, '0.31.0', None,
            coordinate_type='3D',
        )
        assert self._raw(ann) == [1, 5]
        with warnings.catch_warnings():
            # the common-z case is ambiguous, so warns
            warnings.simplefilter('ignore')
            fixed = ann.fix_legacy_point_indices()
        assert self._raw(fixed) == [1, 5]
        self._assert_graphic_data(fixed, data)


def write_and_read_dataset_as_ann(ann):
    return MicroscopyBulkSimpleAnnotations.from_dataset(
        write_and_read_dataset(ann)
    )
