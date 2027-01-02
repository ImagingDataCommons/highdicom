import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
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

    def test_get_values_invalid_annotation_index(self):
        measurements = Measurements(
            name=codes.SCT.Area,
            values=np.array([5.0], np.float32),
            unit=codes.UCUM.SquareMicrometer,
        )
        item = measurements.MeasurementValuesSequence[0]
        # Annotation indices are one-based, so zero must not wrap around
        # to the last annotation.
        item.AnnotationIndexList = np.array([0], np.int32).tobytes()
        with pytest.raises(IndexError, match='Annotation index'):
            measurements.get_values(3)
        item.AnnotationIndexList = np.array([4], np.int32).tobytes()
        with pytest.raises(IndexError, match='annotation index'):
            measurements.get_values(3)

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
