from pathlib import Path
import math
import itertools

from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.uid import (
    VLSlideCoordinatesMicroscopicImageStorage,
    VLWholeSlideMicroscopyImageStorage,
    generate_uid,
)

import pytest

from highdicom import PlanePositionSequence
from highdicom.sr import CodedConcept
from highdicom.enum import CoordinateSystemNames
from highdicom.utils import (
    compute_plane_position_tiled_full,
    compute_plane_position_slide_per_frame,
    are_plane_positions_tiled_full,
    get_plane_positions_of_series,
)
from highdicom.spatial import map_pixel_into_coordinate_system


params_plane_positions = [
    pytest.param(
        dict(
            row_index=1,
            column_index=1,
            x_offset=0.0,
            y_offset=0.0,
            rows=16,
            columns=8,
            image_orientation=(0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
            pixel_spacing=(1.0, 1.0),
        ),
        PlanePositionSequence(
            coordinate_system=CoordinateSystemNames.SLIDE,
            image_position=(0.0, 0.0, 0.0),
            pixel_matrix_position=(1, 1)
        ),
    ),
    pytest.param(
        dict(
            row_index=2,
            column_index=2,
            x_offset=0.0,
            y_offset=0.0,
            rows=16,
            columns=8,
            image_orientation=(0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
            pixel_spacing=(1.0, 1.0),
        ),
        PlanePositionSequence(
            coordinate_system=CoordinateSystemNames.SLIDE,
            image_position=(16.0, 8.0, 0.0),
            pixel_matrix_position=(9, 17)
        ),
    ),
    pytest.param(
        dict(
            row_index=4,
            column_index=1,
            x_offset=10.0,
            y_offset=20.0,
            rows=16,
            columns=8,
            image_orientation=(0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
            pixel_spacing=(1.0, 1.0),
        ),
        PlanePositionSequence(
            coordinate_system=CoordinateSystemNames.SLIDE,
            image_position=(58.0, 20.0, 0.0),
            pixel_matrix_position=(1, 49)
        ),
    ),
    pytest.param(
        dict(
            row_index=4,
            column_index=1,
            x_offset=10.0,
            y_offset=60.0,
            rows=16,
            columns=8,
            image_orientation=(1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            pixel_spacing=(1.0, 1.0),
        ),
        PlanePositionSequence(
            coordinate_system=CoordinateSystemNames.SLIDE,
            image_position=(10.0, 12.0, 0.0),
            pixel_matrix_position=(1, 49)
        ),
    ),
    pytest.param(
        dict(
            row_index=4,
            column_index=1,
            x_offset=10.0,
            y_offset=60.0,
            rows=16,
            columns=8,
            image_orientation=(1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            pixel_spacing=(1.0, 1.0),
            slice_index=2,
            spacing_between_slices=1.0
        ),
        PlanePositionSequence(
            coordinate_system=CoordinateSystemNames.SLIDE,
            image_position=(10.0, 12.0, 1.0),
            pixel_matrix_position=(1, 49)
        ),
    ),
]


@pytest.mark.parametrize('inputs,expected_output', params_plane_positions)
def test_compute_plane_position_tiled_full(inputs, expected_output):
    output = compute_plane_position_tiled_full(**inputs)
    assert output == expected_output


def test_compute_plane_position_tiled_full_with_missing_parameters():
    with pytest.raises(TypeError):
        compute_plane_position_tiled_full(
            row_index=1,
            column_index=1,
            x_offset=0.0,
            y_offset=0.0,
            rows=16,
            columns=8,
            image_orientation=(0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
            pixel_spacing=(1.0, 1.0),
            slice_index=1
        )

    with pytest.raises(TypeError):
        compute_plane_position_tiled_full(
            row_index=1,
            column_index=1,
            x_offset=0.0,
            y_offset=0.0,
            rows=16,
            columns=8,
            image_orientation=(0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
            pixel_spacing=(1.0, 1.0),
            spacing_between_slices=1.0
        )


def test_compute_plane_position_slide_per_frame():
    iterator = itertools.product(range(1, 4), range(1, 3))
    for num_optical_paths, num_focal_planes in iterator:
        image = Dataset()
        image.SOPClassUID = VLWholeSlideMicroscopyImageStorage
        image.Rows = 4
        image.Columns = 4
        image.TotalPixelMatrixRows = 16
        image.TotalPixelMatrixColumns = 16
        image.TotalPixelMatrixFocalPlanes = num_focal_planes
        image.NumberOfOpticalPaths = num_optical_paths
        image.ImageOrientationSlide = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
        shared_fg_item = Dataset()
        pixel_measures_item = Dataset()
        pixel_measures_item.PixelSpacing = [1.0, 1.0]
        pixel_measures_item.SliceThickness = 1.0
        pixel_measures_item.SpacingBetweenSlices = 1.0
        shared_fg_item.PixelMeasuresSequence = [pixel_measures_item]
        image.SharedFunctionalGroupsSequence = [shared_fg_item]
        origin_item = Dataset()
        origin_item.XOffsetInSlideCoordinateSystem = 0.0
        origin_item.YOffsetInSlideCoordinateSystem = 0.0
        image.TotalPixelMatrixOriginSequence = [origin_item]
        image.DimensionOrganizationType = "TILED_FULL"
        optical_path_item = Dataset()
        optical_path_item.OpticalPathIdentifier = '1'
        optical_path_item.IlluminationTypeCodeSequence = [
            CodedConcept(
                value="111744",
                meaning="Brightfield illumination",
                scheme_designator="DCM",
            )
        ]
        image.OpticalPathSequence = [optical_path_item]

        plane_positions = compute_plane_position_slide_per_frame(image)

        tiles_per_column = math.ceil(image.TotalPixelMatrixRows / image.Rows)
        tiles_per_row = math.ceil(image.TotalPixelMatrixColumns / image.Columns)
        assert len(plane_positions) == (
            num_optical_paths *
            num_focal_planes *
            tiles_per_row *
            tiles_per_column
        )


def test_get_plane_positions_of_series_slide():
    image = Dataset()
    image.SOPClassUID = VLSlideCoordinatesMicroscopicImageStorage
    image.FrameOfReferenceUID = generate_uid()
    image.Rows = 10
    image.Columns = 20
    image.ImageOrientationSlide = [0.0, -1.0, 0.0, -1.0, 0.0, 0.0]
    image.PixelSpacing = [0.5, 0.5]
    center_item = Dataset()
    center_item.XOffsetInSlideCoordinateSystem = 30.0
    center_item.YOffsetInSlideCoordinateSystem = 40.0
    center_item.ZOffsetInSlideCoordinateSystem = 2.0
    image.ImageCenterPointCoordinatesSequence = [center_item]

    plane_positions = get_plane_positions_of_series([image])

    assert len(plane_positions) == 1
    item = plane_positions[0][0]
    origin = (
        item.XOffsetInSlideCoordinateSystem,
        item.YOffsetInSlideCoordinateSystem,
        item.ZOffsetInSlideCoordinateSystem,
    )
    assert origin == pytest.approx((32.5, 45.0, 2.0))
    center = map_pixel_into_coordinate_system(
        index=(image.Columns / 2, image.Rows / 2),
        image_position=origin,
        image_orientation=image.ImageOrientationSlide,
        pixel_spacing=image.PixelSpacing,
    )
    assert center == pytest.approx((30.0, 40.0, 2.0))


def test_are_plane_positions_tiled_full():

    sm_path = Path(__file__).parents[1].joinpath(
        'data/test_files/sm_image.dcm'
    )
    sm_image = dcmread(sm_path)

    # The plane positions from a TILED_FULL image should satisfy the
    # requirements
    plane_positions = compute_plane_position_slide_per_frame(sm_image)
    assert are_plane_positions_tiled_full(
        plane_positions,
        sm_image.Rows,
        sm_image.Columns,
    )

    # If a plane is missing, it should not satisfy the requirements
    plane_positions_missing = plane_positions[:5] + plane_positions[6:]
    assert not are_plane_positions_tiled_full(
        plane_positions_missing,
        sm_image.Rows,
        sm_image.Columns,
    )

    # If a plane is misordered, it should not satisfy the requirements
    plane_positions_misordered = [
        plane_positions[1],
        plane_positions[0],
        *plane_positions[2:]
    ]
    assert not are_plane_positions_tiled_full(
        plane_positions_misordered,
        sm_image.Rows,
        sm_image.Columns,
    )
