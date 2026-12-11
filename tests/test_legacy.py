from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
from datetime import datetime, timedelta
import enum
import re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from pydicom import FileDataset, FileMetaDataset, Dataset
from pydicom.sr.coding import Code
from pydicom.data import get_testdata_file
from pydicom.datadict import tag_for_keyword
from pydicom.dataelem import DataElement
from pydicom.multival import MultiValue
from pydicom.uid import (
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEG2000Lossless,
    JPEG2000,
    JPEGBaseline8Bit,
    JPEGLSLossless,
    JPEGLSNearLossless,
    RLELossless,
    EnhancedMRImageStorage,
)
from pydicom.tag import Tag
from pydicom.valuerep import DA, DSfloat, DT, TM
from highdicom.image import Image
from highdicom.legacy import (
    HarmonizationRule,
    LegacyConvertedEnhancedCTImage,
    LegacyConvertedEnhancedMRImage,
    LegacyConvertedEnhancedPETImage,
    get_default_harmonization_rules,
    lceread,
)
from highdicom import UID
from highdicom.legacy._vendors_mr import (
    MR_DEFAULT_CONFIG,
    MR_VENDOR_CONFIGS,
    MRVendorConfig,
    combine_vendor_configs,
)
from highdicom.legacy._vendors_mr.base import _BaseVendorConfig

import pytest

from tests.utils import write_and_read_dataset


class Modality(enum.IntEnum):
    CT = 0
    MR = 1
    PT = 2


MODALITY_LEGACY_SOP_CLASS_MAP = {
    Modality.CT: '1.2.840.10008.5.1.4.1.1.2',
    Modality.MR: '1.2.840.10008.5.1.4.1.1.4',
    Modality.PT: '1.2.840.10008.5.1.4.1.1.128',
}
MODALITY_ENHANCED_SOP_CLASS_MAP = {
    Modality.CT: '1.2.840.10008.5.1.4.1.1.2.2',
    Modality.MR: '1.2.840.10008.5.1.4.1.1.4.4',
    Modality.PT: '1.2.840.10008.5.1.4.1.1.128.1',
}
MODALITY_CLASS_MAP = {
    Modality.CT: LegacyConvertedEnhancedCTImage,
    Modality.MR: LegacyConvertedEnhancedMRImage,
    Modality.PT: LegacyConvertedEnhancedPETImage,
}


class DicomGenerator:

    def __init__(
        self,
        slice_per_frameset: int = 3,
        slice_thickness: float = 0.1,
        pixel_spacing: float = 0.1,
        row: int = 2,
        col: int = 2,
    ) -> None:
        self._slice_per_frameset = slice_per_frameset
        self._slice_thickness = slice_thickness
        self._pixel_spacing = pixel_spacing
        self._row = row
        self._col = col
        self._study_uid = UID()
        self._z_orientation_mat = [
            1.000000, 0.000000, 0.000000,
            0.000000, 1.000000, 0.000000
        ]
        self._z_position_vec = [0.0, 0.0, 1.0]
        self._y_orientation_mat = [
            0.000000, 0.000000, 1.000000,
            1.000000, 0.000000, 0.000000
        ]
        self._y_position_vec = [0.0, 1.0, 0.0]
        self._x_orientation_mat = [
            0.000000, 1.000000, 0.000000,
            0.000000, 0.000000, 1.000000
        ]
        self._x_position_vec = [1.0, 0.0, 0.0]

    def _generate_frameset(
        self,
        modality: Modality,
        orientation_mat: list,
        position_vec: list,
        series_uid: str,
        frame_of_reference_uid: str,
        first_slice_offset: float = 0,
        frameset_idx: int = 0,
        color: bool = False,
        bytes_per_voxel: int = 2,
    ) -> list:
        output_dataset = []
        slice_pos = first_slice_offset
        slice_thickness = self._slice_thickness
        study_uid = self._study_uid
        date_ = DA(datetime.now().date())
        age = timedelta(days=45 * 365)
        time_ = TM(datetime.now().time())
        cols = self._col
        rows = self._row
        samples_per_pixel = 3 if color else 1
        photomtc_intn = 'RGB' if color else 'MONOCHROME2'
        max_pixel_value = 2 ** (8 * bytes_per_voxel)
        array_shape = (rows, cols, 3) if color else (rows, cols)
        dtype = {
            1: np.uint8,
            2: np.uint16,
        }[bytes_per_voxel]

        for i in range(self._slice_per_frameset):
            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = MODALITY_LEGACY_SOP_CLASS_MAP[
                modality
            ]
            file_meta.MediaStorageSOPInstanceUID = UID()
            file_meta.ImplementationClassUID = UID()
            tmp_dataset = FileDataset(
                '', {}, file_meta=file_meta,
            )
            tmp_dataset.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.1"
            tmp_dataset.SliceLocation = DSfloat(
                slice_pos + i * slice_thickness,
                auto_format=True
            )
            tmp_dataset.SliceThickness = DSfloat(
                slice_thickness,
                auto_format=True
            )
            tmp_dataset.WindowCenter = 40
            tmp_dataset.WindowWidth = 400
            tmp_dataset.AcquisitionNumber = i + 1
            tmp_dataset.InstanceNumber = i + 1
            tmp_dataset.SeriesNumber = 1
            tmp_dataset.ImageOrientationPatient = orientation_mat
            tmp_dataset.ImagePositionPatient = [
                DSfloat(tmp_dataset.SliceLocation * i, auto_format=True)
                for i in position_vec
            ]
            if modality == Modality.CT:
                tmp_dataset.ImageType = ['ORIGINAL', 'PRIMARY', 'AXIAL']
            elif modality == Modality.MR:
                tmp_dataset.ImageType = ['ORIGINAL', 'PRIMARY', 'OTHER']
            elif modality == Modality.PT:
                tmp_dataset.ImageType = [
                    'ORIGINAL', 'PRIMARY', 'RECON', 'EMISSION']

            tmp_dataset.PixelSpacing = [
                self._pixel_spacing, self._pixel_spacing
            ]
            tmp_dataset.PatientName = 'Doe^John'
            tmp_dataset.FrameOfReferenceUID = frame_of_reference_uid
            tmp_dataset.SOPClassUID = MODALITY_LEGACY_SOP_CLASS_MAP[modality]
            tmp_dataset.SOPInstanceUID = UID()
            tmp_dataset.SeriesInstanceUID = series_uid
            tmp_dataset.StudyInstanceUID = study_uid
            tmp_dataset.BitsStored = bytes_per_voxel * 8
            tmp_dataset.HighBit = (bytes_per_voxel * 8 - 1)
            tmp_dataset.PixelRepresentation = 0
            tmp_dataset.Columns = cols
            tmp_dataset.Rows = rows
            tmp_dataset.SamplesPerPixel = samples_per_pixel
            tmp_dataset.AccessionNumber = '1{:05d}'.format(frameset_idx)
            tmp_dataset.AcquisitionDate = date_
            tmp_dataset.AcquisitionTime = datetime.now().time()
            tmp_dataset.AdditionalPatientHistory = 'UTERINE CA PRE-OP EVAL'
            tmp_dataset.ContentDate = date_
            tmp_dataset.ContentTime = TM(datetime.now().time())
            tmp_dataset.Manufacturer = 'Manufacturer'
            tmp_dataset.ManufacturerModelName = 'Model'
            tmp_dataset.Modality = modality.name
            tmp_dataset.PatientAge = '064Y'
            tmp_dataset.PatientBirthDate = DA(date_ - age)
            tmp_dataset.PatientID = 'Patient0'
            tmp_dataset.PatientIdentityRemoved = 'YES'
            tmp_dataset.PatientPosition = 'FFS'
            tmp_dataset.PatientSex = 'F'
            tmp_dataset.PhotometricInterpretation = photomtc_intn
            tmp_dataset.PositionReferenceIndicator = 'XY'
            tmp_dataset.ProtocolName = 'some protocol'
            tmp_dataset.ReferringPhysicianName = ''
            tmp_dataset.SeriesDate = date_
            tmp_dataset.SeriesDescription = "A legacy series"
            tmp_dataset.SeriesTime = time_
            tmp_dataset.SoftwareVersions = '01'
            tmp_dataset.SpecificCharacterSet = 'ISO_IR 100'
            tmp_dataset.StudyDate = date_
            tmp_dataset.StudyDescription = 'test study'
            tmp_dataset.StudyID = ''
            tmp_dataset.StudyTime = time_
            if (modality == Modality.CT):
                tmp_dataset.RescaleIntercept = -1024
                tmp_dataset.RescaleSlope = 1

            if color:
                tmp_dataset.PlanarConfiguration = 0

            pixel_array = np.random.randint(
                0, max_pixel_value, array_shape, dtype=dtype
            )
            tmp_dataset.set_pixel_data(
                pixel_array,
                photometric_interpretation=photomtc_intn,
                bits_stored=8 * bytes_per_voxel,
            )

            output_dataset.append(tmp_dataset)

        return output_dataset

    def generate_mixed_framesets(
        self,
        modality: Modality,
        frame_set_count: int,
        parallel: bool = True,
        flatten_output: bool = True,
        color: bool = False,
        bytes_per_voxel: int = 2,
    ) -> list:
        out = []
        orients = [
            self._z_orientation_mat,
            self._y_orientation_mat,
            self._x_orientation_mat,
        ]
        poses = [
            self._z_position_vec,
            self._y_position_vec,
            self._x_position_vec,
        ]
        se_uid = UID()
        for_uid = UID()
        for i in range(frame_set_count):
            if parallel:
                pos = poses[0]
                orient = orients[0]
            else:
                pos = poses[i % len(poses)]
                orient = orients[i % len(orients)]
            if flatten_output:
                out.extend(
                    self._generate_frameset(
                        modality,
                        orient,
                        pos,
                        se_uid,
                        for_uid,
                        i * 50,
                        i,
                        color=color,
                        bytes_per_voxel=bytes_per_voxel,
                    )
                )
            else:
                out.append(
                    self._generate_frameset(
                        modality,
                        orient,
                        pos,
                        se_uid,
                        for_uid,
                        i * 50,
                        i,
                        color=color,
                        bytes_per_voxel=bytes_per_voxel,
                    )
                )

        return out


@pytest.fixture(params=[Modality.CT, Modality.MR, Modality.PT])
def modality(request):
    return request.param


@pytest.mark.parametrize(
    'number_of_frames', [1, 2, 5, 10],
)
def test_conversion(
    modality: Modality,
    number_of_frames: int
) -> None:
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(number_of_frames)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    output_series_uid = UID()
    output_sop_uid = UID()
    output_series_number = 23
    output_instance_number = 2
    series_description = 'Converted Series'

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=output_series_uid,
        sop_instance_uid=output_sop_uid,
        series_number=output_series_number,
        instance_number=output_instance_number,
        series_description=series_description,
    )

    assert converted.SOPInstanceUID == output_sop_uid
    assert converted.SeriesInstanceUID == output_series_uid
    assert converted.SeriesNumber == output_series_number
    assert converted.InstanceNumber == output_instance_number

    frame_type_seq_kw = {
        Modality.MR: 'MRImageFrameTypeSequence',
        Modality.CT: 'CTImageFrameTypeSequence',
        Modality.PT: 'PETFrameTypeSequence',
    }[modality]

    assert converted.NumberOfFrames == number_of_frames
    assert (
        converted.SOPClassUID == MODALITY_ENHANCED_SOP_CLASS_MAP[modality]
    )
    assert not hasattr(converted, 'LargestImagePixelValue')
    assert not hasattr(converted, 'SmallestImagePixelValue')
    sfgs = converted.SharedFunctionalGroupsSequence[0]

    # Frame Anatomy
    assert not hasattr(sfgs, 'FrameAnatomySequence')

    # Pixel measures
    pix_meas_seq = sfgs.PixelMeasuresSequence[0]
    assert (
        pix_meas_seq.PixelSpacing ==
        legacy_datasets[0].PixelSpacing
    )
    assert (
        pix_meas_seq.SliceThickness ==
        legacy_datasets[0].SliceThickness
    )

    # Plane Orientation
    pl_ori_seq = sfgs.PlaneOrientationSequence[0]
    assert (
        pl_ori_seq.ImageOrientationPatient ==
        legacy_datasets[0].ImageOrientationPatient
    )

    # Frame VOI LUT
    fr_voi_lut_seq = sfgs.FrameVOILUTSequence[0]
    assert (fr_voi_lut_seq.WindowWidth == 400)
    assert (fr_voi_lut_seq.WindowCenter == 40)

    # Frame Type
    fr_type_seq = getattr(sfgs, frame_type_seq_kw)[0]
    expected_frame_type = list(legacy_datasets[0].ImageType)[:3]
    expected_frame_type.append('NONE')
    assert fr_type_seq.FrameType == expected_frame_type
    assert fr_type_seq.VolumetricProperties == 'VOLUME'
    assert fr_type_seq.PixelPresentation == 'MONOCHROME'
    assert fr_type_seq.VolumeBasedCalculationTechnique == 'NONE'

    # Pixel Value Transformation
    pix_val_tf_seq = sfgs.PixelValueTransformationSequence[0]
    assert (
        pix_val_tf_seq.RescaleSlope ==
        legacy_datasets[0].get('RescaleSlope', 1)
    )
    assert (
        pix_val_tf_seq.RescaleIntercept ==
        legacy_datasets[0].get('RescaleIntercept', 0)
    )
    expected_rescale_type = 'HU' if modality == Modality.CT else 'US'
    assert pix_val_tf_seq.RescaleType == expected_rescale_type

    if number_of_frames == 1:
        # Plane Position
        pl_pos_seq = sfgs.PlanePositionSequence[0]
        assert (
            pl_pos_seq.ImagePositionPatient ==
            legacy_datasets[0].ImagePositionPatient
        )

    for i, (src, pffg) in enumerate(
        zip(
            reversed(legacy_datasets),  # due to choice of orientation
            converted.PerFrameFunctionalGroupsSequence,
        ),
        start=1
    ):
        # Frame Content (always per-frame)
        frm_content_seq = pffg.FrameContentSequence[0]
        assert (
            frm_content_seq.FrameAcquisitionNumber ==
            src.AcquisitionNumber
        )
        expected_datetime = datetime.combine(
            src.AcquisitionDate,
            src.AcquisitionTime,
        )
        assert (
            frm_content_seq.FrameAcquisitionDateTime ==
            expected_datetime
        )
        assert frm_content_seq.StackID == '1'

        # Due to choice of orientation, these are reversed
        assert (
            frm_content_seq.InStackPositionNumber == i
        )

        conv_src_seq = pffg.ConversionSourceAttributesSequence[0]
        assert (
            conv_src_seq.ReferencedSOPClassUID ==
            src.SOPClassUID
        )
        assert (
            conv_src_seq.ReferencedSOPInstanceUID ==
            src.SOPInstanceUID
        )

        if number_of_frames > 1:
            # Plane Position
            pl_pos_seq = pffg.PlanePositionSequence[0]
            assert (
                pl_pos_seq.ImagePositionPatient ==
                src.ImagePositionPatient
            )

    assert len(converted.ReferencedSeriesSequence) == 1
    ref_series_item = converted.ReferencedSeriesSequence[0]
    assert (
        ref_series_item.SeriesInstanceUID ==
        legacy_datasets[0].SeriesInstanceUID
    )
    assert (
        len(ref_series_item.ReferencedInstanceSequence) ==
        len(legacy_datasets)
    )
    ref_instances = {
        item.ReferencedSOPInstanceUID
        for item in ref_series_item.ReferencedInstanceSequence
    }
    legacy_instances = {ds.SOPInstanceUID for ds in legacy_datasets}
    assert ref_instances == legacy_instances
    assert (
        "StudiesContainingOtherReferencedInstancesSequence"
        not in converted
    )

    dim_ind_seq = converted.DimensionIndexSequence
    assert len(dim_ind_seq) == 1
    assert (
        dim_ind_seq[0].DimensionIndexPointer ==
        tag_for_keyword("ImagePositionPatient")
    )
    assert (
        dim_ind_seq[0].FunctionalGroupPointer ==
        tag_for_keyword("PlanePositionSequence")
    )
    assert converted.DimensionOrganizationType == "3D"


@pytest.mark.parametrize(
    'keyword',
    ['PatientID', 'PatientSex', 'AccessionNumber'],
)
def test_missing_type_2_attribute(modality: Modality, keyword: str):
    """Type 2 attributes missing from source images should be set to None."""
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    for ds in legacy_datasets:
        delattr(ds, keyword)

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    assert keyword in converted
    assert getattr(converted, keyword) is None


def test_require_volume_spacings():
    """If require_volume is set, should fail if spacings are irregular."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    # Make spacings irregular
    legacy_datasets[0].ImagePositionPatient = [100.0, 0.0, 0.0]

    # Usually conversion process should succeed
    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    dim_ind_seq = converted.DimensionIndexSequence
    assert len(dim_ind_seq) == 1
    assert (
        dim_ind_seq[0].DimensionIndexPointer ==
        tag_for_keyword("InstanceNumber")
    )
    assert (
        dim_ind_seq[0].FunctionalGroupPointer ==
        tag_for_keyword("UnassignedPerFrameConvertedAttributesSequence")
    )
    assert not hasattr(converted, "DimensionOrganizationType")

    for i, pffg in enumerate(
        converted.PerFrameFunctionalGroupsSequence,
        start=1
    ):
        assert pffg.FrameContentSequence[0].DimensionIndexValues == i

    # Conversion process should fail with require_volume=True
    msg = (
        "Legacy datasets are not a regularly-spaced set of frames."
    )
    with pytest.raises(ValueError, match=msg):
        LegacyConvertedEnhancedCTImage(
            legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
            require_volume=True,
        )


def test_require_volume_orientation():
    """If require_volume is set, should fail if orientations vary."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    # Make orientations different
    legacy_datasets[0].ImageOrientationPatient = [
        0.0, 0.0, 1.0, 1.0, 0.0, 0.0
    ]

    # Usually conversion process should succeed
    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    dim_ind_seq = converted.DimensionIndexSequence
    assert len(dim_ind_seq) == 1
    assert (
        dim_ind_seq[0].DimensionIndexPointer ==
        tag_for_keyword("InstanceNumber")
    )
    assert (
        dim_ind_seq[0].FunctionalGroupPointer ==
        tag_for_keyword("UnassignedPerFrameConvertedAttributesSequence")
    )
    assert not hasattr(converted, "DimensionOrganizationType")

    for i, pffg in enumerate(
        converted.PerFrameFunctionalGroupsSequence,
        start=1
    ):
        assert pffg.FrameContentSequence[0].DimensionIndexValues == i

    # Conversion process should fail with require_volume=True
    msg = (
        "The legacy instances do not represent a regularly-spaced "
        "volume because the values of the following attribute(s) "
        "are not consistent across instances: ImageOrientationPatient."
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        LegacyConvertedEnhancedCTImage(
            legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
            require_volume=True,
        )


@pytest.mark.parametrize(
    'keyword',
    ['PatientID', 'PatientSex', 'AccessionNumber'],
)
def test_empty_type_2_attribute(modality: Modality, keyword: str):
    """Type 2 attributes empty in source images should be set to None."""
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    for ds in legacy_datasets:
        setattr(ds, keyword, None)

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    assert keyword in converted
    assert getattr(converted, keyword) is None


@pytest.mark.parametrize(
    ['keyword', 'replacement_value'],
    [
        ('PatientSex', 'M'),
        ('AccessionNumber', 'A123')
    ],
)
def test_inconsistent_type_2_attribute(
    modality: Modality,
    keyword: str,
    replacement_value: Any,
):
    """Type 2 attributes inconsistent between source images should be set to
    None.

    """
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    setattr(legacy_datasets[-1], keyword, replacement_value)

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    assert keyword in converted
    assert getattr(converted, keyword) is None


@pytest.mark.parametrize('strict', [False, True])
def test_optional_module(modality: Modality, strict: bool) -> None:
    """Check that presence of the required attributes triggers inclusion of
    optional module.

    """
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    # In strict mode, including just one of the two required attributes should
    # cause the entire module to be omitted
    for ds in legacy_datasets:
        ds.ClinicalTrialSponsorName = 'Sponsor'  # type 1
        ds.ClinicalTrialProtocolName = 'Protocol Name'  # type 2
        ds.ClinicalTrialSiteName = 'Site Name'  # type 2
        ds.IssuerOfClinicalTrialSubjectID = "Issuer"  # type 3
        # 'ClinicalTrialProtocolID' is omitted

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=strict,
    )

    if strict:
        assert 'ClinicalTrialSponsorName' not in converted
        assert 'ClinicalTrialProtocolID' not in converted
        assert 'ClinicalTrialProtocolName' not in converted
        assert 'ClinicalTrialSiteName' not in converted
        assert 'IssuerOfClinicalTrialSubjectID' not in converted
    else:
        assert 'ClinicalTrialProtocolID' not in converted  # missing
        assert 'ClinicalTrialSponsorName' in converted
        assert 'ClinicalTrialProtocolName' in converted
        assert 'ClinicalTrialSiteName' in converted
        assert 'IssuerOfClinicalTrialSubjectID' in converted

    # Now additionally including the missing required attribute should trigger
    # the whole module to be included
    for ds in legacy_datasets:
        ds.ClinicalTrialProtocolID = 'Protocol ID'  # type 1

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=strict,
    )

    assert converted.ClinicalTrialSponsorName == 'Sponsor'
    assert converted.ClinicalTrialProtocolName == 'Protocol Name'
    assert converted.ClinicalTrialSiteName == 'Site Name'
    assert converted.ClinicalTrialSiteID is None  # type 2, missing
    assert converted.IssuerOfClinicalTrialSubjectID == "Issuer"


@pytest.mark.parametrize(
    'keyword',
    [
        'BurnedInAnnotation',
        'RecognizableVisualFeatures',
        'LossyImageCompression'
    ],
)
def test_aggregated_attributes(modality: Modality, keyword: str) -> None:
    """Check values of attributes that are aggregated across the source
    instances.

    """
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    # If all are NO, output will be NO
    for ds in legacy_datasets:
        setattr(ds, keyword, 'NO')

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    assert converted.get(keyword) == 'NO'

    # If one is YES, output is YES
    setattr(legacy_datasets[0], keyword, 'YES')

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )
    assert converted.get(keyword) == 'YES'


def test_average_compression_ratio(modality: Modality):
    """If present, compression ratio should be averaged over frames."""
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(2)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    legacy_datasets[0].LossyImageCompressionRatio = 2.0
    legacy_datasets[1].LossyImageCompressionRatio = 4.0

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    # Should be average of source values
    assert converted.LossyImageCompressionRatio == 3.0


def test_largest_smallest_pixel_value(modality: Modality):
    """Test that largest/smallest pixel values are min/maxed over instances."""
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    for i, ds in enumerate(legacy_datasets):
        ds.SmallestImagePixelValue = i
        ds.LargestImagePixelValue = i

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    # Should be average of source values
    assert converted.SmallestImagePixelValue == 0
    assert converted.LargestImagePixelValue == 4


def test_aggregated_image_type():
    """Test that the top-level ImageType is correctly aggregated over
    frames.

    """
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    # First image has different image type
    legacy_datasets[0].ImageType = ['DERIVED', 'PRIMARY', 'LOCALIZER']

    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    # Top-level ImageType should be aggregated version of source values
    assert converted.ImageType == ['MIXED', 'PRIMARY', 'AXIAL', 'NONE']

    # Frame type should have moved to the per-frame functional groups
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    frame_type_seq_kw = 'CTImageFrameTypeSequence'
    assert not hasattr(sfgs, frame_type_seq_kw)
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        assert hasattr(pffg, frame_type_seq_kw)


def test_no_image_type():
    """Test behavior with missing ImageType in legacy datasets.

    """
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    # Remove the image type
    for ds in legacy_datasets:
        delattr(ds, 'ImageType')

    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    # Top-level ImageType should be empty
    assert converted.ImageType is None

    # Frame type should be empty in the functional groups
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    frame_type_seq = sfgs.CTImageFrameTypeSequence[0]
    assert frame_type_seq.FrameType is None

    # Should fail in strict mode
    msg = (
        "Cannot determine value for required attribute 'FrameType' "
        "in the 'CTImageFrameTypeSequence'. To omit the attribute "
        "in this situation, set the 'strict' parameter to False."
    )
    with pytest.raises(AttributeError, match=msg):
        LegacyConvertedEnhancedCTImage(
            legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
            strict=True,
        )


def test_default_series_description():
    """Test that the default series description is added."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    assert (
        converted.SeriesDescription ==
        f"{legacy_datasets[0].SeriesDescription} (enhanced conversion)"
    )


def test_datetimes_with_timezones():
    """Test with timezones in legacy datetimes."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    dt = DT(datetime.now(tz=ZoneInfo("America/New_York")))

    for ds in legacy_datasets:
        ds.AcquisitionDateTime = dt

    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    assert converted.AcquisitionDateTime.tzinfo is not None


def test_ambiguous_vr_coercion():
    """Test legacy images with ambiguous VR issues."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    # Simulate incorrectly populated PixelPaddingValue (VR of US instead of SS
    # when PixelRepresentation=1)
    for ds in legacy_datasets:
        ds.PixelRepresentation = 1
        ds["PixelPaddingValue"] = DataElement(
            tag_for_keyword("PixelPaddingValue"),
            VR="US",
            # Invalid for PixelRepresentation=1,
            # would be -2000 if correct VR of SS were used
            value=63536,
        )

    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    converted = write_and_read_dataset(converted)

    assert converted.PixelPaddingValue == -2000


def test_from_big_endian():
    """Test big-endian legacy images become little endian."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    for ds in legacy_datasets:
        ds.file_meta.TransferSyntaxUID = ExplicitVRBigEndian

        # Re-encode frame as big endian
        dtype = ds.pixel_array.dtype
        be_dtype = f">{dtype.kind}{dtype.itemsize}"
        ds.PixelData = ds.pixel_array.astype(be_dtype).flatten().tobytes()

    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    converted = write_and_read_dataset(converted)

    # Converted should be little endian again
    assert converted.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian

    # Pixel data should have been converted back to little endian
    for f, ds in enumerate(reversed(legacy_datasets)):
        assert np.array_equal(converted.pixel_array[f], ds.pixel_array)


@pytest.mark.parametrize('pixel_representation', [0, 1])
@pytest.mark.parametrize(
    'source_syntax,destination_syntax',
    [
        (None, None),
        (RLELossless, None),
        (RLELossless, ExplicitVRLittleEndian),
        (None, RLELossless),
        (JPEGLSLossless, RLELossless),
    ]
)
def test_monochrome1_conversion(
    pixel_representation: int,
    source_syntax: str | None,
    destination_syntax: str | None,
):
    """Test MONOCHROME1 legacy images become MONOCHROME2."""
    data_generator = DicomGenerator(5, row=32, col=32)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.CT, 1, True, True
    )

    for ds in legacy_datasets:
        ds = Image.from_dataset(ds, copy=False)
        ds.PhotometricInterpretation = "MONOCHROME1"

        if source_syntax is not None:
            ds.compress(source_syntax)

        # Monochrome conversion cannot handle a "non-trivial" rescale
        # intercept/slope, so override this
        ds.RescaleIntercept = 0
        ds.RescaleSlope = 1

        ds.PixelPaddingValue = 0
        ds.PixelPaddingRangeLimit = 10
        ds.SmallestImagePixelValue = 3
        ds.LargestImagePixelValue = 30000

        ds.PixelRepresentation = pixel_representation

    converted = LegacyConvertedEnhancedCTImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        transfer_syntax_uid=destination_syntax,
    )

    converted = Image.from_dataset(
        write_and_read_dataset(converted),
        copy=False
    )

    # Converted should be MONOCHROME2
    assert converted.PhotometricInterpretation == "MONOCHROME2"

    if pixel_representation == 1:
        inversion_offset = -1
    else:
        inversion_offset = 2 ** legacy_datasets[0].BitsStored - 1

    # Check pixel-value related attributes that should have been inverted
    assert converted.PixelPaddingValue == inversion_offset
    assert converted.PixelPaddingRangeLimit == inversion_offset - 10
    assert (
        converted
        .SharedFunctionalGroupsSequence[0]
        .FrameVOILUTSequence[0]
        .WindowCenter == inversion_offset - legacy_datasets[0].WindowCenter + 1
    )
    assert converted.SmallestImagePixelValue == inversion_offset - 30000
    assert converted.LargestImagePixelValue == inversion_offset - 3

    # Pixel data should have been inverted
    for f, ds in enumerate(reversed(legacy_datasets)):
        # Raw arrays should be inverted
        assert np.array_equal(
            converted.pixel_array[f],
            inversion_offset - ds.pixel_array
        )

        # After pixel transforms, arrays should match
        assert np.array_equal(
            converted.get_frame(f, as_index=True),
            ds.get_frame(1)
        )
        # Also after pixel transforms with the VOI LUT (may be small precision
        # errors)
        assert np.allclose(
            converted.get_frame(f, as_index=True, apply_voi_transform=True),
            ds.get_frame(1, apply_voi_transform=True)
        )


@pytest.mark.parametrize(
    ['missing_keyword', 'sequence_name'],
    [
        ('PixelSpacing', 'PixelMeasuresSequence'),
        ('SliceThickness', 'PixelMeasuresSequence'),
    ],
)
def test_missing_required_attribute_for_mandatory_group(
    modality: Modality,
    missing_keyword: str,
    sequence_name: str,
):
    """Missing required attribute for mandatory functional group should raise
    an error with strict=True.

    """
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    for ds in legacy_datasets:
        delattr(ds, missing_keyword)

    msg = (
        "Cannot determine value for required attribute "
        f"'{missing_keyword}' in the '{sequence_name}'."
    )
    with pytest.raises(AttributeError, match=msg):
        LegacyConvertedClass(
            legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
            strict=True,
        )

    # Check it works okay with strict = False
    if missing_keyword == "SliceThickness":
        # (other keywords will trigger other errors if missing)
        LegacyConvertedClass(
            legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
            strict=False,
        )


def test_private_attributes():
    """Test private attributes are correctly copied."""
    # Some test files that have a lot of private attributes
    ct_files = [
        get_testdata_file('dicomdirtests/77654033/CT2/17136', read=True),
        get_testdata_file('dicomdirtests/77654033/CT2/17196', read=True),
        get_testdata_file('dicomdirtests/77654033/CT2/17166', read=True),
    ]

    converted = LegacyConvertedEnhancedCTImage(
        ct_files,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    unassigned_shared_seq = (
        converted
        .SharedFunctionalGroupsSequence[0]
        .UnassignedSharedConvertedAttributesSequence[0]
    )
    unassigned_perframe_seq = (
        converted
        .PerFrameFunctionalGroupsSequence[0]
        .UnassignedPerFrameConvertedAttributesSequence[0]
    )

    # Check some arbitrary tags and their private creators
    assert unassigned_shared_seq[0x0045_1006].value == 'OUT OF GANTRY'
    assert unassigned_shared_seq[0x0045_0010].value == 'GEMS_HELIOS_01'

    assert unassigned_perframe_seq[0x0019_1024].value == 134.0
    assert unassigned_perframe_seq[0x0019_0010].value == 'GEMS_ACQU_01'


def test_skip_private_attributes():
    """Test private attributes are correctly copied."""
    # Some test files that have a lot of private attributes
    ct_files = [
        get_testdata_file('dicomdirtests/77654033/CT2/17136', read=True),
        get_testdata_file('dicomdirtests/77654033/CT2/17196', read=True),
        get_testdata_file('dicomdirtests/77654033/CT2/17166', read=True),
    ]

    converted = LegacyConvertedEnhancedCTImage(
        ct_files,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        skip_private_attributes=True,
    )

    unassigned_shared_seq = (
        converted
        .SharedFunctionalGroupsSequence[0]
        .UnassignedSharedConvertedAttributesSequence[0]
    )
    unassigned_perframe_seq = (
        converted
        .PerFrameFunctionalGroupsSequence[0]
        .UnassignedPerFrameConvertedAttributesSequence[0]
    )

    # Check some arbitrary tags and their private creators
    assert 0x0045_1006 not in unassigned_shared_seq
    assert 0x0045_0010 not in unassigned_shared_seq

    assert 0x0019_1024 not in unassigned_perframe_seq
    assert 0x0019_0010 not in unassigned_perframe_seq


def test_optional_functional_group():
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.PT, 1, True, True
    )

    irradiation_uid = UID()

    for ds in legacy_datasets:
        ds.IrradiationEventUID = irradiation_uid

    converted = LegacyConvertedEnhancedPETImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    irradiation_seq = sfgs.IrradiationEventIdentificationSequence[0]

    assert irradiation_seq.IrradiationEventUID == irradiation_uid


def test_extended_offset_table(modality):
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        use_extended_offset_table=True,
    )

    pixel_array = converted.pixel_array
    assert pixel_array.shape == (5, 2, 2)


def test_empty_dataset_list(modality: Modality) -> None:
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]

    msg = 'At least one legacy dataset must be provided.'
    with pytest.raises(ValueError, match=msg):
        LegacyConvertedClass(
            [],
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
        )


@pytest.mark.parametrize(
    ['converter_class', 'dataset_modality'],
    [
        (LegacyConvertedEnhancedCTImage, Modality.PT),
        (LegacyConvertedEnhancedMRImage, Modality.CT),
        (LegacyConvertedEnhancedPETImage, Modality.MR),

    ],
)
def test_wrong_modality(
    converter_class: type,
    dataset_modality: Modality,
) -> None:
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        dataset_modality, 1, True, True
    )
    msg = 'Wrong modality for conversion of legacy [A-Z]+ images.'
    with pytest.raises(ValueError, match=msg):
        converter_class(
            legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
        )


def test_wrong_sop_class_uid(modality: Modality) -> None:
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    for ddss in legacy_datasets:
        ddss.SOPClassUID = '1.2.3.4.5.6.7.8.9'

    msg = 'Wrong SOP class for conversion of legacy [A-Z]+ images.'
    with pytest.raises(ValueError, match=msg):
        LegacyConvertedClass(
            legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
        )


@pytest.mark.parametrize(
    ['inconsistent_keyword', 'replacement_value'],
    [
        ('StudyInstanceUID', '1.2.3.4.5.6.7.8.9'),
        ('FrameOfReferenceUID', '1.2.3.4.5.6.7.8.9'),
        ('PatientID', 'M12345'),
        ('Manufacturer', 'Foo Corp.'),
        ('Rows', 1024),
        ('BitsStored', 12),
        ('SamplesPerPixel', 3),
        ('PlanarConfiguration', 1),
    ],
)
def test_mixed_instances(
    modality: Modality,
    inconsistent_keyword: str,
    replacement_value: Any,
) -> None:
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    setattr(legacy_datasets[0], inconsistent_keyword, replacement_value)

    msg = (
        "The legacy instances provided are not a valid source for a "
        "legacy conversion because the presence and/or values of the "
        "following attribute(s) is not consistent across instances: "
        f"{inconsistent_keyword}."
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        LegacyConvertedClass(
            legacy_datasets=legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
        )


def test_mixed_modality_rescale():
    """Different modality rescale values per instance should be supported."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.PT, 1, True, True
    )

    legacy_datasets[0].RescaleIntercept = -1000
    legacy_datasets[1].RescaleSlope = 3.3

    converted = LegacyConvertedEnhancedPETImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    assert "PixelValueTransformationSequence" not in sfgs

    for pffg in converted.PerFrameFunctionalGroupsSequence:
        assert "PixelValueTransformationSequence" in pffg


def test_mixed_transfer_syntax(modality: Modality):
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    legacy_datasets[0].file_meta.TransferSyntaxUID = JPEG2000Lossless
    msg = (
        'Legacy instances have inconsistent transfer syntaxes.'
    )
    with pytest.raises(ValueError, match=msg):
        LegacyConvertedClass(
            legacy_datasets=legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
        )


def test_mixed_series(modality: Modality):
    # Combining two series is valid if other attributes are consistent
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets_1 = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )
    legacy_datasets_2 = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )[:3]

    # Ensure the same frame of reference UID and different series number
    for ds in legacy_datasets_2:
        ds.FrameOfReferenceUID = legacy_datasets_1[0].FrameOfReferenceUID
        ds.SeriesNumber = 7

    # Pass in a jumbled way
    all_datasets_jumbled = (
        legacy_datasets_1[:3] +
        list(reversed(legacy_datasets_2)) +
        legacy_datasets_1[3:]
    )
    all_datasets = legacy_datasets_1 + legacy_datasets_2

    converted = LegacyConvertedClass(
        legacy_datasets=all_datasets_jumbled,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    # Datasets should be stored sorted by series then by instance, as in the
    # original unjumbled list
    expected_pixels = np.stack(
        [ds.pixel_array for ds in all_datasets]
    )
    assert np.array_equal(converted.pixel_array, expected_pixels)

    all_dim_ind_vals = []
    for series_index, series in enumerate(
        [legacy_datasets_1, legacy_datasets_2],
        start=1
    ):
        for instance_index in range(1, len(series) + 1):
            all_dim_ind_vals.append([series_index, instance_index])

    for ds, pffg, expected_dim_vals in zip(
        all_datasets,
        converted.PerFrameFunctionalGroupsSequence,
        all_dim_ind_vals,
        strict=True,
    ):
        assert (
            ds.SOPInstanceUID ==
            pffg.ConversionSourceAttributesSequence[0].ReferencedSOPInstanceUID
        )
        assert (
            pffg.FrameContentSequence[0].DimensionIndexValues ==
            list(expected_dim_vals)
        )

    assert len(converted.DimensionIndexSequence) == 2
    d1 = converted.DimensionIndexSequence[0]
    d2 = converted.DimensionIndexSequence[1]

    assert d1.DimensionIndexPointer == tag_for_keyword("SeriesNumber")
    assert d2.DimensionIndexPointer == tag_for_keyword("InstanceNumber")

    assert not hasattr(converted, "DimensionOrganizationType")


def test_unsorted():
    # Combining two series is valid if other attributes are consistent
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.PT, 1, True, True
    )

    # Reverse the order
    reversed_legacy_datasets = legacy_datasets[::-1]

    converted_sorted = LegacyConvertedEnhancedPETImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    # Frames should be sorted by image position
    for i, (ds, pffg) in enumerate(
        zip(
            reversed_legacy_datasets,
            converted_sorted.PerFrameFunctionalGroupsSequence,
        ),
        start=1
    ):
        frame_source_uid = (
            pffg.ConversionSourceAttributesSequence[0]
            .ReferencedSOPInstanceUID
        )
        assert frame_source_uid == ds.SOPInstanceUID
        assert pffg.FrameContentSequence[0].DimensionIndexValues == i

    converted_unsorted = LegacyConvertedEnhancedPETImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        include_dimension_index=False,
    )

    assert not hasattr(converted_unsorted, "DimensionIndexSequence")

    # Frames should be in same order they were passed
    for ds, pffg in zip(
        legacy_datasets,
        converted_unsorted.PerFrameFunctionalGroupsSequence,
    ):
        frame_source_uid = (
            pffg.ConversionSourceAttributesSequence[0]
            .ReferencedSOPInstanceUID
        )
        assert frame_source_uid == ds.SOPInstanceUID
        assert not hasattr(
            pffg.FrameContentSequence[0],
            "DimensionIndexValues"
        )


def test_duplicate_instance_number():
    # Combining two series is valid if other attributes are consistent
    data_generator = DicomGenerator(4)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.PT, 2, False, True
    )

    # Override instance number
    for ds in legacy_datasets:
        ds.InstanceNumber = 1

    converted = LegacyConvertedEnhancedPETImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    assert not hasattr(converted, "DimensionIndexSequence")


@pytest.mark.parametrize(
    'body_part_examined,region,expected_laterality',
    [
        # A paired structure, expect no laterality information
        ('ANTECUBITALV', Code('128553008', 'SCT', 'Antecubital vein'), ''),
        # An unpaired structure, expect laterality default of 'U'
        ('HEAD', Code('69536005', 'SCT', 'Head'), 'U'),
        # An unrecognized structure, expect no frame anatomy sequence
        ('FIFTHTENTACLE', None, ''),
    ]
)
def test_body_part_mapping(
    modality: Modality,
    body_part_examined: str,
    region: Code | None,
    expected_laterality: str,
):
    """Test that BodyPartExamined is correctly mapped to a coded
    AnatomicRegionSequence.

    """
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    for dcm in legacy_datasets:
        dcm.BodyPartExamined = body_part_examined

    converted = LegacyConvertedClass(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]

    if region is None:
        assert 'FrameAnatomySequence' not in sfgs
        assert converted.BodyPartExamined == body_part_examined
    else:
        assert hasattr(sfgs, 'FrameAnatomySequence')
        fr_an_seq = sfgs.FrameAnatomySequence[0]
        assert (
            fr_an_seq.AnatomicRegionSequence[0].CodeValue ==
            region.value
        )
        assert (
            fr_an_seq.AnatomicRegionSequence[0].CodeMeaning ==
            region.meaning
        )
        assert (
            fr_an_seq.AnatomicRegionSequence[0].CodingSchemeDesignator ==
            region.scheme_designator
        )
        assert fr_an_seq.FrameLaterality == expected_laterality

        # The body part examined should not be used
        assert "BodyPartExamined" not in converted


def test_laterality_from_region_modifier(modality: Modality):
    """Test that the laterality is correctly inferred from the
    AnatomicRegionSequence if present in the source file.

    """
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    region_item = Dataset()
    region_item.CodeMeaning = 'Kidney'
    region_item.CodeValue = '64033007'
    region_item.CodingSchemeDesignator = 'SCT'
    modifier_item = Dataset()
    modifier_item.CodeMeaning = 'Left'
    modifier_item.CodeValue = '7771000'
    modifier_item.CodingSchemeDesignator = 'SCT'
    region_item.AnatomicRegionModifierSequence = [modifier_item]

    for dcm in legacy_datasets:
        dcm.AnatomicRegionSequence = [deepcopy(region_item)]

    converted = LegacyConvertedClass(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    assert hasattr(sfgs, 'FrameAnatomySequence')
    fr_an_seq = sfgs.FrameAnatomySequence[0]
    assert (
        fr_an_seq.AnatomicRegionSequence[0].CodeValue ==
        '64033007'
    )
    assert (
        fr_an_seq.AnatomicRegionSequence[0].CodeMeaning ==
        'Kidney'
    )
    assert (
        fr_an_seq.AnatomicRegionSequence[0].CodingSchemeDesignator ==
        'SCT'
    )
    assert fr_an_seq.FrameLaterality == 'L'  # inferred from modifier


def test_laterality_from_structure_modifier(modality: Modality):
    """Test that the laterality is correctly inferred from the
    PrimaryAnatomicStructureSequence if present in the source file.

    """
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    region_item = Dataset()
    region_item.CodeMeaning = 'Thorax'
    region_item.CodeValue = '816094009'
    region_item.CodingSchemeDesignator = 'SCT'
    structure_item = Dataset()
    structure_item.CodeMeaning = 'Lung'
    structure_item.CodeValue = '39607008'
    structure_item.CodingSchemeDesignator = 'SCT'
    modifier_item = Dataset()
    modifier_item.CodeMeaning = 'Bilateral'
    modifier_item.CodeValue = '51440002'
    modifier_item.CodingSchemeDesignator = 'SCT'
    structure_item.PrimaryAnatomicStructureModifierSequence = [
        modifier_item
    ]

    for dcm in legacy_datasets:
        dcm.AnatomicRegionSequence = [deepcopy(region_item)]
        dcm.PrimaryAnatomicStructureSequence = [deepcopy(structure_item)]

    converted = LegacyConvertedClass(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    assert hasattr(sfgs, 'FrameAnatomySequence')
    fr_an_seq = sfgs.FrameAnatomySequence[0]
    assert (
        fr_an_seq.PrimaryAnatomicStructureSequence[0].CodeValue ==
        '39607008'
    )
    assert (
        fr_an_seq.PrimaryAnatomicStructureSequence[0].CodeMeaning ==
        'Lung'
    )
    assert (
        fr_an_seq
        .PrimaryAnatomicStructureSequence[0]
        .CodingSchemeDesignator ==
        'SCT'
    )
    assert fr_an_seq.FrameLaterality == 'B'  # inferred from modifier


def test_extra_referenced_series():
    """Test that any Referenced Series in the legacy dataset are copied over."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )

    ref_series_uid = UID()
    ref_series_item = Dataset()
    ref_series_item.SeriesInstanceUID = ref_series_uid
    ref_instance_uid = UID()
    ref_sop_class_uid = EnhancedMRImageStorage
    ref_instance_item = Dataset()
    ref_instance_item.ReferencedSOPInstanceUID = ref_instance_uid
    ref_instance_item.ReferencedSOPClassUID = ref_sop_class_uid
    ref_series_item.ReferencedInstanceSequence = [ref_instance_item]

    for ds in legacy_datasets:
        ds.ReferencedSeriesSequence = [ref_series_item]

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    # Should be 2 seres here: the legacy series and series
    # referenced in the legacy dataset
    assert len(converted.ReferencedSeriesSequence) == 2
    # First comes from the legacy series
    assert (
        converted.ReferencedSeriesSequence[0].SeriesInstanceUID ==
        legacy_datasets[0].SeriesInstanceUID
    )
    # The other comes from the series referenced in the legacy series
    ref_series_item = converted.ReferencedSeriesSequence[1]
    assert (
        ref_series_item.SeriesInstanceUID == ref_series_uid
    )
    ref_ins_seq = ref_series_item.ReferencedInstanceSequence
    assert len(ref_ins_seq) == 1
    assert ref_ins_seq[0].ReferencedSOPInstanceUID == ref_instance_uid
    assert ref_ins_seq[0].ReferencedSOPClassUID == ref_sop_class_uid


def test_studies_containing_other_referenced_instances():
    """Test that Studies Containing Other referenced in the legacy
    dataset are copied over.

    """
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )

    ref_study_uid = UID()
    ref_study_item = Dataset()
    ref_study_item.StudyInstanceUID = ref_study_uid
    ref_series_uid = UID()
    ref_series_item = Dataset()
    ref_series_item.SeriesInstanceUID = ref_series_uid
    ref_instance_uid = UID()
    ref_sop_class_uid = EnhancedMRImageStorage
    ref_instance_item = Dataset()
    ref_instance_item.ReferencedSOPInstanceUID = ref_instance_uid
    ref_instance_item.ReferencedSOPClassUID = ref_sop_class_uid
    ref_series_item.ReferencedInstanceSequence = [ref_instance_item]
    ref_study_item.ReferencedSeriesSequence = [ref_series_item]

    for ds in legacy_datasets:
        ds.StudiesContainingOtherReferencedInstancesSequence = [
            ref_study_item
        ]

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    # Should be 2 seres here: the legacy series and series
    # referenced in the legacy dataset
    ref_studies_seq = (
        converted
        .StudiesContainingOtherReferencedInstancesSequence
    )
    assert len(ref_studies_seq) == 1
    ref_series_seq = ref_studies_seq[0].ReferencedSeriesSequence
    assert ref_studies_seq[0].StudyInstanceUID == ref_study_uid
    ref_series_item = ref_series_seq[0]
    assert (
        ref_series_item.SeriesInstanceUID == ref_series_uid
    )
    ref_ins_seq = ref_series_item.ReferencedInstanceSequence
    assert len(ref_ins_seq) == 1
    assert (
        ref_ins_seq[0].ReferencedSOPInstanceUID ==
        ref_instance_uid
    )
    assert (
        ref_ins_seq[0].ReferencedSOPClassUID ==
        ref_sop_class_uid
    )


@pytest.mark.parametrize(
    "transfer_syntax_uid",
    [
        JPEG2000,
        JPEG2000Lossless,
        JPEGLSLossless,
        RLELossless,
    ]
)
def test_encapsulated(transfer_syntax_uid: UID):
    """Test encapsulated legacy datasets."""
    if transfer_syntax_uid in (JPEG2000, JPEG2000Lossless):
        pytest.importorskip('openjpeg')
    elif transfer_syntax_uid in (JPEGLSLossless, JPEGBaseline8Bit):
        pytest.importorskip('libjpeg')
    data_generator = DicomGenerator(5, row=32, col=32)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True, color=True, bytes_per_voxel=1,
    )

    compress_kwargs = {}
    if transfer_syntax_uid == JPEG2000:
        compress_kwargs["j2k_psnr"] = [10.0]

    for ds in legacy_datasets:
        ds.compress(transfer_syntax_uid, **compress_kwargs)

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    expected_pixels = np.stack(
        [ds.pixel_array for ds in reversed(legacy_datasets)]
    )
    assert np.array_equal(converted.pixel_array, expected_pixels)


@pytest.mark.parametrize("workers", [0, 1, 4])
def test_transcode(workers: int):
    """Test transcoding frames to a new transfer syntax"""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True,
    )

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        transfer_syntax_uid=RLELossless,
        workers=workers,
    )

    expected_pixels = np.stack(
        [ds.pixel_array for ds in reversed(legacy_datasets)]
    )
    assert np.array_equal(converted.pixel_array, expected_pixels)


@pytest.mark.parametrize(
    ["transfer_syntax_uid", "photometric_interpretation"],
    [
        (JPEG2000, 'YBR_ICT'),
        (JPEG2000Lossless, 'YBR_RCT'),
        (JPEGLSLossless, 'RGB'),
        (RLELossless, 'RGB'),
        (JPEGBaseline8Bit, 'YBR_FULL_422'),
    ]
)
@pytest.mark.parametrize("workers", [0, 1, 4])
def test_encode_rgb(
    workers: int,
    transfer_syntax_uid: str,
    photometric_interpretation: str,
):
    """Test encoding frames to a compressed transfer syntax"""
    if transfer_syntax_uid in (JPEG2000, JPEG2000Lossless):
        pytest.importorskip('openjpeg')
    elif transfer_syntax_uid in (JPEGLSLossless, JPEGBaseline8Bit):
        pytest.importorskip('libjpeg')

    data_generator = DicomGenerator(5, row=32, col=32)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True, color=True, bytes_per_voxel=1,
    )

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        transfer_syntax_uid=transfer_syntax_uid,
        workers=workers,
    )

    expected_pixels = np.stack(
        [ds.pixel_array for ds in reversed(legacy_datasets)]
    )
    if transfer_syntax_uid in (JPEG2000, JPEGBaseline8Bit):
        # Lossy transfer syntax: don't expect equality
        assert converted.pixel_array.shape == expected_pixels.shape
    else:
        assert np.array_equal(converted.pixel_array, expected_pixels)

    assert (
        converted.PhotometricInterpretation ==
        photometric_interpretation
    )

    if transfer_syntax_uid == JPEG2000:
        assert converted.LossyImageCompression == "01"
        assert converted.LossyImageCompressionMethod == "ISO_15444_1"
        assert "LossyImageCompressionRatio" in converted
    elif transfer_syntax_uid == JPEGBaseline8Bit:
        assert converted.LossyImageCompression == "01"
        assert converted.LossyImageCompressionMethod == "ISO_10918_1"
        assert "LossyImageCompressionRatio" in converted
    else:
        for kw in [
            "LossyImageCompression",
            "LossyImageCompressionMethod",
            "LossyImageCompressionRatio",
        ]:
            assert kw not in converted


@pytest.mark.parametrize(
    ["transfer_syntax_uid", "photometric_interpretation"],
    [
        (JPEG2000, 'YBR_ICT'),
        (JPEG2000Lossless, 'YBR_RCT'),
        (JPEGLSLossless, 'RGB'),
        (RLELossless, 'RGB'),
        (ExplicitVRLittleEndian, 'RGB'),
        (ImplicitVRLittleEndian, 'RGB'),
        (JPEGBaseline8Bit, 'YBR_FULL_422'),
    ]
)
@pytest.mark.parametrize("workers", [0, 1, 4])
def test_transcode_rgb(
    workers: int,
    transfer_syntax_uid: str,
    photometric_interpretation: str,
):
    """Test transcoding frames to a new transfer syntax
    from an existing lossy method."""
    if transfer_syntax_uid in (JPEG2000, JPEG2000Lossless):
        pytest.importorskip('openjpeg')
    elif transfer_syntax_uid in (JPEGLSLossless, JPEGBaseline8Bit):
        pytest.importorskip('libjpeg')

    data_generator = DicomGenerator(5, row=32, col=32)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True, color=True, bytes_per_voxel=1,
    )

    # Input datasets are lossy compressed
    for ds in legacy_datasets:
        ds.compress(JPEGLSNearLossless)

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets=legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        transfer_syntax_uid=transfer_syntax_uid,
        workers=workers,
    )

    expected_pixels = np.stack(
        [ds.pixel_array for ds in reversed(legacy_datasets)]
    )
    if transfer_syntax_uid in (JPEG2000, JPEGBaseline8Bit):
        # Lossy transfer syntax: don't expect equality
        assert converted.pixel_array.shape == expected_pixels.shape
    else:
        assert np.array_equal(converted.pixel_array, expected_pixels)

    assert (
        converted.PhotometricInterpretation ==
        photometric_interpretation
    )

    # Since input is lossy compressed, this should be set regardless of
    # whether the new transfer syntax is lossy
    assert converted.LossyImageCompression == "01"

    if transfer_syntax_uid == JPEG2000:
        assert converted.LossyImageCompressionMethod == [
            "ISO_14495_1",  # Original
            "ISO_15444_1",  # New
        ]
        assert isinstance(
            converted.LossyImageCompressionRatio,
            MultiValue,
        )
    elif transfer_syntax_uid == JPEGBaseline8Bit:
        assert converted.LossyImageCompression == "01"
        assert converted.LossyImageCompressionMethod == [
            "ISO_14495_1",  # Original
            "ISO_10918_1",  # New
        ]
        assert isinstance(
            converted.LossyImageCompressionRatio,
            MultiValue,
        )
    else:
        # New transfer syntax is lossy, so only information on the original
        # should be present
        assert converted.LossyImageCompressionMethod == "ISO_14495_1"
        assert not isinstance(
            converted.LossyImageCompressionRatio,
            MultiValue,
        )


def test_transcode_custom_workers():
    """Test transcoding frames with custom workers."""
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )

    with ProcessPoolExecutor(5) as workers:
        converted = LegacyConvertedEnhancedMRImage(
            legacy_datasets=legacy_datasets,
            series_instance_uid=UID(),
            series_number=1,
            sop_instance_uid=UID(),
            instance_number=1,
            transfer_syntax_uid=RLELossless,
            workers=workers,
        )

    expected_pixels = np.stack(
        [ds.pixel_array for ds in reversed(legacy_datasets)]
    )
    assert np.array_equal(converted.pixel_array, expected_pixels)


def test_enhanced_functional_groups():
    """Test functional groups from enhanced IODs."""
    # Some test files that have a lot of attributes that can be placed into the
    # enhanced CT functional groups
    ct_files = [
        get_testdata_file('dicomdirtests/77654033/CT2/17136', read=True),
        get_testdata_file('dicomdirtests/77654033/CT2/17196', read=True),
        get_testdata_file('dicomdirtests/77654033/CT2/17166', read=True),
    ]

    converted = LegacyConvertedEnhancedCTImage(
        ct_files,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
    )

    sfgs = (
        converted
        .SharedFunctionalGroupsSequence[0]
    )
    unassigned_shared_seq = (
        sfgs
        .UnassignedSharedConvertedAttributesSequence[0]
    )

    expected_attributes = [
        ('CTAcquisitionDetailsSequence', 'DataCollectionDiameter'),
        ('CTAcquisitionDetailsSequence', 'TableHeight'),
        ('CTGeometrySequence', 'DistanceSourceToDetector'),
        ('CTReconstructionSequence', 'ConvolutionKernel'),
        ('CTXRayDetailsSequence', 'KVP'),
    ]

    for seq_kw, attr_kw in expected_attributes:
        # Check the enhanced group is present and the element is not placed in
        # the unassigned groups
        seq = getattr(sfgs, seq_kw)[0]
        val = getattr(seq, attr_kw)
        orig_val = getattr(ct_files[0], attr_kw)
        assert val == orig_val

        assert not hasattr(unassigned_shared_seq, seq_kw)

    # Now try without the enhanced functional IOD
    converted = LegacyConvertedEnhancedCTImage(
        ct_files,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        include_enhanced_groups=False,
    )

    sfgs = (
        converted
        .SharedFunctionalGroupsSequence[0]
    )
    unassigned_shared_seq = (
        sfgs
        .UnassignedSharedConvertedAttributesSequence[0]
    )

    for seq_kw, attr_kw in expected_attributes:
        # Check the enhanced group is not present so the element is placed in
        # the unassigned groups
        assert not hasattr(sfgs, seq_kw)

        val = getattr(unassigned_shared_seq, attr_kw)
        orig_val = getattr(ct_files[0], attr_kw)
        assert val == orig_val


def test_from_dataset(modality: Modality) -> None:
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    output_series_uid = UID()
    output_sop_uid = UID()
    output_series_number = 23
    output_instance_number = 2
    series_description = 'Converted Series'

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=output_series_uid,
        sop_instance_uid=output_sop_uid,
        series_number=output_series_number,
        instance_number=output_instance_number,
        series_description=series_description,
    )

    reread = LegacyConvertedClass.from_dataset(
        write_and_read_dataset(converted)
    )

    assert isinstance(reread, LegacyConvertedClass)
    expected_pixels = np.stack(
        [ds.pixel_array for ds in reversed(legacy_datasets)]
    )
    assert np.array_equal(converted.pixel_array, expected_pixels)


def test_from_dataset_wrong_modality(modality: Modality) -> None:
    # Using the wrong modality should raise an error
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]

    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    output_series_uid = UID()
    output_sop_uid = UID()
    output_series_number = 23
    output_instance_number = 2
    series_description = 'Converted Series'

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=output_series_uid,
        sop_instance_uid=output_sop_uid,
        series_number=output_series_number,
        instance_number=output_instance_number,
        series_description=series_description,
    )

    # Choose wrong modality
    WrongLegacyConvertedClass = {
        Modality.PT: LegacyConvertedEnhancedCTImage,
        Modality.CT: LegacyConvertedEnhancedMRImage,
        Modality.MR: LegacyConvertedEnhancedPETImage,
    }[modality]

    msg = (
        "Dataset is not a Legacy Converted Enhanced "
        f"{WrongLegacyConvertedClass._MODALITY_NAME} image."
    )

    with pytest.raises(ValueError, match=msg):
        WrongLegacyConvertedClass.from_dataset(
            write_and_read_dataset(converted)
        )


@pytest.mark.parametrize("lazy", [True, False])
def test_read_function(modality: Modality, lazy: bool) -> None:
    LegacyConvertedClass = MODALITY_CLASS_MAP[modality]
    data_generator = DicomGenerator(5)
    legacy_datasets = data_generator.generate_mixed_framesets(
        modality, 1, True, True
    )

    output_series_uid = UID()
    output_sop_uid = UID()
    output_series_number = 23
    output_instance_number = 2
    series_description = 'Converted Series'

    converted = LegacyConvertedClass(
        legacy_datasets,
        series_instance_uid=output_series_uid,
        sop_instance_uid=output_sop_uid,
        series_number=output_series_number,
        instance_number=output_instance_number,
        series_description=series_description,
    )

    with BytesIO() as fp:
        converted.save_as(fp)
        fp.seek(0)
        reread = lceread(fp, lazy_frame_retrieval=lazy)

        assert isinstance(reread, LegacyConvertedClass)
        assert ('PixelData' in reread) == (not lazy)
        assert converted.pixel_array.shape == (5, 2, 2)

        # Request a list of legacy UIDs
        source_instance_uids = [ds.SOPInstanceUID for ds in legacy_datasets]
        retrieved_pixels = reread.get_pixels_by_legacy_source_instance(
            source_instance_uids
        )
        assert retrieved_pixels.shape == (5, 2, 2)

        # Request a single legacy UID
        retrieved_pixels = reread.get_pixels_by_legacy_source_instance(
            source_instance_uids[1],
        )
        assert retrieved_pixels.shape == (2, 2)

        # Request incorrect legacy UISs
        msg = (
            "One or more provided legacy SOP instance UIDs not "
            "found in the dataset."
        )
        with pytest.raises(ValueError, match=msg):
            reread.get_pixels_by_legacy_source_instance(
                ['1.2.3.4']
            )


def _convert_mr_with_attributes(
    include_enhanced_groups: bool = True,
    **attributes: Any,
) -> Dataset:
    """Convert a small MR series after setting attributes on every frame."""
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds in legacy_datasets:
        for keyword, value in attributes.items():
            setattr(ds, keyword, value)

    return LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
        include_enhanced_groups=include_enhanced_groups,
    )


def _get_fov_geometry_item(converted: Dataset) -> Dataset | None:
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    if 'MRFOVGeometrySequence' not in sfgs:
        return None
    return sfgs.MRFOVGeometrySequence[0]


@pytest.mark.parametrize(
    'matrix,phase_direction,expected_freq,expected_phase',
    [
        # Frequency along rows, phase along columns
        ([256, 0, 0, 192], 'COL', 256, 192),
        # Frequency along columns, phase along rows
        ([0, 256, 192, 0], 'ROW', 256, 192),
        # No phase direction available to cross-check
        ([256, 0, 0, 192], None, 256, 192),
        ([0, 128, 96, 0], None, 128, 96),
    ],
)
def test_acquisition_matrix_encoding_steps(
    matrix: list[int],
    phase_direction: str | None,
    expected_freq: int,
    expected_phase: int,
):
    attributes: dict[str, Any] = {'AcquisitionMatrix': matrix}
    if phase_direction is not None:
        attributes['InPlanePhaseEncodingDirection'] = phase_direction
    converted = _convert_mr_with_attributes(**attributes)

    item = _get_fov_geometry_item(converted)
    assert item is not None
    assert item.MRAcquisitionFrequencyEncodingSteps == expected_freq
    assert item.MRAcquisitionPhaseEncodingStepsInPlane == expected_phase
    # Not determinable from the acquisition matrix
    assert 'MRAcquisitionPhaseEncodingStepsOutOfPlane' not in item

    # The matrix is consumed and should not be duplicated as an unassigned
    # attribute
    assert 'AcquisitionMatrix' not in converted
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    unassigned = sfgs.get('UnassignedSharedConvertedAttributesSequence')
    if unassigned is not None:
        assert 'AcquisitionMatrix' not in unassigned[0]


@pytest.mark.parametrize(
    'matrix,phase_direction',
    [
        # Non-Cartesian / unspecified
        ([0, 0, 0, 0], None),
        # Both frequency values non-zero
        ([256, 256, 0, 192], None),
        # Both phase values non-zero
        ([256, 0, 192, 192], None),
        # No phase values
        ([256, 0, 0, 0], None),
        # Phase direction contradicts the populated slot
        ([256, 0, 0, 192], 'ROW'),
        ([0, 256, 192, 0], 'COL'),
        # Wrong number of values
        ([256, 0, 192], None),
    ],
)
def test_acquisition_matrix_uninterpretable(
    matrix: list[int],
    phase_direction: str | None,
    caplog: pytest.LogCaptureFixture,
):
    attributes: dict[str, Any] = {'AcquisitionMatrix': matrix}
    if phase_direction is not None:
        attributes['InPlanePhaseEncodingDirection'] = phase_direction

    with caplog.at_level('WARNING', logger='highdicom.legacy.sop'):
        converted = _convert_mr_with_attributes(**attributes)

    item = _get_fov_geometry_item(converted)
    if item is not None:
        assert 'MRAcquisitionFrequencyEncodingSteps' not in item
        assert 'MRAcquisitionPhaseEncodingStepsInPlane' not in item

    assert any('AcquisitionMatrix' in r.getMessage() for r in caplog.records)


def test_no_acquisition_matrix():
    converted = _convert_mr_with_attributes()

    item = _get_fov_geometry_item(converted)
    if item is not None:
        assert 'MRAcquisitionFrequencyEncodingSteps' not in item
        assert 'MRAcquisitionPhaseEncodingStepsInPlane' not in item


@pytest.mark.parametrize(
    'n_steps,percent_sampling',
    [
        # Values seen in real data from different vendors, none of which
        # should influence the result:
        (164, 100),  # larger than the matrix phase dimension
        (32, None),  # reduced (parallel imaging)
        (192, 50),  # inconsistent with PercentSampling
        (None, 60),
    ],
)
def test_number_of_phase_encoding_steps_ignored(
    n_steps: int | None,
    percent_sampling: float | None,
    caplog: pytest.LogCaptureFixture,
):
    """The in-plane phase steps come from the acquisition matrix alone, and
    neither NumberOfPhaseEncodingSteps nor PercentSampling are used to
    override or cross-check it."""
    attributes: dict[str, Any] = {
        'AcquisitionMatrix': [256, 0, 0, 192],
        'InPlanePhaseEncodingDirection': 'COL',
    }
    if n_steps is not None:
        attributes['NumberOfPhaseEncodingSteps'] = n_steps
    if percent_sampling is not None:
        attributes['PercentSampling'] = percent_sampling

    with caplog.at_level('WARNING', logger='highdicom.legacy.sop'):
        converted = _convert_mr_with_attributes(**attributes)

    item = _get_fov_geometry_item(converted)
    assert item is not None
    assert item.MRAcquisitionFrequencyEncodingSteps == 256
    assert item.MRAcquisitionPhaseEncodingStepsInPlane == 192

    # No spurious warnings about the unused attributes
    assert not any(
        'PhaseEncodingSteps' in r.getMessage() or
        'PercentSampling' in r.getMessage()
        for r in caplog.records
    )


def test_acquisition_matrix_only_source_creates_group():
    """The group should be created even if the matrix is the only source."""
    converted = _convert_mr_with_attributes(
        AcquisitionMatrix=[0, 256, 192, 0],
    )

    item = _get_fov_geometry_item(converted)
    assert item is not None
    assert item.MRAcquisitionFrequencyEncodingSteps == 256
    assert item.MRAcquisitionPhaseEncodingStepsInPlane == 192


@pytest.mark.parametrize(
    'keyword,value,expected',
    [
        ('InversionTime', 40.0, [40.0]),
        ('InversionTime', 2500, [2500.0]),
        ('InversionTimes', [100.0, 200.0], [100.0, 200.0]),
    ],
)
def test_inversion_times(keyword: str, value: Any, expected: list[float]):
    converted = _convert_mr_with_attributes(**{keyword: value})

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    item = sfgs.MRModifierSequence[0]
    assert np.atleast_1d(item.InversionTimes).tolist() == expected
    assert keyword not in converted


@pytest.mark.parametrize(
    'frequency',
    [63.831639, 127.780301, 298.0, 2.7],
)
def test_transmitter_frequency(frequency: float):
    converted = _convert_mr_with_attributes(ImagingFrequency=frequency)

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    item = sfgs.MRImagingModifierSequence[0]
    assert item.TransmitterFrequency == pytest.approx(frequency)
    assert 'ImagingFrequency' not in converted


def test_transmitter_frequency_prefers_transmitter_keyword():
    converted = _convert_mr_with_attributes(
        TransmitterFrequency=63.9,
        ImagingFrequency=64.0,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    item = sfgs.MRImagingModifierSequence[0]
    assert item.TransmitterFrequency == pytest.approx(63.9)


def test_imaging_modifier_sequence_combines_attributes():
    """PixelBandwidth and TransmitterFrequency share a functional group, so
    neither should overwrite the other."""
    converted = _convert_mr_with_attributes(
        PixelBandwidth=122.0,
        ImagingFrequency=63.831639,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    item = sfgs.MRImagingModifierSequence[0]
    assert item.PixelBandwidth == pytest.approx(122.0)
    assert item.TransmitterFrequency == pytest.approx(63.831639)


@pytest.mark.parametrize(
    'keyword,value,dest_seq,dest_kw',
    [
        # Values are copied as-is, even if they look implausible
        ('InversionTime', 0.0, 'MRModifierSequence', 'InversionTimes'),
        (
            'ImagingFrequency',
            638536410,
            'MRImagingModifierSequence',
            'TransmitterFrequency',
        ),
    ],
)
def test_values_copied_without_validation(
    keyword: str,
    value: float,
    dest_seq: str,
    dest_kw: str,
):
    converted = _convert_mr_with_attributes(**{keyword: value})

    item = converted.SharedFunctionalGroupsSequence[0][dest_seq][0]
    assert np.atleast_1d(item[dest_kw].value).tolist() == [value]


def _get_unassigned_shared_item(converted: Dataset) -> Dataset:
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    return sfgs.UnassignedSharedConvertedAttributesSequence[0]


@pytest.mark.parametrize(
    'scan_options,expected',
    [
        ('PFP', {'PartialFourier': 'YES', 'PartialFourierDirection': 'PHASE'}),
        (
            'PFF',
            {'PartialFourier': 'YES', 'PartialFourierDirection': 'FREQUENCY'},
        ),
        (
            ['PFF', 'PFP'],
            {
                'PartialFourier': 'YES',
                'PartialFourierDirection': 'COMBINATION',
            },
        ),
        ('SP', {'SpatialPresaturation': 'SLAB'}),
        (
            ['FAST_GEMS', 'SAT_GEMS', 'PFF', 'FS'],
            {
                'PartialFourier': 'YES',
                'PartialFourierDirection': 'FREQUENCY',
                'SpatialPresaturation': 'SLAB',
            },
        ),
        ('SAT1', {'SpatialPresaturation': 'SLAB'}),
        (['PFP', 'SAT2'], {
            'PartialFourier': 'YES',
            'PartialFourierDirection': 'PHASE',
            'SpatialPresaturation': 'SLAB',
        }),
    ],
)
def test_scan_options_mr_modifier(
    scan_options: str | list[str],
    expected: dict[str, str],
):
    converted = _convert_mr_with_attributes(ScanOptions=scan_options)

    item = converted.SharedFunctionalGroupsSequence[0].MRModifierSequence[0]
    for kw, value in expected.items():
        assert item[kw].value == value

    # Only positive inference: nothing else is set
    assert set(item.dir()) == set(expected.keys())

    # Original attribute is retained
    assert 'ScanOptions' in _get_unassigned_shared_item(converted)


@pytest.mark.parametrize(
    'scan_options',
    [
        # Ambiguous or unmapped values
        'FC',
        'CG',
        'RG',
        'PPG',
        'PER',
        'OTHER',
        ['FAST_GEMS', 'TRF_GEMS', 'FILTERED_GEMS'],
        # Maps to the pulse sequence module only
        'FS',
    ],
)
def test_scan_options_unmapped(scan_options: str | list[str]):
    converted = _convert_mr_with_attributes(ScanOptions=scan_options)

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    assert 'MRModifierSequence' not in sfgs
    assert 'ScanOptions' in _get_unassigned_shared_item(converted)


@pytest.mark.parametrize(
    'scanning_sequence,expected',
    [
        ('IR', 'YES'),
        (['SE', 'IR'], 'YES'),
        ('SE', None),
        (['GR', 'EP'], None),
    ],
)
def test_scanning_sequence_inversion_recovery(
    scanning_sequence: str | list[str],
    expected: str | None,
):
    converted = _convert_mr_with_attributes(
        ScanningSequence=scanning_sequence
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    if expected is None:
        assert 'MRModifierSequence' not in sfgs
    else:
        item = sfgs.MRModifierSequence[0]
        assert item.InversionRecovery == expected
    assert 'ScanningSequence' in _get_unassigned_shared_item(converted)


def test_mr_modifier_combines_inversion_attributes():
    converted = _convert_mr_with_attributes(
        ScanningSequence=['SE', 'IR'],
        InversionTime=2500.0,
        ScanOptions='PFP',
    )

    item = converted.SharedFunctionalGroupsSequence[0].MRModifierSequence[0]
    assert item.InversionRecovery == 'YES'
    assert np.atleast_1d(item.InversionTimes).tolist() == [2500.0]
    assert item.PartialFourier == 'YES'


def test_scan_options_per_frame():
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    values = ['PFP', 'PFF', 'NONE']
    for ds, value in zip(legacy_datasets, values):
        ds.ScanOptions = value

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    assert 'MRModifierSequence' not in sfgs

    directions = []
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        if 'MRModifierSequence' in pffg:
            directions.append(
                pffg.MRModifierSequence[0].PartialFourierDirection
            )
        else:
            directions.append(None)
    # Frames may be re-ordered during conversion
    assert sorted(directions, key=str) == sorted(
        ['PHASE', 'FREQUENCY', None], key=str
    )


@pytest.mark.parametrize(
    'attributes,expected',
    [
        ({'ScanOptions': 'FS'}, {'SpectrallySelectedSuppression': 'FAT'}),
        (
            {'ScanOptions': ['PFP', 'FS']},
            {'SpectrallySelectedSuppression': 'FAT'},
        ),
        (
            {'SequenceVariant': 'TRSS'},
            {'SteadyStatePulseSequence': 'TIME_REVERSED'},
        ),
        (
            {'SequenceVariant': ['SK', 'SP', 'OSP'], 'MRAcquisitionType': '2D'},
            {'OversamplingPhase': '2D', 'MRAcquisitionType': '2D'},
        ),
        # Oversampling direction is ambiguous in 3D
        (
            {'SequenceVariant': ['SK', 'SP', 'OSP'], 'MRAcquisitionType': '3D'},
            {'MRAcquisitionType': '3D'},
        ),
        # Oversampling direction is unknown without the acquisition type
        ({'SequenceVariant': 'OSP'}, {}),
        # Ambiguous values
        ({'SequenceVariant': ['SS', 'SK', 'MTC', 'MP']}, {}),
        ({'ScanOptions': ['PER', 'FC', 'SP']}, {}),
    ],
)
def test_mr_pulse_sequence_module(
    attributes: dict[str, Any],
    expected: dict[str, str],
):
    converted = _convert_mr_with_attributes(**attributes)

    pulse_sequence_keywords = [
        'MRAcquisitionType',
        'SpectrallySelectedSuppression',
        'SteadyStatePulseSequence',
        'OversamplingPhase',
        'EchoPulseSequence',
        'EchoPlanarPulseSequence',
        'PulseSequenceName',
        'SegmentedKSpaceTraversal',
        'RectilinearPhaseEncodeReordering',
    ]
    for kw in pulse_sequence_keywords:
        if kw in expected:
            assert converted[kw].value == expected[kw]
        else:
            assert kw not in converted

    # Original attributes are retained, except MRAcquisitionType, which
    # is copied directly
    unassigned = _get_unassigned_shared_item(converted)
    for kw in ['ScanOptions', 'SequenceVariant']:
        if kw in attributes:
            assert kw in unassigned
    assert 'MRAcquisitionType' not in unassigned


def test_mr_pulse_sequence_module_per_frame_values():
    """Image-level values are only derived from shared legacy values."""
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds, value in zip(legacy_datasets, ['FS', 'NONE', 'FS']):
        ds.ScanOptions = value

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    assert 'SpectrallySelectedSuppression' not in converted


def test_mr_pulse_sequence_module_requires_enhanced_groups():
    attributes = {
        'ScanOptions': ['PFP', 'FS', 'SP'],
        'SequenceVariant': ['TRSS', 'OSP'],
        'ScanningSequence': 'IR',
        'MRAcquisitionType': '2D',
    }

    converted = _convert_mr_with_attributes(
        include_enhanced_groups=False,
        **attributes,
    )

    for kw in [
        'SpectrallySelectedSuppression',
        'SteadyStatePulseSequence',
        'OversamplingPhase',
        'MRAcquisitionType',
    ]:
        assert kw not in converted
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    assert 'MRModifierSequence' not in sfgs

    unassigned = _get_unassigned_shared_item(converted)
    for kw in attributes:
        assert kw in unassigned


@pytest.mark.parametrize(
    'keyword,empty_value',
    [
        # Text VRs are read by pydicom as an empty string, not None
        ('MRAcquisitionType', ''),
        ('ScanOptions', ''),
        ('ReceiveCoilName', ''),
        ('EchoTime', None),
        ('ReferencedImageSequence', []),
    ],
)
def test_empty_attributes_treated_as_absent(keyword: str, empty_value: Any):
    converted = _convert_mr_with_attributes(**{keyword: empty_value})

    assert keyword not in converted
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    for seq in [
        'MREchoSequence',
        'MRReceiveCoilSequence',
        'MRModifierSequence',
        'ReferencedImageSequence',
    ]:
        assert seq not in sfgs
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        assert 'ReferencedImageSequence' not in pffg


def test_empty_and_absent_attributes_are_consistent():
    """An attribute that is empty in some datasets and absent in others is
    not treated as varying between frames."""
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    legacy_datasets[0].ReceiveCoilName = ''
    legacy_datasets[1].ReceiveCoilName = None

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    for pffg in converted.PerFrameFunctionalGroupsSequence:
        assert 'MRReceiveCoilSequence' not in pffg


def test_empty_attribute_in_some_frames():
    """Empty values behave the same way as missing values in some frames."""
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds, value in zip(legacy_datasets, ['Coil1', '', 'Coil1']):
        ds.ReceiveCoilName = value

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    coil_names = []
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        if 'MRReceiveCoilSequence' in pffg:
            coil_names.append(pffg.MRReceiveCoilSequence[0].ReceiveCoilName)
        else:
            coil_names.append(None)
    assert sorted(coil_names, key=str) == ['Coil1', 'Coil1', None]


@pytest.mark.parametrize(
    'scanning_sequence,expected',
    [
        ('SE', {'EchoPulseSequence': 'SPIN'}),
        ('GR', {'EchoPulseSequence': 'GRADIENT'}),
        (['SE', 'GR'], {'EchoPulseSequence': 'BOTH'}),
        (['SE', 'IR'], {'EchoPulseSequence': 'SPIN'}),
        (
            ['SE', 'EP'],
            {'EchoPulseSequence': 'SPIN', 'EchoPlanarPulseSequence': 'YES'},
        ),
        (
            ['GR', 'EP'],
            {
                'EchoPulseSequence': 'GRADIENT',
                'EchoPlanarPulseSequence': 'YES',
            },
        ),
        # Echo category cannot be determined from these alone
        ('EP', {'EchoPlanarPulseSequence': 'YES'}),
        ('IR', {}),
        ('RM', {}),
    ],
)
def test_scanning_sequence_mr_pulse_sequence(
    scanning_sequence: str | list[str],
    expected: dict[str, str],
):
    converted = _convert_mr_with_attributes(
        ScanningSequence=scanning_sequence
    )

    for kw in ['EchoPulseSequence', 'EchoPlanarPulseSequence']:
        if kw in expected:
            assert converted[kw].value == expected[kw]
        else:
            assert kw not in converted

    # Original attribute is retained
    assert 'ScanningSequence' in _get_unassigned_shared_item(converted)


def test_scanning_sequence_per_frame_values():
    """Image-level values are only derived from shared legacy values."""
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds, value in zip(legacy_datasets, ['SE', 'GR', 'SE']):
        ds.ScanningSequence = value

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    assert 'EchoPulseSequence' not in converted


@pytest.mark.parametrize(
    'attributes,expected',
    [
        ({'SequenceName': '*tse2d1_2'}, '*tse2d1_2'),
        ({'PulseSequenceName': 'TSE'}, 'TSE'),
        ({'PulseSequenceName': 'TSE', 'SequenceName': '*tse2d1_2'}, 'TSE'),
        # Empty values are treated as absent
        ({'PulseSequenceName': '', 'SequenceName': '*tse2d1_2'}, '*tse2d1_2'),
        ({'SequenceName': ''}, None),
    ],
)
def test_pulse_sequence_name(attributes: dict[str, str], expected: str | None):
    converted = _convert_mr_with_attributes(**attributes)

    if expected is None:
        assert 'PulseSequenceName' not in converted
    else:
        assert converted.PulseSequenceName == expected

    # SequenceName is only consumed if it was the source of the value
    unassigned = _get_unassigned_shared_item(converted)
    used_sequence_name = (
        expected is not None and
        attributes.get('SequenceName') == expected and
        not attributes.get('PulseSequenceName')
    )
    if 'SequenceName' in attributes:
        assert ('SequenceName' in unassigned) != used_sequence_name


def test_pulse_sequence_name_requires_enhanced_groups():
    converted = _convert_mr_with_attributes(
        include_enhanced_groups=False,
        SequenceName='*tse2d1_2',
        ScanningSequence=['SE', 'EP'],
    )

    for kw in [
        'PulseSequenceName',
        'EchoPulseSequence',
        'EchoPlanarPulseSequence',
    ]:
        assert kw not in converted
    unassigned = _get_unassigned_shared_item(converted)
    assert unassigned.SequenceName == '*tse2d1_2'


def _get_timing_item(converted: Dataset) -> Dataset | None:
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    if 'MRTimingAndRelatedParametersSequence' not in sfgs:
        return None
    return sfgs.MRTimingAndRelatedParametersSequence[0]


def test_gradient_output():
    converted = _convert_mr_with_attributes(dBdt=20.5)

    item = _get_timing_item(converted)
    assert item is not None
    assert item.GradientOutput == pytest.approx(20.5)
    assert item.GradientOutputType == 'DB_DT'
    assert 'dBdt' not in _get_unassigned_shared_item(converted)


def test_sar():
    converted = _convert_mr_with_attributes(SAR=1.25)

    item = _get_timing_item(converted)
    assert item is not None
    assert len(item.SpecificAbsorptionRateSequence) == 1
    sar_item = item.SpecificAbsorptionRateSequence[0]
    assert sar_item.SpecificAbsorptionRateDefinition == 'IEC_WHOLE_BODY'
    assert sar_item.SpecificAbsorptionRateValue == pytest.approx(1.25)


def test_gradient_output_and_sar_combined():
    converted = _convert_mr_with_attributes(dBdt=20.5, SAR=1.25)

    item = _get_timing_item(converted)
    assert item.GradientOutput == pytest.approx(20.5)
    assert item.GradientOutputType == 'DB_DT'
    sar_item = item.SpecificAbsorptionRateSequence[0]
    assert sar_item.SpecificAbsorptionRateValue == pytest.approx(1.25)


def test_no_gradient_output_or_sar():
    converted = _convert_mr_with_attributes()

    item = _get_timing_item(converted)
    if item is not None:
        assert 'GradientOutput' not in item
        assert 'GradientOutputType' not in item
        assert 'SpecificAbsorptionRateSequence' not in item


def test_sar_per_frame():
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds, value in zip(legacy_datasets, [1.0, 2.0, 3.0]):
        ds.SAR = value

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    assert 'MRTimingAndRelatedParametersSequence' not in sfgs
    values = sorted(
        pffg.MRTimingAndRelatedParametersSequence[0]
        .SpecificAbsorptionRateSequence[0]
        .SpecificAbsorptionRateValue
        for pffg in converted.PerFrameFunctionalGroupsSequence
    )
    assert values == pytest.approx([1.0, 2.0, 3.0])


@pytest.mark.parametrize('keyword', ['dBdt', 'SAR'])
def test_empty_gradient_output_and_sar(keyword: str):
    converted = _convert_mr_with_attributes(**{keyword: None})

    item = _get_timing_item(converted)
    if item is not None:
        assert 'GradientOutput' not in item
        assert 'GradientOutputType' not in item
        assert 'SpecificAbsorptionRateSequence' not in item


def _get_cardiac_sync_item(converted: Dataset) -> Dataset | None:
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    if 'CardiacSynchronizationSequence' not in sfgs:
        return None
    return sfgs.CardiacSynchronizationSequence[0]


def test_cardiac_synchronization():
    converted = _convert_mr_with_attributes(
        TriggerTime=250.0,
        NominalInterval=1000.0,
        HeartRate=60,
        LowRRValue=900,
        HighRRValue=1100,
        IntervalsAcquired=12,
        IntervalsRejected=2,
    )

    item = _get_cardiac_sync_item(converted)
    assert item is not None
    assert item.NominalCardiacTriggerDelayTime == pytest.approx(250.0)
    assert item.RRIntervalTimeNominal == pytest.approx(1000.0)
    assert item.NominalPercentageOfCardiacPhase == pytest.approx(25.0)
    assert item.HeartRate == 60
    assert item.LowRRValue == 900
    assert item.HighRRValue == 1100
    assert item.IntervalsAcquired == 12
    assert item.IntervalsRejected == 2

    unassigned = _get_unassigned_shared_item(converted)
    for kw in [
        'TriggerTime',
        'NominalInterval',
        'HeartRate',
        'LowRRValue',
        'HighRRValue',
        'IntervalsAcquired',
        'IntervalsRejected',
    ]:
        assert kw not in unassigned


def test_cardiac_synchronization_trigger_time_only():
    converted = _convert_mr_with_attributes(TriggerTime=250.0)

    item = _get_cardiac_sync_item(converted)
    assert item is not None
    assert item.NominalCardiacTriggerDelayTime == pytest.approx(250.0)
    assert 'RRIntervalTimeNominal' not in item
    assert 'NominalPercentageOfCardiacPhase' not in item


def test_cardiac_synchronization_zero_nominal_interval():
    converted = _convert_mr_with_attributes(
        TriggerTime=0.0,
        NominalInterval=0.0,
    )

    item = _get_cardiac_sync_item(converted)
    assert item is not None
    assert item.NominalCardiacTriggerDelayTime == pytest.approx(0.0)
    assert item.RRIntervalTimeNominal == pytest.approx(0.0)
    assert 'NominalPercentageOfCardiacPhase' not in item


@pytest.mark.parametrize(
    'attributes',
    [
        {},
        {'TriggerTime': None},
    ],
)
def test_cardiac_synchronization_absent(attributes: dict[str, Any]):
    converted = _convert_mr_with_attributes(**attributes)

    assert _get_cardiac_sync_item(converted) is None
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        assert 'CardiacSynchronizationSequence' not in pffg


def test_cardiac_synchronization_requires_trigger_time_when_strict():
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds in legacy_datasets:
        ds.HeartRate = 60

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=True,
    )

    assert _get_cardiac_sync_item(converted) is None
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        assert 'CardiacSynchronizationSequence' not in pffg


def test_cardiac_synchronization_per_frame():
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds, trigger_time in zip(legacy_datasets, [100.0, 300.0, 500.0]):
        ds.TriggerTime = trigger_time
        ds.NominalInterval = 1000.0

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    assert _get_cardiac_sync_item(converted) is None
    pairs = sorted(
        (
            float(item.NominalCardiacTriggerDelayTime),
            float(item.NominalPercentageOfCardiacPhase),
        )
        for item in (
            pffg.CardiacSynchronizationSequence[0]
            for pffg in converted.PerFrameFunctionalGroupsSequence
        )
    )
    assert pairs == pytest.approx([(100.0, 10.0), (300.0, 30.0), (500.0, 50.0)])


def test_cardiac_synchronization_pet():
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.PT, 1, True, True
    )
    for ds in legacy_datasets:
        ds.TriggerTime = 200.0
        ds.NominalInterval = 800.0

    converted = LegacyConvertedEnhancedPETImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    item = _get_cardiac_sync_item(converted)
    assert item is not None
    assert item.NominalCardiacTriggerDelayTime == pytest.approx(200.0)
    assert item.RRIntervalTimeNominal == pytest.approx(800.0)
    assert item.NominalPercentageOfCardiacPhase == pytest.approx(25.0)


@pytest.mark.parametrize(
    'trigger_time,expected_offset',
    [
        (250.0, timedelta(milliseconds=250)),
        (12.5, timedelta(microseconds=12500)),
        (0.0, timedelta(0)),
    ],
)
def test_frame_acquisition_datetime_trigger_time(
    trigger_time: float,
    expected_offset: timedelta,
):
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    # Trigger time is only used if acquisition date and time are shared
    for ds in legacy_datasets:
        ds.AcquisitionDate = legacy_datasets[0].AcquisitionDate
        ds.AcquisitionTime = legacy_datasets[0].AcquisitionTime
        ds.TriggerTime = trigger_time

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    acquisition_datetime = datetime.combine(
        DA(legacy_datasets[0].AcquisitionDate),
        TM(legacy_datasets[0].AcquisitionTime),
    )
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        frame_content = pffg.FrameContentSequence[0]
        assert (
            frame_content.FrameAcquisitionDateTime ==
            acquisition_datetime + expected_offset
        )


def _make_rule(
    name: str = 'my-rule',
    destination_keyword: str = 'SpatialPresaturation',
    destination_sequence_keyword: str | None = 'MRModifierSequence',
    source_tags: list[Any] | None = None,
    mapping: Any = None,
) -> HarmonizationRule:
    if source_tags is None:
        source_tags = ['ScanOptions']
    return HarmonizationRule(
        name=name,
        destination_keyword=destination_keyword,
        destination_sequence_keyword=destination_sequence_keyword,
        source_tags=source_tags,
        mapping=mapping,
    )


def _convert_mr_with_rules(
    attributes: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Dataset:
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds in legacy_datasets:
        for keyword, value in (attributes or {}).items():
            setattr(ds, keyword, value)

    return LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
        **kwargs,
    )


def _get_modifier_item(converted: Dataset) -> Dataset | None:
    sfgs = converted.SharedFunctionalGroupsSequence[0]
    if 'MRModifierSequence' not in sfgs:
        return None
    return sfgs.MRModifierSequence[0]


def test_harmonization_rule_single_tag_without_mapping():
    rule = HarmonizationRule(
        'philips-etl',
        'RFEchoTrainLength',
        'MRTimingAndRelatedParametersSequence',
        [Tag(0x2001, 0x1082)],
        private_creator_name='Philips Imaging DD 001',
    )

    assert rule.name == 'philips-etl'
    assert rule.mapping is None
    assert rule.description is None
    # Variable position bits of the private tag are masked
    assert rule.source_tags == [Tag(0x2001, 0x0082)]


def test_harmonization_rule_multiple_tags_without_mapping():
    with pytest.raises(TypeError, match="'mapping' must be provided"):
        HarmonizationRule(
            'philips-etl',
            'RFEchoTrainLength',
            'MRTimingAndRelatedParametersSequence',
            [Tag(0x2001, 0x1082), Tag(0x2001, 0x1013)],
            private_creator_name='Philips Imaging DD 001',
        )


def test_harmonization_rule_multiple_tags_with_mapping():
    rule = HarmonizationRule(
        'philips-etl',
        'RFEchoTrainLength',
        'MRTimingAndRelatedParametersSequence',
        [Tag(0x2001, 0x1082), Tag(0x2001, 0x1013)],
        private_creator_name='Philips Imaging DD 001',
        mapping=lambda etl, epi_factor: etl,
        description='Test rule',
    )

    assert len(rule.source_tags) == 2
    assert rule.description == 'Test rule'


def test_harmonization_rule_keyword_source_tags():
    rule = _make_rule(source_tags=['ScanOptions', Tag('SequenceVariant')],
                      mapping=lambda a, b: None)

    assert rule.source_tags == [Tag('ScanOptions'), Tag('SequenceVariant')]


def test_harmonization_rule_invalid_source_keyword():
    with pytest.raises(ValueError, match='not a valid DICOM keyword'):
        _make_rule(source_tags=['NotAKeyword'])


def test_harmonization_rule_private_tags_require_creator():
    with pytest.raises(TypeError, match='private_creator_name'):
        _make_rule(source_tags=[Tag(0x2001, 0x1082)])


@pytest.mark.parametrize(
    'name',
    ['a', 'rule1', 'ge-spatial-presaturation', '3d-rule'],
)
def test_harmonization_rule_valid_names(name: str):
    assert _make_rule(name=name).name == name


@pytest.mark.parametrize(
    'name',
    ['', 'Rule', 'my_rule', 'my rule', '-rule', 'rule-', 'my--rule'],
)
def test_harmonization_rule_invalid_names(name: str):
    with pytest.raises(ValueError, match='Invalid rule name'):
        _make_rule(name=name)


def test_harmonization_rule_invalid_destination_sequence():
    with pytest.raises(ValueError, match='not a valid DICOM keyword'):
        _make_rule(destination_sequence_keyword='NotASequence')


def test_harmonization_rule_repr():
    assert repr(_make_rule()) == (
        "HarmonizationRule('my-rule' -> MRModifierSequence > "
        "SpatialPresaturation)"
    )
    image_level = _make_rule(
        destination_keyword='CoverageOfKSpace',
        destination_sequence_keyword=None,
    )
    assert repr(image_level) == (
        "HarmonizationRule('my-rule' -> CoverageOfKSpace)"
    )


def test_get_default_harmonization_rules():
    rules = get_default_harmonization_rules('MR')

    names = [r.name for r in rules]
    assert len(names) == len(set(names))
    for name in [
        'partial-fourier',
        'partial-fourier-direction',
        'spatial-presaturation',
        'ge-spatial-presaturation',
        'siemens-spatial-presaturation',
        'echo-pulse-sequence',
    ]:
        assert name in names
    assert all(isinstance(r, HarmonizationRule) for r in rules)

    # A copy is returned
    rules.clear()
    assert len(get_default_harmonization_rules('MR')) > 0


@pytest.mark.parametrize('modality', ['CT', 'PT'])
def test_get_default_harmonization_rules_other_modalities(modality: str):
    assert get_default_harmonization_rules(modality) == []


def test_get_default_harmonization_rules_invalid_modality():
    with pytest.raises(ValueError, match='Unsupported modality'):
        get_default_harmonization_rules('US')


def test_mr_default_config():
    assert type(MR_DEFAULT_CONFIG) is MRVendorConfig
    assert len(MR_DEFAULT_CONFIG.harmonization_rules) == sum(
        len(c.harmonization_rules) for c in MR_VENDOR_CONFIGS
    )


def test_combine_vendor_configs_duplicate_names():
    config_a = MRVendorConfig(name='A', harmonization_rules=[_make_rule()])
    config_b = MRVendorConfig(name='B', harmonization_rules=[_make_rule()])

    with pytest.raises(ValueError, match="'my-rule'"):
        combine_vendor_configs([config_a, config_b])


def test_combine_vendor_configs_order():
    config_a = MRVendorConfig(
        name='A',
        harmonization_rules=[_make_rule('rule-1'), _make_rule('rule-2')],
    )
    config_b = MRVendorConfig(
        name='B',
        harmonization_rules=[_make_rule('rule-3')],
    )

    combined = combine_vendor_configs([config_a, config_b], name='both')

    assert type(combined) is MRVendorConfig
    assert combined.name == 'both'
    assert [r.name for r in combined.harmonization_rules] == [
        'rule-1', 'rule-2', 'rule-3'
    ]


def test_combine_vendor_configs_empty():
    with pytest.raises(ValueError, match='At least one'):
        combine_vendor_configs([])


def test_combine_vendor_configs_mixed_types():
    @dataclass(frozen=True)
    class OtherVendorConfig(_BaseVendorConfig):
        pass

    with pytest.raises(TypeError, match='same type'):
        combine_vendor_configs(
            [MRVendorConfig(name='A'), OtherVendorConfig(name='B')]
        )


def test_harmonization_private_tag_without_mapping():
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds in legacy_datasets:
        block = ds.private_block(
            0x2001,
            'Philips Imaging DD 001',
            create=True,
        )
        block.add_new(0x82, 'IS', 96)

    rule = HarmonizationRule(
        'philips-etl',
        'RFEchoTrainLength',
        'MRTimingAndRelatedParametersSequence',
        [Tag(0x2001, 0x1082)],
        private_creator_name='Philips Imaging DD 001',
    )
    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
        harmonization_rules=[rule],
    )

    item = _get_timing_item(converted)
    assert item is not None
    assert item.RFEchoTrainLength == 96


def test_harmonization_private_tag_skip_private_attributes():
    """Rules using private tags do not apply if private attributes are
    skipped."""
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds in legacy_datasets:
        block = ds.private_block(
            0x2001,
            'Philips Imaging DD 001',
            create=True,
        )
        block.add_new(0x82, 'IS', 96)

    rule = HarmonizationRule(
        'philips-etl',
        'RFEchoTrainLength',
        'MRTimingAndRelatedParametersSequence',
        [Tag(0x2001, 0x1082)],
        private_creator_name='Philips Imaging DD 001',
    )
    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
        skip_private_attributes=True,
        harmonization_rules=[rule],
    )

    item = _get_timing_item(converted)
    assert item is None or 'RFEchoTrainLength' not in item


def test_user_rule_applied():
    rule = _make_rule(
        destination_keyword='MagnetizationTransfer',
        mapping=lambda scan_options: 'OFF_RESONANCE',
    )
    converted = _convert_mr_with_rules(
        {'ScanOptions': 'OTHER'},
        harmonization_rules=[rule],
    )

    item = _get_modifier_item(converted)
    assert item.MagnetizationTransfer == 'OFF_RESONANCE'
    # Source attribute is retained
    assert 'ScanOptions' in _get_unassigned_shared_item(converted)


def test_user_rule_takes_precedence_over_default():
    rule = _make_rule(mapping=lambda scan_options: 'NONE')
    converted = _convert_mr_with_rules(
        {'ScanOptions': 'SP'},
        harmonization_rules=[rule],
    )

    item = _get_modifier_item(converted)
    assert item.SpatialPresaturation == 'NONE'


def test_user_rule_name_clash_with_default():
    rule = _make_rule(name='spatial-presaturation')

    with pytest.raises(ValueError, match='more than one rule'):
        _convert_mr_with_rules(
            {'ScanOptions': 'SP'},
            harmonization_rules=[rule],
        )


def test_user_rule_name_clash_with_disabled_default():
    rule = _make_rule(name='spatial-presaturation')

    with pytest.raises(ValueError, match='more than one rule'):
        _convert_mr_with_rules(
            {'ScanOptions': 'SP'},
            harmonization_rules=[rule],
            disabled_harmonization_rules=['spatial-presaturation'],
        )


def test_user_rule_default_name_without_default_rules():
    rule = _make_rule(
        name='spatial-presaturation',
        mapping=lambda scan_options: 'NONE',
    )
    converted = _convert_mr_with_rules(
        {'ScanOptions': 'SP'},
        harmonization_rules=[rule],
        use_default_harmonization_rules=False,
    )

    item = _get_modifier_item(converted)
    assert item.SpatialPresaturation == 'NONE'


def test_user_rule_replaces_disabled_default():
    rule = _make_rule(
        name='my-spatial-presaturation',
        mapping=lambda scan_options: 'NONE',
    )
    converted = _convert_mr_with_rules(
        {'ScanOptions': 'SP'},
        harmonization_rules=[rule],
        disabled_harmonization_rules=['spatial-presaturation'],
    )

    item = _get_modifier_item(converted)
    assert item.SpatialPresaturation == 'NONE'


def test_user_rule_name_clash_between_user_rules():
    with pytest.raises(ValueError, match='more than one rule'):
        _convert_mr_with_rules(
            {'ScanOptions': 'SP'},
            harmonization_rules=[_make_rule(), _make_rule()],
        )


def test_user_rule_invalid_type():
    with pytest.raises(TypeError, match='HarmonizationRule'):
        _convert_mr_with_rules(harmonization_rules=['spatial-presaturation'])


def test_disable_default_rule():
    converted = _convert_mr_with_rules(
        {'ScanOptions': ['PFP', 'SP']},
        disabled_harmonization_rules=['partial-fourier-direction'],
    )

    item = _get_modifier_item(converted)
    assert item.PartialFourier == 'YES'
    assert item.SpatialPresaturation == 'SLAB'
    assert 'PartialFourierDirection' not in item


def test_disable_user_rule():
    rule = _make_rule(mapping=lambda scan_options: 'NONE')
    converted = _convert_mr_with_rules(
        {'ScanOptions': 'OTHER'},
        harmonization_rules=[rule],
        disabled_harmonization_rules=['my-rule'],
    )

    assert _get_modifier_item(converted) is None


def test_disable_unknown_rule_warns(caplog: pytest.LogCaptureFixture):
    with caplog.at_level('WARNING', logger='highdicom.legacy.sop'):
        converted = _convert_mr_with_rules(
            {'ScanOptions': 'SP'},
            disabled_harmonization_rules=['spatial-presaturaton'],
        )

    assert any(
        "'spatial-presaturaton'" in r.getMessage() for r in caplog.records
    )
    item = _get_modifier_item(converted)
    assert item.SpatialPresaturation == 'SLAB'


def test_no_default_rules():
    rule = _make_rule(
        destination_keyword='MagnetizationTransfer',
        mapping=lambda scan_options: 'OFF_RESONANCE',
    )
    converted = _convert_mr_with_rules(
        {'ScanOptions': ['PFP', 'SP', 'FS'], 'ScanningSequence': 'SE'},
        harmonization_rules=[rule],
        use_default_harmonization_rules=False,
    )

    item = _get_modifier_item(converted)
    assert set(item.dir()) == {'MagnetizationTransfer'}
    assert 'SpectrallySelectedSuppression' not in converted
    assert 'EchoPulseSequence' not in converted


def test_no_default_rules_disable_default_name_does_not_warn(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level('WARNING', logger='highdicom.legacy.sop'):
        _convert_mr_with_rules(
            use_default_harmonization_rules=False,
            disabled_harmonization_rules=['spatial-presaturation'],
        )

    assert not any(
        'spatial-presaturation' in r.getMessage() for r in caplog.records
    )


def test_user_rule_not_permitted_without_enhanced_groups():
    with pytest.raises(ValueError, match='not permitted'):
        _convert_mr_with_rules(
            {'ScanOptions': 'SP'},
            harmonization_rules=[_make_rule()],
            include_enhanced_groups=False,
        )


def test_user_image_level_rule_not_permitted():
    rule = _make_rule(
        destination_keyword='KVP',
        destination_sequence_keyword=None,
        mapping=lambda scan_options: 120,
    )

    with pytest.raises(ValueError, match='not permitted'):
        _convert_mr_with_rules(harmonization_rules=[rule])


def test_user_image_level_rule():
    rule = _make_rule(
        destination_keyword='CoverageOfKSpace',
        destination_sequence_keyword=None,
        source_tags=['SequenceVariant'],
        mapping=lambda sequence_variant: 'FULL',
    )
    converted = _convert_mr_with_rules(
        {'SequenceVariant': 'SK'},
        harmonization_rules=[rule],
    )

    assert converted.CoverageOfKSpace == 'FULL'


def test_user_image_level_rule_inconsistent_values():
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds, value in zip(legacy_datasets, ['FULL', 'FULL', 'ELLIPSOIDAL']):
        ds.SequenceName = value

    rule = _make_rule(
        destination_keyword='CoverageOfKSpace',
        destination_sequence_keyword=None,
        source_tags=['SequenceName'],
    )
    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
        harmonization_rules=[rule],
    )

    assert 'CoverageOfKSpace' not in converted


def test_user_rule_creates_functional_group():
    """A rule may populate a functional group that is not otherwise created
    during conversion."""
    rule = _make_rule(
        destination_keyword='DiffusionDirectionality',
        destination_sequence_keyword='MRDiffusionSequence',
        source_tags=['SequenceName'],
        mapping=lambda name: 'ISOTROPIC' if 'b1000t' in name else None,
    )
    converted = _convert_mr_with_rules(
        {'SequenceName': '*ep_b1000t'},
        harmonization_rules=[rule],
    )

    sfgs = converted.SharedFunctionalGroupsSequence[0]
    item = sfgs.MRDiffusionSequence[0]
    assert item.DiffusionDirectionality == 'ISOTROPIC'


def test_user_rule_creates_per_frame_functional_group():
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds, value in zip(legacy_datasets, ['*ep_b1000t', '*ep_b0', 'x']):
        ds.SequenceName = value

    rule = _make_rule(
        destination_keyword='DiffusionDirectionality',
        destination_sequence_keyword='MRDiffusionSequence',
        source_tags=['SequenceName'],
        mapping=lambda name: 'ISOTROPIC' if 'b1000t' in name else (
            'NONE' if 'b0' in name else None
        ),
    )
    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
        harmonization_rules=[rule],
    )

    values = []
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        if 'MRDiffusionSequence' in pffg:
            values.append(pffg.MRDiffusionSequence[0].DiffusionDirectionality)
        else:
            values.append(None)
    assert sorted(values, key=str) == sorted(
        ['ISOTROPIC', 'NONE', None], key=str
    )


def test_rule_mapping_returning_none_sets_nothing():
    rule = _make_rule(
        destination_keyword='MagnetizationTransfer',
        mapping=lambda scan_options: None,
    )
    converted = _convert_mr_with_rules(
        {'ScanOptions': 'OTHER'},
        harmonization_rules=[rule],
    )

    assert _get_modifier_item(converted) is None


def test_rule_empty_source_is_not_applied():
    calls = []

    def mapping(scan_options: Any) -> str:
        calls.append(scan_options)
        return 'OFF_RESONANCE'

    rule = _make_rule(
        destination_keyword='MagnetizationTransfer',
        mapping=mapping,
    )
    converted = _convert_mr_with_rules(
        {'ScanOptions': ''},
        harmonization_rules=[rule],
    )

    assert calls == []
    assert _get_modifier_item(converted) is None


def _convert_mr_with_philips_private(
    technique: str | None,
    epi_factor: int | None = None,
    echo_train_length: int | None = None,
    **kwargs: Any,
) -> Dataset:
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds in legacy_datasets:
        block = ds.private_block(
            0x2001,
            'Philips Imaging DD 001',
            create=True,
        )
        if technique is not None:
            block.add_new(0x20, 'LO', technique)
        if epi_factor is not None:
            block.add_new(0x13, 'IS', epi_factor)
        if echo_train_length is not None:
            block.add_new(0x82, 'IS', echo_train_length)

    return LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
        **kwargs,
    )


@pytest.mark.parametrize(
    'technique,epi_factor,echo_train_length,expected_rf,expected_gradient',
    [
        # Values based on real Philips data
        ('DwiSE', 59, 59, 1, 59),
        ('TSE', 1, 96, 96, 0),
        ('T1TFE', 1, 80, 0, 1),
        ('T1FFE', 1, 1, 0, 1),
        ('SE', 1, 1, 1, 0),
        ('TIR', 1, 20, 20, 0),
        ('FFE', 1, 2, 0, 1),
        ('B-FFE', 1, None, 0, 1),
        ('B-TFE', 1, 190, 0, 1),
        ('FEEPI', 15, None, 0, 15),
        ('GraSE', 7, 70, None, 7),
        # Multi-echo spin echo does not use the private echo train length
        ('SE', 1, 2, 1, 0),
        # Private echo train length may be absent
        ('TSE', 1, None, None, 0),
        ('T1TFE', 1, None, 0, 1),
        # Unrecognized techniques are not mapped
        ('SOMETHING', 3, 5, None, None),
    ],
)
def test_philips_echo_train_lengths(
    technique: str,
    epi_factor: int,
    echo_train_length: int | None,
    expected_rf: int | None,
    expected_gradient: int | None,
):
    converted = _convert_mr_with_philips_private(
        technique, epi_factor, echo_train_length
    )

    item = _get_timing_item(converted)
    if expected_rf is None and expected_gradient is None:
        assert item is None or (
            'RFEchoTrainLength' not in item and
            'GradientEchoTrainLength' not in item
        )
        return
    assert item is not None
    if expected_rf is None:
        assert 'RFEchoTrainLength' not in item
    else:
        assert item.RFEchoTrainLength == expected_rf
    if expected_gradient is None:
        assert 'GradientEchoTrainLength' not in item
    else:
        assert item.GradientEchoTrainLength == expected_gradient


def test_philips_echo_train_lengths_no_technique():
    converted = _convert_mr_with_philips_private(None, 59, 59)

    item = _get_timing_item(converted)
    assert item is None or (
        'RFEchoTrainLength' not in item and
        'GradientEchoTrainLength' not in item
    )


def test_philips_echo_train_lengths_disabled():
    converted = _convert_mr_with_philips_private(
        'DwiSE', 59, 59,
        disabled_harmonization_rules=[
            'philips-rf-echo-train-length',
            'philips-gradient-echo-train-length',
        ],
    )

    item = _get_timing_item(converted)
    assert item is None or (
        'RFEchoTrainLength' not in item and
        'GradientEchoTrainLength' not in item
    )


def test_philips_echo_train_lengths_unknown_vr():
    """Private attributes read as UN (bytes) are still interpreted."""
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for ds in legacy_datasets:
        block = ds.private_block(
            0x2001,
            'Philips Imaging DD 001',
            create=True,
        )
        block.add_new(0x20, 'UN', b'DwiSE ')
        block.add_new(0x13, 'UN', b'63')

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    item = _get_timing_item(converted)
    assert item.RFEchoTrainLength == 1
    assert item.GradientEchoTrainLength == 63


def test_philips_echo_train_lengths_require_enhanced_groups():
    converted = _convert_mr_with_philips_private(
        'DwiSE', 59, 59, include_enhanced_groups=False,
    )

    item = _get_timing_item(converted)
    assert item is None or 'RFEchoTrainLength' not in item


def _convert_mr_with_private(
    private: list[tuple[int, str, int, str, Any]],
    attributes: dict[str, Any] | None = None,
    per_frame_private: list[list[tuple[int, str, int, str, Any]]] | None = None,
    **kwargs: Any,
) -> Dataset:
    """Convert MR datasets with added private (and standard) attributes.

    Private attributes are given as (group, creator, element, VR, value).

    """
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for i, ds in enumerate(legacy_datasets):
        elements = list(private)
        if per_frame_private is not None:
            elements += per_frame_private[i]
        for group, creator, element, vr, value in elements:
            block = ds.private_block(group, creator, create=True)
            block.add_new(element, vr, value)
        for keyword, value in (attributes or {}).items():
            setattr(ds, keyword, value)

    return LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
        **kwargs,
    )


_PHILIPS_MR = 'Philips MR Imaging DD 001'


@pytest.mark.parametrize(
    'frequency,phase,expected,expected_direction',
    [
        ('N', 'Y', 'YES', 'PHASE'),
        ('Y', 'N', 'YES', 'FREQUENCY'),
        ('Y', 'Y', 'YES', 'COMBINATION'),
        ('N', 'N', 'NO', None),
    ],
)
def test_philips_partial_fourier(
    frequency: str,
    phase: str,
    expected: str,
    expected_direction: str | None,
):
    converted = _convert_mr_with_private([
        (0x2005, _PHILIPS_MR, 0x28, 'CS', frequency),
        (0x2005, _PHILIPS_MR, 0x29, 'CS', phase),
    ])

    item = _get_modifier_item(converted)
    assert item.PartialFourier == expected
    if expected_direction is None:
        assert 'PartialFourierDirection' not in item
    else:
        assert item.PartialFourierDirection == expected_direction


@pytest.mark.parametrize(
    'flag,expected',
    [('Y', 'SLAB'), ('N', 'NONE')],
)
def test_philips_spatial_presaturation(flag: str, expected: str):
    converted = _convert_mr_with_private([
        (0x2005, _PHILIPS_MR, 0x2F, 'CS', flag),
    ])

    assert _get_modifier_item(converted).SpatialPresaturation == expected


@pytest.mark.parametrize(
    'flag,expected',
    [('Y', None), ('N', 'NONE')],
)
def test_philips_spoiling(flag: str, expected: str | None):
    converted = _convert_mr_with_private([
        (0x2005, _PHILIPS_MR, 0x38, 'CS', flag),
    ])

    item = _get_modifier_item(converted)
    if expected is None:
        assert item is None or 'Spoiling' not in item
    else:
        assert item.Spoiling == expected


def test_private_rule_block_position_varies():
    """Private tags are found even if the block position differs between
    datasets."""
    data_generator = DicomGenerator(3)
    legacy_datasets = data_generator.generate_mixed_framesets(
        Modality.MR, 1, True, True
    )
    for i, ds in enumerate(legacy_datasets):
        # Reserve a different number of blocks before the Philips block
        for j in range(i):
            ds.private_block(0x2005, f'OTHER CREATOR {j}', create=True)
        block = ds.private_block(0x2005, _PHILIPS_MR, create=True)
        block.add_new(0x2F, 'CS', 'Y')

    converted = LegacyConvertedEnhancedMRImage(
        legacy_datasets,
        series_instance_uid=UID(),
        series_number=1,
        sop_instance_uid=UID(),
        instance_number=1,
        strict=False,
    )

    # The private elements are at different locations, so are treated as
    # per-frame
    for pffg in converted.PerFrameFunctionalGroupsSequence:
        assert pffg.MRModifierSequence[0].SpatialPresaturation == 'SLAB'


_GE_PARM = 'GEMS_PARM_01'


@pytest.mark.parametrize(
    'r_factors,asset_data,expected',
    [
        # Values from real GE series
        (
            [0.5, 1],
            ['10000', '7', '5', '1', 'asset', 'YES', 'ASSET'],
            ('YES', 'SENSE', 2.0, 1.0),
        ),
        (
            [0.5625, 1],
            ['10000', '11', '-1', '0', '', 'YES', 'ARC'],
            ('YES', 'OTHER', 1.0 / 0.5625, 1.0),
        ),
        # Older software versions do not specify the technique
        (
            [0.5, 1],
            ['10000', '2', '2', '1', 'generic'],
            ('YES', None, 2.0, 1.0),
        ),
        (
            [1, 1],
            ['10000', '0', '-1', '0', '', 'NO'],
            ('NO', None, None, None),
        ),
        (
            [1, 0.5],
            None,
            ('YES', None, 1.0, 2.0),
        ),
    ],
)
def test_ge_parallel_acquisition(
    r_factors: list[float],
    asset_data: list[str] | None,
    expected: tuple[str, str | None, float | None, float | None],
):
    private = [(0x0043, _GE_PARM, 0x83, 'DS', r_factors)]
    if asset_data is not None:
        private.append((0x0043, _GE_PARM, 0x84, 'LO', asset_data))
    converted = _convert_mr_with_private(private)

    item = _get_modifier_item(converted)
    acquisition, technique, in_plane, out_of_plane = expected
    assert item.ParallelAcquisition == acquisition
    for keyword, value in [
        ('ParallelAcquisitionTechnique', technique),
        ('ParallelReductionFactorInPlane', in_plane),
        ('ParallelReductionFactorOutOfPlane', out_of_plane),
    ]:
        if value is None:
            assert keyword not in item
        else:
            assert item[keyword].value == pytest.approx(value)


def test_ge_parallel_acquisition_unknown_vr():
    converted = _convert_mr_with_private([
        (0x0043, _GE_PARM, 0x83, 'UN', b'0.5\\1 '),
        (0x0043, _GE_PARM, 0x84, 'UN', b'10000\\7\\5\\1\\asset\\YES\\ASSET '),
    ])

    item = _get_modifier_item(converted)
    assert item.ParallelAcquisition == 'YES'
    assert item.ParallelAcquisitionTechnique == 'SENSE'
    assert item.ParallelReductionFactorInPlane == 2.0


@pytest.mark.parametrize(
    'scan_options,expected_direction',
    [
        (['FC_SLICE_AX_GEMS', 'FC'], 'SLICE_SELECT'),
        (['FC_FREQ_AX_GEMS', 'FC'], 'FREQUENCY'),
        (['FC_SLICE_AX_GEMS', 'FC_FREQ_AX_GEMS', 'FC'], 'SLICE_AND_FREQ'),
        ('FC', None),
    ],
)
def test_flow_compensation_direction(
    scan_options: str | list[str],
    expected_direction: str | None,
):
    converted = _convert_mr_with_attributes(ScanOptions=scan_options)

    item = _get_modifier_item(converted)
    if expected_direction is None:
        assert item is None or 'FlowCompensationDirection' not in item
    else:
        assert item.FlowCompensationDirection == expected_direction
    # The type of flow compensation cannot be determined
    assert item is None or 'FlowCompensation' not in item


_SIEMENS_SDI = 'SIEMENS MR SDI 02'
_SIEMENS_HEADER = 'SIEMENS MR HEADER'


@pytest.mark.parametrize(
    'pat_mode_text,acquisition_type,expected',
    [
        # Values from real Siemens XA series
        ('p2', '2D', ('YES', 'OTHER', 2.0)),
        ('p3', '2D', ('YES', 'OTHER', 3.0)),
        # The reduction factor is not used for 3D acquisitions
        ('p4', '3D', ('YES', 'OTHER', None)),
        # Unrecognized values
        ('s2', '2D', None),
        ('p2x2', '3D', None),
        ('p1', '2D', None),
    ],
)
def test_siemens_parallel_acquisition(
    pat_mode_text: str,
    acquisition_type: str,
    expected: tuple[str, str, float | None] | None,
):
    converted = _convert_mr_with_private(
        [(0x0021, _SIEMENS_SDI, 0x56, 'LO', pat_mode_text)],
        attributes={'MRAcquisitionType': acquisition_type},
    )

    item = _get_modifier_item(converted)
    keywords = [
        'ParallelAcquisition',
        'ParallelAcquisitionTechnique',
        'ParallelReductionFactorInPlane',
    ]
    if expected is None:
        assert item is None or not any(kw in item for kw in keywords)
        return
    for keyword, value in zip(keywords, expected):
        if value is None:
            assert keyword not in item
        else:
            assert item[keyword].value == value
    assert 'ParallelReductionFactorOutOfPlane' not in item


@pytest.mark.parametrize(
    'value,expected,expected_direction',
    [
        # Values from real Siemens series
        ('No', 'NONE', None),
        ('Yes', None, None),
        ('Read', None, 'FREQUENCY'),
        ('Slice&Read', None, 'SLICE_AND_FREQ'),
        # Other combinations of directions
        ('Slice', None, 'SLICE_SELECT'),
        ('Phase', None, 'PHASE'),
        ('Phase&Read', None, 'PHASE_AND_FREQ'),
        ('Slice&Phase', None, 'SLICE_AND_PHASE'),
        ('Slice&Read&Phase', None, 'SLICE_FREQ_PHASE'),
        ('Something&Read', None, None),
    ],
)
def test_siemens_flow_compensation(
    value: str,
    expected: str | None,
    expected_direction: str | None,
):
    converted = _convert_mr_with_private(
        [(0x0019, _SIEMENS_HEADER, 0x11, 'SH', value)],
    )

    item = _get_modifier_item(converted)
    for keyword, expected_value in [
        ('FlowCompensation', expected),
        ('FlowCompensationDirection', expected_direction),
    ]:
        if expected_value is None:
            assert item is None or keyword not in item
        else:
            assert item[keyword].value == expected_value
