"""Module for SOP classes of the ANN modality."""
from collections import defaultdict
from copy import deepcopy
from operator import eq
from os import PathLike
import warnings
from typing import (
    Any,
    BinaryIO,
    cast,
)
from collections.abc import Sequence
from typing_extensions import Self

import numpy as np
from packaging.version import Version
from pydicom.dataset import Dataset
from pydicom.sr.coding import Code
from pydicom.sr.codedict import codes
from pydicom.uid import (
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    UID,
)
from pydicom.valuerep import PersonName

from highdicom.ann.enum import (
    AnnotationCoordinateTypeValues,
    AnnotationGroupGenerationTypeValues,
    GraphicTypeValues,
    PixelOriginInterpretationValues,
)
from highdicom.ann.content import (
    AnnotatedPropertyType,
    AnnotationGroup,
    _PointIndexEncoding,
)
from highdicom.content import (
    _add_content_information,
    ContentCreatorIdentificationCodeSequence,
)
from highdicom.base import SOPClass, _check_little_endian
from highdicom.base_content import ContributingEquipment
from highdicom.io import _wrapped_dcmread
from highdicom.sr.coding import CodedConcept, codes_equal
from highdicom.version import __version__


class MicroscopyBulkSimpleAnnotations(SOPClass):

    """SOP class for the Microscopy Bulk Simple Annotations IOD.

    See :doc:`ann` for an overview of working with these objects.

    """

    def __init__(
        self,
        source_images: Sequence[Dataset],
        annotation_coordinate_type: str | AnnotationCoordinateTypeValues,
        annotation_groups: Sequence[AnnotationGroup],
        series_instance_uid: str,
        series_number: int,
        sop_instance_uid: str,
        instance_number: int,
        manufacturer: str,
        manufacturer_model_name: str,
        software_versions: str | tuple[str],
        device_serial_number: str,
        content_description: str | None = None,
        content_creator_name: str | PersonName | None = None,
        transfer_syntax_uid: str | UID = ExplicitVRLittleEndian,
        pixel_origin_interpretation: (
            str |
            PixelOriginInterpretationValues
        ) = PixelOriginInterpretationValues.VOLUME,
        content_label: str | None = None,
        contributing_equipment: Sequence[
            ContributingEquipment
        ] | None = None,
        content_creator_identification: None | (
            ContentCreatorIdentificationCodeSequence
        ) = None,
        **kwargs: Any
    ) -> None:
        """
        Parameters
        ----------
        source_images: Sequence[pydicom.dataset.Dataset]
            Image instances from which annotations were derived. In case of
            "2D" Annotation Coordinate Type, only one source image shall be
            provided. In case of "3D" Annotation Coordinate Type, one or more
            source images may be provided. All images shall have the same
            Frame of Reference UID.
        annotation_coordinate_type: Union[str, highdicom.ann.AnnotationCoordinateTypeValues]
            Type of coordinates (two-dimensional coordinates relative to origin
            of Total Pixel Matrix in pixel unit or three-dimensional
            coordinates relative to origin of Frame of Reference (Slide) in
            millimeter/micrometer unit)
        annotation_groups: Sequence[highdicom.ann.AnnotationGroup]
            Groups of annotations (vector graphics and corresponding
            measurements)
        series_instance_uid: str
            UID of the series
        series_number: int
            Number of the series within the study
        sop_instance_uid: str
            UID that should be assigned to the instance
        instance_number: int
            Number that should be assigned to the instance
        manufacturer: Union[str, None]
            Name of the manufacturer (developer) of the device (software)
            that creates the instance
        manufacturer_model_name: str
            Name of the device model (name of the software library or
            application) that creates the instance
        software_versions: Union[str, Tuple[str]]
            Version(s) of the software that creates the instance
        device_serial_number: str
            Manufacturer's serial number of the device
        content_description: Union[str, None], optional
            Description of the annotation
        content_creator_name: Union[str, pydicom.valuerep.PersonName, None], optional
            Name of the creator of the annotation (if created manually)
        transfer_syntax_uid: str, optional
            UID of transfer syntax that should be used for encoding of
            data elements.
        content_label: Union[str, None], optional
            Content label
        contributing_equipment: Sequence[highdicom.ContributingEquipment] | None, optional
            Additional equipment that has contributed to the acquisition,
            creation or modification of this instance.
        content_creator_identification: Union[highdicom.ContentCreatorIdentificationCodeSequence, None], optional
            Identifying information for the person who created the content of
            this microscopy bulk simple annotations instance.
        **kwargs: Any, optional
            Additional keyword arguments that will be passed to the constructor
            of `highdicom.base.SOPClass`

        """  # noqa: E501
        coordinate_type = AnnotationCoordinateTypeValues(
            annotation_coordinate_type
        )
        if len({img.FrameOfReferenceUID for img in source_images}) > 1:
            raise ValueError(
                'All source images must have the same Frame of Reference UID.'
            )
        if len(source_images) == 0:
            raise ValueError('At least one source image must be provided.')
        elif len(source_images) > 1:
            if coordinate_type == AnnotationCoordinateTypeValues.SCOORD:
                raise ValueError(
                    'Only one source image should be provided '
                    'if Annotation Coordinate Type is "2D".'
                )
        src_img = source_images[0]

        supported_transfer_syntaxes = {
            ImplicitVRLittleEndian,
            ExplicitVRLittleEndian,
        }
        if transfer_syntax_uid not in supported_transfer_syntaxes:
            raise ValueError(
                f'Transfer syntax "{transfer_syntax_uid}" is not supported.'
            )

        if 'specific_character_set' in kwargs:
            specific_character_set = kwargs.pop('specific_character_set')
        else:
            specific_character_set = src_img.get('SpecificCharacterSet')

        super().__init__(
            study_instance_uid=src_img.StudyInstanceUID,
            series_instance_uid=series_instance_uid,
            series_number=series_number,
            sop_instance_uid=sop_instance_uid,
            instance_number=instance_number,
            sop_class_uid='1.2.840.10008.5.1.4.1.1.91.1',
            modality='ANN',
            transfer_syntax_uid=transfer_syntax_uid,
            manufacturer=manufacturer,
            manufacturer_model_name=manufacturer_model_name,
            device_serial_number=device_serial_number,
            software_versions=software_versions,
            specific_character_set=specific_character_set,
            **kwargs
        )
        self.copy_specimen_information(src_img)
        self.copy_patient_and_study_information(src_img)
        self._add_contributing_equipment(contributing_equipment, src_img)

        # Microscopy Bulk Simple Annotations
        _add_content_information(
            dataset=self,
            content_label=(
                content_label if content_label is not None
                else f'{src_img.Modality}_ANN'
            ),
            content_description=content_description,
            content_creator_name=content_creator_name,
            content_creator_identification=content_creator_identification,
        )

        self.AnnotationCoordinateType = coordinate_type.value
        if coordinate_type == AnnotationCoordinateTypeValues.SCOORD:
            pixel_origin_interpretation = PixelOriginInterpretationValues(
                pixel_origin_interpretation
            )
            self.PixelOriginInterpretation = pixel_origin_interpretation.value
        elif coordinate_type == AnnotationCoordinateTypeValues.SCOORD3D:
            # Frame of Reference
            self.FrameOfReferenceUID = src_img.FrameOfReferenceUID
            self.PositionReferenceIndicator = getattr(
                src_img,
                'PositionReferenceIndicator',
                None
            )
        else:
            raise ValueError(
                'Argument "annotation_coordinate_type" has an unexpected '
                'value.'
            )

        # Common Instance Reference
        ref = Dataset()
        ref.ReferencedSOPClassUID = src_img.SOPClassUID
        ref.ReferencedSOPInstanceUID = src_img.SOPInstanceUID
        self.ReferencedImageSequence = [ref]

        referenced_series: dict[str, list[Dataset]] = defaultdict(list)
        for img in source_images:
            ref = Dataset()
            ref.ReferencedSOPClassUID = img.SOPClassUID
            ref.ReferencedSOPInstanceUID = img.SOPInstanceUID
            referenced_series[img.SeriesInstanceUID].append(ref)

        self.ReferencedSeriesSequence: list[Dataset] = []
        for series_instance_uid, referenced_images in referenced_series.items():
            ref = Dataset()
            ref.SeriesInstanceUID = series_instance_uid
            ref.ReferencedInstanceSequence = referenced_images
            self.ReferencedSeriesSequence.append(ref)

        self.AnnotationGroupSequence = []
        for i, group in enumerate(annotation_groups):
            if not isinstance(group, AnnotationGroup):
                raise TypeError(
                    f'Item #{i} of argument "annotation_groups" must have '
                    'type AnnotationGroup.'
                )
            if group.AnnotationGroupNumber != i + 1:
                raise ValueError(
                    f'Item #{i} of argument "annotation_groups" must have '
                    'Annotation Group Number {i + 1} instead of '
                    f'{group.AnnotationGroupNumber}.'
                )
            self.AnnotationGroupSequence.append(group)

    def get_annotation_group(
        self,
        number: int | None = None,
        uid: str | UID | None = None,
    ) -> AnnotationGroup:
        """Get an individual annotation group.

        Parameters
        ----------
        number: Union[int, None], optional
            Identification number of the annotation group
        uid: Union[str, None], optional
            Unique identifier of the annotation group

        Returns
        -------
        highdicom.ann.AnnotationGroup
            Annotation group

        Raises
        ------
        TypeError
            When neither `number` nor `uid` is provided.
        ValueError
            When no group item or more than one item is found matching either
            `number` or `uid`.

        """
        if number is None and uid is None:
            raise TypeError(
                'Argument "number" or argument "uid" must be provided.'
            )
        elif number is not None:
            items = [
                item
                for item in self.AnnotationGroupSequence
                if int(item.AnnotationGroupNumber) == int(number)
            ]
            if len(items) == 0:
                raise ValueError(
                    'Could not find an annotation group with '
                    f'number "{number}".'
                )
            if len(items) > 1:
                raise ValueError(
                    'Found more than one annotation group with '
                    f'number "{number}".'
                )
            return items[0]
        else:
            items = [
                item
                for item in self.AnnotationGroupSequence
                if str(item.AnnotationGroupUID) == str(uid)
            ]
            if len(items) == 0:
                raise ValueError(
                    f'Could not find an annotation group with uid "{uid}".'
                )
            if len(items) > 1:
                raise ValueError(
                    f'Found more than one annotation group with uid "{uid}".'
                )
            return items[0]

    def get_annotation_groups(
        self,
        annotated_property_category: Code | CodedConcept | None = None,
        annotated_property_type: (
            Code | CodedConcept | AnnotatedPropertyType | None
        ) = None,
        label: str | None = None,
        graphic_type: str | GraphicTypeValues | None = None,
        algorithm_type: None | (
            str | AnnotationGroupGenerationTypeValues
        ) = None,
        algorithm_name: str | None = None,
        algorithm_family: Code | CodedConcept | None = None,
        algorithm_version: str | None = None,
    ) -> list[AnnotationGroup]:
        """Get annotation groups matching search criteria.

        Parameters
        ----------
        annotated_property_category: Union[Code, CodedConcept, None], optional
            Category of annotated property
            (e.g., ``codes.SCT.MorphologicAbnormality``)
        annotated_property_type: Union[Code, CodedConcept, highdicom.ann.AnnotatedPropertyType, None], optional
            Type of annotated property (e.g., ``codes.SCT.Neoplasm``). If a
            :class:`highdicom.ann.AnnotatedPropertyType` is provided, a group
            matches only if its annotated property type has the same root code
            *and* exactly the same set of modifier codes (in any order). An
            ``AnnotatedPropertyType`` without modifiers therefore matches only
            groups whose type has no modifiers. If a plain
            :class:`pydicom.sr.coding.Code` or
            :class:`highdicom.sr.CodedConcept` is provided, only the root
            (unmodified) code is compared and any modifiers on the group's
            type are ignored.
        label: Union[str, None], optional
            Annotation group label
        graphic_type: Union[str, GraphicTypeValues, None], optional
            Graphic type (e.g., ``highdicom.ann.GraphicTypeValues.POLYGON``)
        algorithm_type: Union[str, AnnotationGroupGenerationTypeValues, None], optional
            Algorithm type (e.g.,
            ``highdicom.ann.AnnotationGroupGenerationTypeValues.AUTOMATIC``)
        algorithm_name: Union[str, None], optional
            Algorithm name
        algorithm_family: Union[Code, CodedConcept, None], optional
            Algorithm family (e.g., ``codes.DCM.ArtificialIntelligence``)
        algorithm_version: Union[str, None], optional
            Algorithm version

        Returns
        -------
        List[highdicom.ann.AnnotationGroup]
            Annotation groups

        """  # noqa: E501
        if graphic_type is not None:
            graphic_type = GraphicTypeValues(graphic_type)
        if algorithm_type is not None:
            algorithm_type = AnnotationGroupGenerationTypeValues(algorithm_type)

        groups = []
        for item in self.AnnotationGroupSequence:
            matches = []
            if annotated_property_category is not None:
                is_match = eq(
                    item.annotated_property_category,
                    annotated_property_category
                )
                matches.append(is_match)

            if annotated_property_type is not None:
                is_match = codes_equal(
                    item.annotated_property_type,
                    annotated_property_type,
                    ignore_modifiers=not isinstance(
                        annotated_property_type,
                        AnnotatedPropertyType,
                    ),
                )
                matches.append(is_match)

            if label is not None:
                is_match = item.AnnotationGroupLabel == label
                matches.append(is_match)

            if graphic_type is not None:
                is_match = item.graphic_type == graphic_type
                matches.append(is_match)

            if algorithm_type is not None:
                is_match = item.algorithm_type == algorithm_type
                matches.append(is_match)

            algorithm_identification = item.algorithm_identification
            if algorithm_identification is not None:
                if algorithm_name is not None:
                    is_match = algorithm_identification.name == algorithm_name
                    matches.append(is_match)
                if algorithm_version is not None:
                    is_match = eq(
                        algorithm_identification.version,
                        algorithm_version
                    )
                    matches.append(is_match)
                if algorithm_family is not None:
                    is_match = eq(
                        algorithm_identification.family,
                        algorithm_family
                    )
                    matches.append(is_match)
            else:
                if (algorithm_name is not None or
                        algorithm_version is not None or
                        algorithm_family is not None):
                    matches.append(False)

            if np.all(matches) or len(matches) == 0:
                groups.append(item)

        return groups

    @property
    def annotation_coordinate_type(
        self
    ) -> AnnotationCoordinateTypeValues:
        """highdicom.ann.AnnotationCoordinateTypeValues: Annotation coordinate type."""  # noqa: E501
        return AnnotationCoordinateTypeValues(
            self.AnnotationCoordinateType
        )

    def fix_legacy_point_indices(
        self,
        series_instance_uid: str | None = None,
        sop_instance_uid: str | None = None,
        force: bool = False,
    ) -> Self:
        """Correct the encoding of Long Primitive Point Index List.

        Versions of highdicom before 0.30.0 encoded the Long Primitive Point
        Index List (0066,0040) of annotation groups with Graphic Type POLYGON
        or POLYLINE as indices of individual coordinate values, rather than
        indices of points (coordinate tuples) as required by the standard. See
        :ref:`ann-point-index-list` for details.

        This method returns a copy of the object in which any such legacy
        encodings have been corrected. The original object is unchanged.

        The decision whether to correct the object is made once, considering
        all annotation groups that use a Long Primitive Point Index List, and
        then applied to all of them. If the values of any group can only be
        interpreted using the legacy encoding, all groups are corrected. If the
        values of any group can only be interpreted as correct point indices,
        the object is returned unchanged (and `force=True` raises a
        ``ValueError``). If the
        values of every group are valid under both encodings, the correct
        encoding cannot be determined from the values alone. In this case the
        object is corrected only if it was created by a highdicom version
        older than 0.30.0, as determined from the Contributing Equipment
        Sequence or the file meta information (see
        :meth:`highdicom.SOPClass.get_highdicom_version`). If the version
        cannot be determined or is newer, the object is left unchanged and a
        warning is issued, unless `force` is True.

        It is recommended in most situations to use new UIDs for the new object
        by providing ``series_instance_uid`` and ``sop_instance_uid``
        parameters.

        Parameters
        ----------
        series_instance_uid: str | None, optional
            Series Instance UID to give the corrected object if correction is
            performed. If None, the existing value is retained. If no
            correction is performed, the returned object has the original
            Series Instance UID regardless of the value passed to this
            parameter.
        sop_instance_uid: str | None, optional
            SOP Instance UID to give the corrected object. If None, the
            existing value is retained. Since the content of the object is
            modified, a new UID should normally be provided. If no
            correction is performed, the returned object has the original
            SOP Instance UID regardless of the value passed to this
            parameter.
        force: bool, optional
            Correct the object if the encoding of all groups is ambiguous,
            regardless of the version of highdicom that created the object.
            Use only if you know the object was encoded with the legacy
            encoding. A ``ValueError`` is raised if `force` is True and any
            group unambiguously uses the correct encoding.

        Returns
        -------
        highdicom.ann.MicroscopyBulkSimpleAnnotations
            Copy of the object with corrected encoding.

        """
        if (series_instance_uid is None) != (sop_instance_uid is None):
            raise TypeError(
                "Both 'series_instance_uid' and 'sop_instance_uid' must "
                "be provided if either one is provided."
            )

        fixed = deepcopy(self)
        coordinate_type = self.annotation_coordinate_type

        created_with_legacy = None
        highdicom_version_used = self.get_highdicom_version()
        if highdicom_version_used is not None:
            created_with_legacy = highdicom_version_used < Version('0.30.0')

        # The decision is made once for the whole object, considering every
        # group that uses a Long Primitive Point Index List, since all groups
        # of an object were encoded by the same software
        encodings = {
            group.number: group._get_point_index_encoding(coordinate_type)
            for group in fixed.AnnotationGroupSequence
        }
        groups_to_check = [
            group for group in fixed.AnnotationGroupSequence
            if encodings[group.number] is not None
        ]
        # An encoding that is VALID for a group with a single annotation
        # ([1]) is the same under both encodings, so is not informative
        has_legacy = any(
            encodings[g.number] == _PointIndexEncoding.LEGACY
            for g in groups_to_check
        )
        has_valid = any(
            encodings[g.number] == _PointIndexEncoding.VALID and
            g.number_of_annotations > 1
            for g in groups_to_check
        )
        has_ambiguous = any(
            encodings[g.number] == _PointIndexEncoding.AMBIGUOUS
            for g in groups_to_check
        )

        if has_legacy and has_valid:
            raise ValueError(
                'Annotation groups of this object use inconsistent encodings '
                'of the Long Primitive Point Index List: some groups '
                'unambiguously use the legacy encoding and others '
                'unambiguously use the correct encoding. The object cannot '
                'be corrected automatically.'
            )

        if force and has_valid:
            raise ValueError(
                "Cannot use 'force=True': at least one annotation group "
                'unambiguously uses the correct encoding of the Long '
                'Primitive Point Index List.'
            )

        if has_legacy:
            # Unambiguous evidence of the legacy encoding in at least one
            # group, so apply to all groups
            fix_all = True
        elif has_valid:
            # Unambiguous evidence that the object is correct, so any
            # ambiguous groups are also assumed to be correct
            fix_all = False
        elif has_ambiguous:
            fix_all = bool(force or created_with_legacy)
            if not fix_all:
                warnings.warn(
                    'The encoding of the Long Primitive Point Index List '
                    'cannot be determined from its values and the object was '
                    'not created by a version of highdicom before 0.30.0 (or '
                    'this could not be determined). The object has not been '
                    'modified. Use force=True to correct it anyway.',
                    UserWarning,
                )
        else:
            fix_all = False

        if fix_all:
            for group in groups_to_check:
                group._convert_legacy_point_indices(coordinate_type)

        if fix_all:
            # Record the modification so that the corrected object is not
            # mistaken for a legacy one when ambiguous
            equipment = list(fixed.get('ContributingEquipmentSequence', []))
            equipment.append(
                ContributingEquipment.for_highdicom(
                    purpose_of_reference=codes.DCM.ModifyingEquipment
                )
            )
            fixed.ContributingEquipmentSequence = equipment
            if hasattr(fixed, 'file_meta'):
                fixed.file_meta.ImplementationVersionName = (
                    f'highdicom{__version__}'
                )

            if series_instance_uid is not None:
                fixed.SeriesInstanceUID = str(UID(series_instance_uid))
            if sop_instance_uid is not None:
                fixed.SOPInstanceUID = str(UID(sop_instance_uid))
                if hasattr(fixed, 'file_meta'):
                    fixed.file_meta.MediaStorageSOPInstanceUID = UID(
                        sop_instance_uid
                    )

        return fixed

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
            Dataset representing a Microscopy Bulk Simple Annotations instance.
        copy: bool
            If True, the underlying dataset is deep-copied such that the
            original dataset remains intact. If False, this operation will
            alter the original dataset in place.

        Returns
        -------
        highdicom.ann.MicroscopyBulkSimpleAnnotations
            Microscopy Bulk Simple Annotations instance

        """
        if not isinstance(dataset, Dataset):
            raise TypeError(
                'Dataset must be of type pydicom.dataset.Dataset.'
            )
        if dataset.SOPClassUID != '1.2.840.10008.5.1.4.1.1.91.1':
            raise ValueError(
                'Dataset is not a Microscopy Bulk Simple Annotations '
                'instance.'
            )
        _check_little_endian(dataset)
        if copy:
            ann = deepcopy(dataset)
        else:
            ann = dataset
        ann.__class__ = cls

        ann.AnnotationGroupSequence = [
            AnnotationGroup.from_dataset(item, copy=copy)
            for item in ann.AnnotationGroupSequence
        ]

        return cast(Self, ann)


def annread(
    fp: str | bytes | PathLike | BinaryIO,
) -> MicroscopyBulkSimpleAnnotations:
    """Read a bulk annotations object stored in DICOM File Format.

    Parameters
    ----------
    fp: Union[str, bytes, os.PathLike]
        Any file-like object representing a DICOM file containing a
        MicroscopyBulkSimpleAnnotations object.

    Returns
    -------
    highdicom.ann.MicroscopyBulkSimpleAnnotations
        Bulk annotations object read from the file.

    """
    return MicroscopyBulkSimpleAnnotations.from_dataset(
        _wrapped_dcmread(fp),
        copy=False
    )
