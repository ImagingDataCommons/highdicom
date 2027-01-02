.. _releasenotes:

Release Notes
=============

Brief release notes may be found on `on Github
<https://github.com/MGHComputationalPathology/highdicom/releases>`_. This page
contains migration notes for major breaking changes to the library's API.

.. _add-segments-deprecation:

Deprecation of `add_segments` method
------------------------------------

Prior to highdicom 0.8.0, it was possible to add further segments to
:class:`highdicom.seg.Segmentation` image after its construction using the
`add_segments` method. This was found to produce incorrect Dimension Index
Values if the empty frames did not match within all segments added.

To create the Dimension Index Values correctly, the constructor needs access to
all segments in the image when it is first created. Therefore, the
`add_segments` method was removed in highdicom 0.8.0. Instead, in highdicom
0.8.0 and later, multiple segments can be passed to the constructor by stacking
their arrays along the fourth dimension.

Given code that adds segments like this, in highdicom 0.7.0 and earlier:

.. code-block:: python

    import numpy as np
    import highdicom as hd

    # Create initial segment mask and description
    mask_1 = np.array(
        # ...
    )
    description_1 = hd.seg.SegmentDescription(
        # ...
    )
    seg = hd.seg.Segmentation(
        # ...
        pixel_array=mask_1,
        segment_descriptions=[description_1],
        # ...
    )

    # Create a second segment and add to the existing segmentation
    mask_2 = np.array(
        # ...
    )
    description_2 = hd.seg.SegmentDescription(
        # ...
    )

    seg.add_segments(
        # ...
        pixel_array=mask_2,
        segment_descriptions=[description_2],
        # ...
    )


This can be migrated to highdicom 0.8.0 and later by concatenating the arrays
along the fourth dimension and calling the constructor at the end.

.. code-block:: python

    import numpy as np
    import highdicom as hd

    # Create initial segment mask and description
    mask_1 = np.array(
        # ...
    )
    description_1 = hd.seg.SegmentDescription(
        # ...
    )

    # Create a second segment and description
    mask_2 = np.array(
        # ...
    )
    description_2 = hd.seg.SegmentDescription(
        # ...
    )

    combined_segments = np.concatenate([mask_1, mask_2], axis=-1)
    combined_descriptions = [description_1, description_2]

    seg = hd.seg.Segmentation(
        # ...
        pixel_array=combined_segments,
        segment_descriptions=combined_descriptions,
        # ...
    )


Note that segments must always be stacked down the fourth dimension (with index
3) of the ``pixel_array``. In order to create a segmentation with multiple
segments for a single source frame, it is required to add a new dimension
(with length 1) as the first dimension (index 0) of the array.


.. _correct-coordinate-mapping:

Correct coordinate mapping
--------------------------

Prior to highdicom 0.14.1, mappings between image coordinates and reference
coordinates did not take into account that there are two image coordinate
systems, which are shifted by 0.5 pixels.

1. **Pixel indices**: (column, row) indices into the pixel matrix. The values
   are zero-based integers in the range [0, Columns - 1] and [0, Rows - 1].
   Pixel indices are defined relative to the centers of pixels and the (0, 0)
   index is located at the center of the top left corner pixel of the
   total pixel matrix.
2. **Image coordinates**: (column, row) coordinates in the pixel matrix at
   sub-pixel resolution. The values are floating-point numbers in the range
   [0, Columns] and [0, Rows]. Image coordinates are defined relative to the
   top left corner of the pixels and the (0.0, 0.0) point is located at the top
   left corner of the top left corner pixel of the total pixel matrix.

To account for these differences, introduced two additional transformer classes
in highdicom 0.14.1. and made changes to the existing ones.
The existing transformer class now map between image coordinates and reference
coordinates (:class:`highdicom.spatial.ImageToReferenceTransformer` and
:class:`highdicom.spatial.ReferenceToImageTransformer`).
While the new transformer classes map between pixel indices and reference
coordinates (:class:`highdicom.spatial.PixelToReferenceTransformer` and
:class:`highdicom.spatial.ReferenceToPixelTransformer`).
Note that you want to use the former classes for converting between spatial
coordinates (SCOORD) (:class:`highdicom.sr.ScoordContentItem`) and 3D spatial
coordinates (SCOORD3D) (:class:`highdicom.sr.Scoord3DContentItem`) and the
latter for determining the position of a pixel in the frame of reference or for
projecting a coordinate in the frame of reference onto the image plane.

To make the distinction between pixel indices and image coordinates as clear as
possible, we renamed the parameter of the
:func:`highdicom.spatial.map_pixel_into_coordinate_system` function from
``coordinate`` to ``index`` and enforce that the values that are provided via
the argument are integers rather than floats.
In addition, the return value of
:func:`highdicom.spatial.map_coordinate_into_pixel_matrix` is now a tuple of
integers.

.. _processing-type-deprecation:

Deprecation of `processing_type` parameter
------------------------------------------

In highdicom 0.15.0, the ``processing_type`` parameter was removed from the
constructor of :class:`highdicom.content.SpecimenPreparationStep`.
The parameter turned out to be superfluous, because the argument could be
derived from the type of the ``processing_procedure`` argument.

.. _specimen-preparation-step-refactoring:

Refactoring of `SpecimenPreparationStep` class
----------------------------------------------

In highdicom 0.16.0 and later versions,
:class:`highdicom.content.SpecimenPreparationStep` represents an item of the
Specimen Preparation Sequence rather than the Specimen Preparation Step Content
Item Sequence and the class is consequently derived from
``pydicom.dataset.Dataset`` instead of ``pydicom.sequence.Sequence``.
As a consequence, alternative construction of an instance of
:class:`highdicom.content.SpecimenPreparationStep` needs to be performed using
the ``from_dataset()`` instead of the ``from_sequence()`` class method.

.. _big-endian-deprecation:

Deprecation of Big Endian Transfer Syntaxes
-------------------------------------------

The use of "Big Endian" transfer syntaxes such as `ExplicitVRBigEndian` is
disallowed from highdicom 0.18.0 onwards. The use of Big Endian transfer
syntaxes has been retired in the standard for some time. To discourage the use
of retired transfer syntaxes and to simplify the logic when encoding and
decoding objects in which byte order is relevant, in version 0.17.0 and onwards
passing a big endian transfer syntax to the constructor of
:class:`highdicom.SOPClass` or any of its subclasses will result in a value
error.

Similarly, as of highdicom 0.18.0, it is no longer possible to pass datasets
with a Big Endian transfer syntax to the `from_dataset` methods of any of the
:class:`highdicom.SOPClass` subclasses.

.. _update-image-library:

Change in MeasurementReport constructor for TID 1601 enhancement
----------------------------------------------------------------

A breaking change was made after highdicom 0.18.4 in the creation of Image
Library TID 1601 objects.
Previously the Image Library was constructed by explicitly
passing a ``pydicom.sequence.Sequence`` of
:class:`highdicom.sr.ImageLibraryEntryDescriptors`
objects to the :class:`highdicom.sr.MeasurementReport` constructor in the
``image_library_groups`` argument.
Now a ``pydicom.sequence.Sequence`` of ``pydicom.dataset.Dataset``
objects is passed in the ``referenced_images`` argument and the
ImageLibrary components are created internally by highdicom.
This standardizes the content of the Image Library subcomponents.

.. _pm-voi-transform:

Deprecation of Window Center/Width Parameters in Parametric Map
---------------------------------------------------------------

In order to unify the API with other places in the library and give further
flexibility, the ``window_center`` and ``windhow_width`` parameters of the
:class:`highdicom.pm.ParametricMap` class were deprecated in highdicom
0.28.0 in favor of the new ``voi_lut_transformations`` parameter and will be
removed in a future release. To update existing code, create a simple
VOI LUT transformation instead and pass to the ``voi_lut_transformations``
parameter. So this:

.. code-block:: python

   import highdicom as hd

   pm = hd.pm.ParametricMap(
       ...,
       window_center=window_center,
       window_width=window_width,
       ...,
   )

can be replaced with this to give the same output object:

.. code-block:: python

   import highdicom as hd

   pm = hd.pm.ParametricMap(
       ...,
       voi_lut_transformations=[
           hd.VOILUTTransformation(
               window_center=window_center,
               window_width=window_width,
           )
       ],
       ...,
   )

Deprecation of ``bits_allocated`` parameter in ``SCImage``
----------------------------------------------------------

Until highdicom 0.29.0, the constructor of :class:`highdicom.sc.SCImage` (and
its classmethod :meth:`highdicom.sc.SCImage.from_ref_dataset()`) had a required
parameter named ``bits_allocated``. However, there were several issues with
this. Firstly, it would accept a value of 12, which is not valid for use with
Bits Allocated. For other values, it had to match exactly the number of bits in
the datatype of the ``pixel_array`` parameter, making it serve no useful
purpose other than make the API more complex for users.

In version 0.29.0, the parameter was deprecated. The number of bits allocated
is now inferred from the datatype of ``pixel_array``. By default, the number of
bits stored will match the number of bits allocated. A new keyword-only
``bits_stored`` parameter allows you to specify a number of bits stored that
differs from the number of bits allocated. To minimize disruption for existing
code, the constructor will continue to accept ``bits_allocated`` as a keyword
parameter, and treat it as if the same value were passed to ``bits_stored``,
but issue a warning instructing the user to update the code.

Unfortunately, code that passes ``bits_allocated`` as a positional argument
will break with this change. In this case, users should either remove this
argument entirely to have bits allocated and bits stored inferred from the
pixel array, or specify ``bits_stored`` instead.

.. _cielab-d50:

CIELab Conversions Now Use The D50 White Point
----------------------------------------------

DICOM encodes CIELab values (such as Recommended Display CIELab Value) in the
same way as the ICC Profile Connection Space (see :dcm:`PS3.3 C.10.7.1.1
<part03/sect_C.10.7.html#sect_C.10.7.1.1>`), i.e. relative to the D50
illuminant, whereas the native white point of sRGB is D65.

Prior to highdicom 0.29.0, the conversions implemented by
:class:`highdicom.color.CIELabColor` (``from_rgb``, ``from_string`` and
``to_rgb``) omitted the chromatic adaptation between the two white points and
therefore produced CIELab values relative to D65. From highdicom 0.29.0, sRGB
values are linearized, converted to CIE XYZ (D65), chromatically adapted to
D50 using the linear Bradford transform, and only then converted to CIELab
(and vice versa). The matrices and constants used are those of the `CSS Color
Module Level 4 sample code
<https://www.w3.org/TR/css-color-4/#color-conversion-code>`_, matching the
behavior of DCMTK (changed after version 3.7.0) and PixelMed.

No code changes are required, but note that the CIELab values stored in files
created with highdicom 0.29.0 and later differ slightly from those created
with earlier versions for the same RGB input. Neutral (gray) colors are
unaffected; for chromatic colors the a* and b* components change. For example,
pure red (255, 0, 0) was previously encoded as L*a*b* (53.23, 80.11, 67.22)
and is now encoded as (54.29, 80.81, 69.89).

.. _modified-codes:

Codes With Modifiers in Segmentation and Annotation Objects
-----------------------------------------------------------

In highdicom 0.29.0, the segmented property type of a segment (in
:class:`highdicom.seg.SegmentDescription`), the annotated property type of an
annotation group (in :class:`highdicom.ann.AnnotationGroup`), and the anatomic
regions and primary anatomic structures of both, may include modifier codes
(for example to specify laterality) via the new classes
:class:`highdicom.seg.SegmentedPropertyType`,
:class:`highdicom.ann.AnnotatedPropertyType`,
:class:`highdicom.AnatomicRegion` and
:class:`highdicom.PrimaryAnatomicStructure`. See :ref:`coding-modifiers`,
:ref:`seg-modifiers` and :ref:`ann-modifiers` for details.

Existing code continues to work without modification, but some behavior has
changed:

* The properties
  :attr:`highdicom.seg.SegmentDescription.segmented_property_type`,
  :attr:`highdicom.seg.SegmentDescription.anatomic_regions`,
  :attr:`highdicom.seg.SegmentDescription.primary_anatomic_structures`,
  :attr:`highdicom.ann.AnnotationGroup.annotated_property_type`,
  :attr:`highdicom.ann.AnnotationGroup.anatomic_regions`,
  :attr:`highdicom.ann.AnnotationGroup.primary_anatomic_structures` and
  :attr:`highdicom.seg.Segmentation.segmented_property_types` now return
  instances of the new sub-classes of :class:`highdicom.sr.CodedConcept`,
  rather than plain :class:`highdicom.sr.CodedConcept` objects. These can be
  used in the same way, and additionally have ``modifiers`` and ``unmodified``
  properties.
* When searching with the ``segmented_property_type`` argument of
  :meth:`highdicom.seg.Segmentation.get_segment_numbers` and
  :meth:`highdicom.seg.Segmentation.get_tracking_ids`, or the
  ``annotated_property_type`` argument of
  :meth:`highdicom.ann.MicroscopyBulkSimpleAnnotations.get_annotation_groups`,
  a plain :class:`pydicom.sr.coding.Code` or
  :class:`highdicom.sr.CodedConcept` matches the root code only (ignoring any
  modifiers, as before), whereas an instance of the new class with modifiers
  must match the modifiers as well.
* A code that has modifiers is not equal (using ``==``) to the same root code
  without modifiers. Be aware that, because the ``==`` operator of
  ``pydicom.sr.coding.Code`` cannot be changed by highdicom, the expression
  ``Code == modified_code`` ignores the modifiers, whereas
  ``modified_code == Code`` does not. To compare codes in a way that is safe
  in all situations, use the new function :func:`highdicom.sr.codes_equal`.
  See :ref:`coding-gotcha`.

To compare only root codes in existing code, either use
:func:`highdicom.sr.codes_equal` with ``ignore_modifiers=True`` or compare the
``unmodified`` property:

.. code-block:: python

   import highdicom as hd
   from pydicom.sr.codedict import codes

   seg = hd.seg.segread('path/to/seg.dcm')
   desc = seg.get_segment_description(1)

   # Compares the root code only, whether or not the segment has modifiers
   assert hd.sr.codes_equal(
       desc.segmented_property_type,
       codes.SCT.Kidney,
       ignore_modifiers=True,
   )
   assert desc.segmented_property_type.unmodified == codes.SCT.Kidney

.. _match-geometry-tolerances:

Tolerances in ``match_geometry``
--------------------------------

In highdicom 0.29.0, the ``tol`` parameter of
:meth:`highdicom.Volume.match_geometry` and
:meth:`highdicom.VolumeGeometry.match_geometry` is deprecated. It previously
governed both the voxel spacing and the position comparisons using a very
tight default of ``1e-5`` that often caused spurious failures with real DICOM
data. It is replaced by three more specific parameters:

* ``spacing_tol`` (default ``1e-3``): the ratio of the two volumes' voxel
  spacings must be within ``spacing_tol * n`` of the nearest integer ``n``, so
  the tolerance is relative to the step size.
* ``position_tol`` (default ``1e-2``): the translation between the volumes
  must be within this fraction of a voxel of a whole number of voxels. This
  is also applied to the misalignment at the far end of the grid, so that
  small spacing differences that accumulate across a volume are detected.
* ``parallel_tol``: the tolerance used when deciding whether direction
  vectors are parallel.

Passing ``tol`` still works but emits a ``DeprecationWarning`` and sets both
``spacing_tol`` and ``position_tol`` to the given value. To update your code,
replace ``tol`` with the new parameters:

.. code-block:: python

   # Before
   matched = volume.match_geometry(other, tol=1e-4)

   # After
   matched = volume.match_geometry(
       other,
       spacing_tol=1e-4,
       position_tol=1e-4,
   )

Note that the new defaults are more permissive for rounding error in
individual positions and spacings, but the far-end alignment check may reject
large volumes with slightly inexact spacings that were previously accepted. If
this occurs, increase ``position_tol``.

.. _empty-annotation-measurements:

Empty Annotation Measurements
-----------------------------

In highdicom 0.29.1 and earlier, a :class:`highdicom.ann.Measurements` whose
values were NaN for every annotation was written with an empty Floating Point
Values attribute (and an empty Annotation Index List). Floating Point Values is
a Type 1 attribute, so such files are not standards-compliant, and other
software may fail to read them. Reading the measurements of such a file with
an affected version also failed with a ``TypeError``.

Later versions raise a ``ValueError`` when all values passed to
:class:`highdicom.ann.Measurements` are NaN. Leave out a measurement that has
no value for any annotation in the group instead.

Existing files can still be read: :meth:`highdicom.ann.Measurements.get_values`
returns NaN for every annotation and emits a ``UserWarning``. Since the files
are not standard-compliant, we recommend re-creating them and omitting the
measurements.

.. _ann-point-index-list:

Encoding of Long Primitive Point Index List in Microscopy Bulk Simple Annotations
---------------------------------------------------------------------------------

Before version 0.30.0, highdicom encoded the *Long Primitive Point Index List*
(0066,0040) in :class:`highdicom.ann.AnnotationGroup` objects with Graphic Type
of POLYGON or POLYLINE incorrectly. Specifically it stored (one-based) indices
of the annotations treating the *Point Coordinate Data* as a list of scalar
values whereas the standard states that it should store (one-based) indices
that treat *Point Coordinate Data* as a list of coordinate tuples of 2 or 3
scalar values, as appropriate. For example, for two 2D polygons where the first
has 4 points, the correct value of *Long Primitive Point Index List* is ``[1,
5]``, whereas earlier versions of highdicom wrote ``[1, 9]``. Due to the
confusion caused on this point, a correction proposal, [CP
2683](https://www.dclunie.com/dicom-status/status.html#CP2683 is under
consideration by the DICOM Standards Committee as of the time of writing
(December 2026).

As of version 0.30.0, newly created annotation groups use the correct encoding,
however many objects created with earlier versions will be wrong. When reading,
:meth:`highdicom.ann.AnnotationGroup.get_graphic_data()` first tries to
interpret the data assuming it has been encoded correctly. If that fails
because it finds indices that are too high to be interpreted as point indices,
it will fall back to attempting to interpret the data using the old, incorrect,
encoding and issue a warning pointing to this section of the release notes.
However, this is a heuristic test that cannot succeed in all situations.

We strongly suggest that users correct any existing annotation objects to use
the correct encoding and apologize for inconvenience caused. The method
:meth:`highdicom.ann.MicroscopyBulkSimpleAnnotations.fix_legacy_point_indices`
returns a corrected copy of an existing object:

.. code-block:: python

   import highdicom as hd

   ann = hd.ann.annread("old_annotations.dcm")
   fixed = ann.fix_legacy_point_indices(
       series_instance_uid=hd.UID(),
       sop_instance_uid=hd.UID(),
   )
   fixed.save_as("fixed_annotations.dcm")

Some encodings are valid under both interpretations, so cannot be identified
from the values alone. For these, the method checks whether the object was
created by a version of highdicom before 0.30.0 (using the Contributing
Equipment Sequence or the file meta information) and corrects it only if so.
Pass ``force=True`` to correct such ambiguous encodings regardless.

See `issue #466 <https://github.com/ImagingDataCommons/highdicom/issues/466>`_.
