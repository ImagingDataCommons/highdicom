.. _pr:

Presentation States
===================

Presentation states are objects that describe how a separate image or image
series images should be displayed by a viewer application. This can include:

- :doc:`pixel_transforms` that override any that are specified within the
  images themselves
- Graphic annotations (such as lines, circles, polygons) that are displayed
  over the images
- Text annotations that are displayed over the images
- Crops/flips/rotations to apply to the image (not currently supported by
  *highdicom*)

Through their ability to overlay graphics on top of image, presentation states
therefore offer a simple way to represent analysis results (e.g. detected areas
of interest or segmentation contours) over an image. However, this is not
generally recommended because other IODs such as :doc:`seg` and :doc:`sr` offer
better ways to do this that are specifically intended for the purpose of
communicating analysis results, and therefore contain more complete,
standardized metadata describing the meaning and source of the analyses.
However, displaying presentation state objects is more widely supported by
DICOM viewers than Segmentations and Structured Reports, which is why they are
sometimes used for this purpose.

Presentation State IODs
-----------------------

There are four presentation state IODs supported by *highdicom* (though others
are defined in the standard). They have many similarities, but differ in the
types of images to which they apply and therefore the types of pixel transforms
they support. They are:

- *Grayscale Softcopy Presentation State*: These are applied to grayscale
  images to render them as altered grayscale images. The transformations of the
  pixel values are limited to grayscale, but this does *not* mean that graphic
  and text annotations are limited to grayscale, they can be rendered in color.
  They are implemented in the class
  :class:`highdicom.pr.GrayscaleSoftcopyPresentationState`
- *Color Softcopy Presentation State*: These are applied to color images to
  render them as altered color images. They are implemented in the class
  :class:`highdicom.pr.ColorSoftcopyPresentationState`
- *Pseudo-Color Softcopy Presentation State*: These are applied to graysale
  images to transform them into color images for rendering. They are
  implemented in the class
  :class:`highdicom.pr.PseudoColorSoftcopyPresentationState`
- *Advanced Blending Presentation State*: These are used to blend multiple
  images together to form a composite image when rendered. They are implemented
  in the class :class:`highdicom.pr.AdvancedBlendingPresenetationState`.

Pixel Transforms
----------------

Pixel transforms are operations that transform the raw pixel values stored in
the image to a potentially different set of values that a viewer should
display. Pixel transforms are also found in image objects themselves as well as
presentation states and therefore have a dedicated documentation page here:
:doc:`pixel_transforms`. When a presentation state is used by a viewer, the
pixel transforms defined in the PR object override those stored in the original
image file.

The different PR IODs support different combinations of pixel transforms,
leading to different sets of parameters for the constructor of the highdicom
class. as follows (in the order they are applied)

- *Grayscale Softcopy Presentation State*:
   - A ``modality_lut_transformation`` of type
     :class:`highdicom.ModalityLUTTransformation` that define a mapping from
     the raw pixel values stored in the image to the range of values acquired
     by the modality. It is quite unusual to need to override the original
     image's modality LUT.
   - One or more ``voi_lut_transformations`` as a sequence of
     :class:`highdicom.pr.SoftcopyVOILUTTransformation`. These define a particular
     intensity range of "values of interest" to which the image should be
     limited for display. Particularly for modalities with high dynamic range
     (e.g., CTs and X-Rays), these allow you to render images that best display
     detail within a particular tissue type (e.g. soft tissue detail exists in
     a different intensity range to bone detail).
   - A ``presentation_lut_transformation`` of type
     :class:`highdicom.PresentationLUTTransformation`. This defines a final
     transformation that maps the output of previous stages to what the viewer
     renders. Most commonly this is used to invert the range of values for
     images stored with Photometric Interpretation of ``"MONOCHROME1"`` so that
     they display as expected. It is unusual to need to override an image's
     presentation LUT.
- *Color Softcopy Presentation State*:
   - An ``icc_profile`` of type ``bytes`` that performs color corrections to
     RGB values to account for differences in acquisition and rendering
     equipment.
- *Pseudo-Color Softcopy Presentation State*:
   - A ``modality_lut_transformation`` of type
     :class:`highdicom.ModalityLUTTransformation`, as in the Grayscale case.
   - One or more ``voi_lut_transformations`` as a sequence of
     :class:`highdicom.SoftcopyVOILUTTransformation` as in the Grayscale case.
   - A ``palette_color_lut_transformation`` of type
     :class:`highdicom.PaletteColorLUTTransformation` (required). This defines
     a lookup table (LUT) that maps grayscale values to 3-channel RGB values
     allowing you to apply color maps to underlying grayscale images for
     rendering.
   - An ``icc_profile`` of type ``bytes``, as in the Color case.
- *Advanced Blending Presentation State*:
   - An ``icc_profile`` of type ``bytes``, as in the Color case.

In highdicom's constructors, all pixel transform parameters are optional unless
noted otherwise above. If they are not specified, but a corresponding transform
exists in the referenced image, the referenced image transform will be copied
to the presentation state such that the image is displayed the same way with
the presentation state as without it.

Graphic and Text Objects
------------------------

There are two basic "building blocks" used to store annotations in Presentation
States: Graphic Objects and Text Objects. A presentation state may contain any
number of Graphic Objects and Text Objects.

Graphic Objects
~~~~~~~~~~~~~~~

A Graphic Object is represented by the :class:`highdicom.pr.GraphicObject` class.
The parameters for construction of a Graphic Object are:

- ``graphic_type`` (``str`` or :class:`highdicom.pr.GraphicTypeValues`). The
  type of graphic (such as point, circle, or polygon). This also defines the
  number of coordinates required in ``graphic_data``. See the documentation of
  :class:`highdicom.pr.GraphicTypeValues` for details. Note that the graphic
  types used in presentation states are similar to, but slightly different
  from, those used in Structured Reports.
- ``graphic_data`` (``numpy.ndarray``). An array of coordinates defining the
  graphic object. The shape of the array should be (N, 2), where N is the
  number of 2D points in this graphic object, which depends on the
  graphic type. Each row of the array therefore describes a (column, row)
  value for a single 2D point, and the interpretation of the points depends
  upon the graphic type.
- ``units`` (``str`` or :class:`highdicom.pr.AnnotationUnitsValues` The units
  in which each point in graphic data is expressed. See documentation of
  :class:`highdicom.pr.AnnotationUnitsValues` for details.

Additional optional parameters include:

- ``is_filled`` (``bool``): Whether the graphic object should be rendered as a
  solid shape (``True``), or just an outline (``False``). Using ``True`` is
  only valid when the graphic type is ``'CIRCLE'`` or ``'ELLIPSE'``, or the
  graphic type is ``'INTERPOLATED'`` or ``'POLYLINE'`` and the first and last
  points are equal giving a closed shape.
- ``tracking_id`` (``str``): User defined text identifier for tracking this
  finding or feature. Shall be unique within the domain in which it is used.
- ``tracking_uid`` (``str``): Unique identifier for tracking this finding or
  feature.

Some examples of constructing Graphic Objects are given below:

.. code-block:: python

    import highdicom as hd
    import numpy as np

    # Graphic Object containing a point
    point_object = hd.pr.GraphicObject(
        graphic_type=hd.pr.GraphicTypeValues.POINT,
        graphic_data=np.array([[15.0, 15.0]]),  # coordinates of point
        units=hd.pr.AnnotationUnitsValues.PIXEL,  # units for graphic data
    )

    # Graphic Object containing a polyline
    polyline_object = hd.pr.GraphicObject(
        graphic_type=hd.pr.GraphicTypeValues.POLYLINE,
        graphic_data=np.array([
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 20.0],
            [10.0, 20.0]]
        ),  # coordinates of polyline vertices
        units=hd.pr.AnnotationUnitsValues.PIXEL,  # units for graphic data
        tracking_id='Finding2',  # site-specific ID
        tracking_uid=hd.UID()  # highdicom will generate a unique ID
    )

Text Objects
~~~~~~~~~~~~

Text Objects are used to draw text overlays over the image. They are
represented by the class :class:`highdicom.pr.TextObject`, whose constructor
takes the following parameters:

- ``text_value`` (``str``): This is the actual string that you want to display
- ``bounding_box`` (``tuple[float, float, float, float]``): Coordinates of the
  bounding box in which the text should be displayed, given in the following
  order [left, top, right, bottom], where 'left' and 'right' are the horizontal
  offsets of the left and right sides of the box, respectively, and 'top' and
  'bottom' are the vertical offsets of the upper and lower sides of the box.
- ``anchor_point`` (``tuple[float, float]``): Location of a point in the image
  to which the text value is related, given as a (Column, Row) pair. This gives
  the viewer some freedom regarding how exactly the text is displayed relative
  to the anchor point.
- ``units`` (:class:`highdicom.pr.AnnotationUnitsValues` or ``str``): The units
  in which the coordinates of the bounding box and/or anchor point are
  expressed.

The location of the text must be defined using either ``bounding_box`` or
``anchor_point``, and not both.

Further optional parameters include:

- ``anchor_point_visible`` (``bool``): Whether the relationship between the
  anchor point and the text should be displayed in the image, for example via a
  line or arrow. By default, the anchor point is show. This parameter is
  ignored if the ``anchor_point`` is not provided.
- ``tracking_id`` (``str``): User defined text identifier for tracking this
  finding or feature. Shall be unique within the domain in which it is used.
- ``tracking_uid`` (``str``): Unique identifier for tracking this finding or
  feature.

Some examples of constructing Text Objects are given below:

.. code-block:: python

    import highdicom as hd

    # Text Object using a bounding box
    text_object_1 = hd.pr.TextObject(
        text_value="Suspected lesion",
        bounding_box=(100, 500, 150, 550),  # coordinates of bounding box
        units=hd.pr.AnnotationUnitsValues.PIXEL,  # units for bounding box
    )

    # Text Object using an anchor point and with tracking information
    text_object_2 = hd.pr.TextObject(
        text_value="Biopsy clip",
        anchor_point=(250, 300),  # coordinates of bounding box
        units=hd.pr.AnnotationUnitsValues.PIXEL,  # units for bounding box
        tracking_id='Clip-001',  # site-specific ID
        tracking_uid=hd.UID()  # highdicom will generate a unique ID
    )

Graphic Annotations, Graphic Layers, and Graphic Groups
-------------------------------------------------------

Graphic Objects and Text Objects are grouped together in multiple ways within a
Presentation State to create Graphic Annotations, Graphic Layers, and Graphic
Groups. Graphic Annotations actually contain the graphic objects and text
objects within the structure of the Presentation State file. Graphic Layers
define which objects are rendered above or below other objects. Graphic Groups
are optional, and provide a way to logically group objects in different layers
that belong together.

Graphic Layers
~~~~~~~~~~~~~~

A Graphic Layer object defines a set of objects that are rendered as a single
layer in the rendering pipeline, in a single color. The
:class:`highdicom.pr.GraphicLayer` class contains the information that defines
these layers. You don't place objects into a graphic layer, rather you
reference these layers later when you create Graphic Annotations (see
:ref:`graphic_annotations`). The ``order`` parameter, an integer, controls the
order in which layers are drawn. Layers with a lower order are drawn first, and
therefore appear underneath layers with a higher order if they overlap. You
must also provide a ``layer_name`` consistint of uppercase characters and
underscores only, and optionally a longer free-text description and display
color (using the :class:`highdicom.color.CIELabColor` class). It is probably
worth re-iterating here that it is perfectly valid to use any color in a
Grayscale Presentation State object (because "Grayscale" describes the input
image, not how it is rendered when the presentation state is applied).

Layer information is required, even if there is only a single layer in the
presentation state.

In this example, we define two layers and provide all optional attributes.

.. code-block:: python

    import highdicom as hd

    base_layer = hd.pr.GraphicLayer(
        layer_name='BASE_LAYER',
        order=1,
        description='Base layer for annotations',
        display_color=hd.color.CIELabColor.from_string('red')
    )

    upper_layer = hd.pr.GraphicLayer(
        layer_name='UPPER_LAYER',
        order=2,
        description='Upper layer for annotations',
        display_color=hd.color.CIELabColor.from_string('yellow')
    )


.. _graphic_annotations:

Graphic Annotations
~~~~~~~~~~~~~~~~~~~

Graphic Objects and Text Objects are grouped together within items of the
*GraphicAnnotationSequence* attribute. In highdicom we use the
:class:`highdicom.pr.GraphicAnnotation` class to represent these items. Any
number and combination of Graphic Objects and/or Text Objects may be placed
together in a Graphic Annotation, provided that there is at least one object
in total.

All objects within a Graphic Annotation belong to the same Graphic Layer (see
below) and are rendered over the same image or image frame (or set of images or
image frames). You can include different Graphic Annotations in a single
Presentation State object, with each drawn over a possibly different single
frame image from a series or different frame from a multiframe image.

To construct a Graphic Annotation, pass the list of images to which the
annotations apply, the Graphic Layer object to which the objects in this
annotation belong, and the objects themselves.

The following example uses the components we defined in the snippets above:

.. code-block:: python

    # Read the image dataset that the annotation should apply to
    image_dataset = pydicom.dcmread('/path/to/image.dcm')

    annotation = hd.pr.GraphicAnnotation(
        referenced_images=[image_dataset],
        graphic_layer=base_layer,
        graphic_objects=[polyline_object, point_object],
        text_objects=[text_object_1],
    )

If the Graphic Annotation is intended to apply to every image that is
referenced by the entire presentation state object (and every frame within
those images if any are multiframe images), then you may pass
``referenced_images=None`` explicitly (there is no default value). In this
situation, the annotation applies to all images and/or image frames passed to
the ``referenced_images`` parameter of the presentation state object
constructor that this Graphic Annotation is eventually included in (see below).

Graphic Groups
~~~~~~~~~~~~~~

Graphic Groups are similar to Graphic Layers in that they define a logical
grouping of objects, but, unlike Graphic Layers, they are optional. They are
intended to define groupings of objects that somehow "belong" together across
Graphivc Annotations, regardless of their layer and color. For example, you may
wish to group together a few graphic objects along with a text object
indicating what the graphics represent to represent a single region of interest
(lesion, fracture, etc) resulting from interpreting an image. The DICOM
standard states that objects belonging to the same Graphic Groups "shall be
handled together (e.g., rotate, move)" but leaves the specifics of this up to
the receiving application. Generally, we find it is not necessary to use
Graphic Groups, but you may find it helpful in certain situations.

Like Graphic Layers, you first define Graphic Groups in a
:class:`highdicom.pr.GraphicGroup` object, and then pass this item when
constructing the relevant Graphic Objects and Text Objects. The constructor of
:class:`highdicom.pr.GraphicGroup` requires an integer identifier
``graphic_group_id`` and free-text ``label``, and may optionally include a
longer free-text ``description``.

Simple construction of a Graphic Group therefore looks like this:

.. code-block:: python

    import highdicom as hd

    graphic_group = hd.pr.GraphicGroup(
        graphic_group_id=1,
        label='Suspected lesion',
    )

For an example of how to use Graphic Groups alongside the other relevant
classes, see :ref:`pr_example_with_groups`.

Constructing Presentation States
--------------------------------

To create a Presentation State object, you pass the standard :ref:`basic`, a
list of all referenced images, and any pixel transforms and Graphic Annotations
that you want to include. Graphic Layers and Graphic Groups that referenced by
the Graphic Annotations must also be passed directly to the constructor of the
Presentation State.

A full example of creating a
:class:`highdicom.pr.GrayscaleSoftcopyPresentationState` is given below. The
process for :class:`highdicom.pr.ColorSoftcopyPresentationState` or
:class:`highdicom.pr.PseudoColorSoftcopyPresentationState` is almost identical,
but the allowable pixel transforms differ.

.. code-block:: python

    import highdicom as hd

    import numpy as np
    from pydicom.valuerep import PersonName

    # Read in an example CT image
    image_dataset = hd.imread('path/to/image.dcm')

    # Create an annotation containing a polyline
    polyline = hd.pr.GraphicObject(
        graphic_type=hd.pr.GraphicTypeValues.POLYLINE,
        graphic_data=np.array([
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 20.0],
            [10.0, 20.0]]
        ),  # coordinates of polyline vertices
        units=hd.pr.AnnotationUnitsValues.PIXEL,  # units for graphic data
        tracking_id='Finding1',  # site-specific ID
        tracking_uid=hd.UID()  # highdicom will generate a unique ID
    )

    # Create a text object annotation
    text = hd.pr.TextObject(
        text_value='Important Finding!',
        bounding_box=np.array(
            [30.0, 30.0, 40.0, 40.0]  # left, top, right, bottom
        ),
        units=hd.pr.AnnotationUnitsValues.PIXEL,  # units for bounding box
        tracking_id='Finding1Text',  # site-specific ID
        tracking_uid=hd.UID()  # highdicom will generate a unique ID
    )

    # Create a single layer that will contain both graphics
    # There may be multiple layers, and each GraphicAnnotation object
    # belongs to a single layer
    layer = hd.pr.GraphicLayer(
        layer_name='LAYER1',
        order=1,  # order in which layers are displayed (lower first)
        description='Simple Annotation Layer',
    )

    # A GraphicAnnotation may contain multiple text and/or graphic objects
    # and is rendered over all referenced images
    annotation = hd.pr.GraphicAnnotation(
        referenced_images=[image_dataset],
        graphic_layer=layer,
        graphic_objects=[polyline],
        text_objects=[text]
    )

    # Assemble the components into a GSPS object
    gsps = hd.pr.GrayscaleSoftcopyPresentationState(
        referenced_images=[image_dataset],
        series_instance_uid=hd.UID(),
        series_number=123,
        sop_instance_uid=hd.UID(),
        instance_number=1,
        manufacturer='Manufacturer',
        manufacturer_model_name='Model',
        software_versions='v1',
        device_serial_number='Device XYZ',
        content_label='ANNOTATIONS',
        graphic_layers=[layer],
        graphic_annotations=[annotation],
        institution_name='MGH',
        institutional_department_name='Radiology',
        content_creator_name=PersonName.from_named_components(
            family_name='Doe',
            given_name='John'
        ),
        series_description='Example Presentation State',
    )

    # Save the GSPS file
    gsps.save_as('gsps.dcm')


.. _pr_example_with_groups:

Full Example with Graphic Groups
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following example shows how Graphic Groups, Graphic Layers, and Graphic
Annotations interact. We create two bounding box Graphic Objects showing the
locations of two fractures. Each bounding box is accompanied by a Text Object
labelling it. The two bounding boxes belong in a single Graphic Annotation in
one layer, and the textual labels in a second GraphicAnnotation in a higher
layer. However, a Graphic Group is used to tie each textual to its
corresponding bounding box, despite them existing in different Graphics
Annotations and layers.


.. code-block:: python

    import numpy as np
    import pydicom
    import highdicom as hd


    # Read the image dataset that the annotation should apply to
    # Here we use a file from highdicom's test data
    image_dataset = pydicom.dcmread('data/test_files/ct_image.dcm')

    # Two Graphic Layers, lower for graphics, higher for text
    graphics_layer = hd.pr.GraphicLayer(
        layer_name='GRAPHIC_LAYER',
        order=1,
        display_color=hd.color.CIELabColor.from_string('blue')
    )
    text_layer = hd.pr.GraphicLayer(
        layer_name='TEXT_LAYER',
        order=2,
        display_color=hd.color.CIELabColor.from_string('green')
    )

    # Two Graphic Groups, one for each fracture
    group_1 = hd.pr.GraphicGroup(
        graphic_group_id=1,
        label='Fracture 1',
    )
    group_2 = hd.pr.GraphicGroup(
        graphic_group_id=2,
        label='Fracture 2',
    )

    # Create Graphic and Text Objects
    bbox_1 = hd.pr.GraphicObject(
        graphic_type=hd.pr.GraphicTypeValues.POLYLINE,
        graphic_data=np.array([
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 20.0],
            [10.0, 20.0]]
        ),
        units=hd.pr.AnnotationUnitsValues.PIXEL,
        graphic_group=group_1,
    )
    text_1 = hd.pr.TextObject(
        text_value="Suspected Fracture 1",
        anchor_point=(15, 15),
        units=hd.pr.AnnotationUnitsValues.PIXEL,
        graphic_group=group_1,
    )

    bbox_2 = hd.pr.GraphicObject(
        graphic_type=hd.pr.GraphicTypeValues.POLYLINE,
        graphic_data=np.array([
            [80.0, 80.0],
            [100.0, 80.0],
            [100.0, 100.0],
            [80.0, 100.0]]
        ),
        units=hd.pr.AnnotationUnitsValues.PIXEL,
        graphic_group=group_2,
    )
    text_2 = hd.pr.TextObject(
        text_value="Suspected Fracture 2",
        anchor_point=(90, 90),
        units=hd.pr.AnnotationUnitsValues.PIXEL,
        graphic_group=group_2,
    )

    # Create the Graphic Annotations containing the objects, one for the
    # bounding boxes and one for the text
    graphic_annotation = hd.pr.GraphicAnnotation(
        referenced_images=[image_dataset],
        graphic_layer=graphics_layer,
        graphic_objects=[bbox_1, bbox_2],
    )
    text_annotation = hd.pr.GraphicAnnotation(
        referenced_images=[image_dataset],
        graphic_layer=text_layer,
        text_objects=[text_1, text_2],
    )

    # Assemble the components into a GSPS object
    gsps = hd.pr.GrascaleSoftcopyPresentationState(
        referenced_images=[image_dataset],
        series_instance_uid=hd.UID(),
        series_number=123,
        sop_instance_uid=hd.UID(),
        instance_number=1,
        manufacturer='Manufacturer',
        manufacturer_model_name='Model',
        software_versions='v1',
        device_serial_number='Device XYZ',
        content_label='ANNOTATIONS',
        graphic_layers=[graphics_layer, text_layer],
        graphic_groups=[group_1, group_2],
        graphic_annotations=[graphic_annotation, text_annotation],
        institution_name='MGH',
        institutional_department_name='Radiology',
        series_description='Example Presentation State',
    )

    # Save the GSPS file
    gsps.save_as('gsps_with_groups.dcm')

TODO example with VOI LUT and maybe other transforms

Advanced Blending Presentation States
-------------------------------------

TODO

