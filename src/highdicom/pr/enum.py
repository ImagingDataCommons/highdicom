"""Enumerated values specific to Presentation State IODs."""

from enum import Enum


class AnnotationUnitsValues(Enum):

    """

    Enumerated values for annotation units, describing how the stored values
    relate to the image position.

    """

    PIXEL = 'PIXEL'
    """Image coordinates within an individual image image frame.

    Image coordinates in pixel unit specified with sub-pixel resolution such
    that the origin, which is at the Top Left Hand Corner (TLHC) of the TLHC
    pixel is (0.0, 0.0), the Bottom Right Hand Corner (BRHC) of the TLHC pixel
    is (1.0, 1.0), and the BRHC of the BRHC pixel is (Columns, Rows).  The
    values must be within the range (0, 0) to (Columns, Rows).

    """

    DISPLAY = 'DISPLAY'
    """Display coordinates.

    Display coordinates in pixel unit specified with sub-pixel resolution,
    where (0.0, 0.0) is the top left hand corner of the displayed area and
    (1.0, 1.0) is the bottom right hand corner of the displayed area. Values
    are between 0.0 and 1.0.

    """

    MATRIX = 'MATRIX'
    """Image coordinates relative to the total pixel matrix of a tiled image.

    Image coordinates in pixel unit specified with sub-pixel resolution such
    that the origin, which is at the Top Left Hand Corner (TLHC) of the TLHC
    pixel of the Total Pixel Matrix, is (0.0, 0.0), the Bottom Right Hand
    Corner (BRHC) of the TLHC pixel is (1.0, 1.0), and the BRHC of the BRHC
    pixel of the Total Pixel Matrix is (Total Pixel Matrix Columns,Total Pixel
    Matrix Rows).  The values must be within the range (0.0, 0.0) to (Total
    Pixel Matrix Columns, Total Pixel Matrix Rows). MATRIX may be used only if
    the referenced image is tiled (i.e. has attributes Total Pixel Matrix Rows
    and Total Pixel Matrix Columns).

    """


class TextJustificationValues(Enum):

    """Enumerated values for attribute Bounding Box Text Horizontal
    Justification.

    """

    LEFT = 'LEFT'
    CENTER = 'CENTER'
    RIGHT = 'RIGHT'


class GraphicTypeValues(Enum):

    """Enumerated values for attribute Graphic Type.

    See :dcm:`C.10.5.2 <part03/sect_C.10.5.html#sect_C.10.5.1.2>`.

    """

    CIRCLE = 'CIRCLE'
    """A circle defined by two (column,row) pairs.

    The first pair is the central point and
    the second pair is a point on the perimeter of the circle.

    """

    ELLIPSE = 'ELLIPSE'
    """An ellipse defined by four pixel (column,row) pairs.

    The first two pairs specify the endpoints of the major axis and
    the second two pairs specify the endpoints of the minor axis.

    """

    INTERPOLATED = 'INTERPOLATED'
    """List of end points between which a line is to be interpolated.

    The exact nature of the interpolation is an implementation detail of
    the software rendering the object.

    Each point is represented by a (column,row) pair.

    """

    POINT = 'POINT'
    """A single point defined by two values (column,row)."""

    POLYLINE = 'POLYLINE'
    """List of end points between which straight lines are to be drawn.

    Each point is represented by a (column,row) pair.

    """


class BlendingModeValues(Enum):

    """Enumerated values for the Blending Mode attribute.

    Pixel values are additively blended using alpha compositioning with
    premultiplied alpha. The Blending Mode attribute describes how the
    premultiplier alpha value is computed for each image.

    """

    EQUAL = 'EQUAL'
    """Additive blending of two or more images with equal alpha premultipliers.

    Pixel values of *n* images are additively blended in an iterative fashion
    after premultiplying pixel values with a constant alpha value, which is
    either 0 or 1/n of the value of the Relative Opacity attribute:
    1/n * Relative Opacity * first value + 1/n * Relative Opacity * second value

    """

    FOREGROUND = 'FOREGROUND'
    """Additive blending of two images with different alpha premultipliers.

    The first image serves as background and the second image serves as
    foreground.
    Pixel values of the two images are additively blended after premultiplying
    the pixel values of each image with a different alpha value, which is
    computed from the value of the Relative Opacity attribute:
    Relative Opacity * first value + (1 - Relative Opacity) * second value

    """


class HorizontalAlignmentValues(Enum):

    """Enumerated values for attribute Horizontal Alignment.

    Horizontal position of the text relative to the vertical edges of the
    bounding box of a text object.

    See :dcm:`C.10.5.1.3.12 <part03/sect_C.10.5.html#sect_C.10.5.1.3.12>`.

    """

    LEFT = 'LEFT'
    CENTER = 'CENTER'
    RIGHT = 'RIGHT'


class VerticalAlignmentValues(Enum):

    """Enumerated values for attribute Vertical Alignment.

    Vertical position of the text relative to the horizontal edges of the
    bounding box of a text object.

    See :dcm:`C.10.5.1.3.12 <part03/sect_C.10.5.html#sect_C.10.5.1.3.12>`.

    """

    TOP = 'TOP'
    CENTER = 'CENTER'
    BOTTOM = 'BOTTOM'


class ShadowStyleValues(Enum):

    """Enumerated values for attribute Shadow Style.

    See :dcm:`C.10.5.1.3.13.2 <part03/sect_C.10.5.html#sect_C.10.5.1.3.13.2>`.

    """

    NORMAL = 'NORMAL'
    """The shadow is drawn on one side of the contour of the object."""

    OUTLINED = 'OUTLINED'
    """The shadow is drawn around the contour of the object."""

    OFF = 'OFF'
    """No shadow is drawn."""


class LineDashingStyleValues(Enum):

    """Enumerated values for attribute Line Dashing Style.

    See :dcm:`C.10.5.1.3.13.1 <part03/sect_C.10.5.html#sect_C.10.5.1.3.13.1>`.

    """

    SOLID = 'SOLID'
    """The line is drawn entirely with the foreground ("pattern on") color."""

    DASHED = 'DASHED'
    """The line is drawn according to a line pattern.

    One part of the line is drawn with the foreground ("pattern on") color
    and the other part with the background ("pattern off") color.

    """


class FillModeValues(Enum):

    """Enumerated values for attribute Fill Mode.

    See :dcm:`C.10.5.1.3.14.1 <part03/sect_C.10.5.html#sect_C.10.5.1.3.14.1>`.

    """

    SOLID = 'SOLID'
    """The object is filled with the foreground ("pattern on") color."""

    STIPPELED = 'STIPPELED'
    """The object is filled according to a fill pattern.

    Note that this is the spelling used by the DICOM standard.

    """
