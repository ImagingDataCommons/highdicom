"""Data Elements that are specific to the Presentation State IODs."""
import datetime
import logging
import math
from collections import defaultdict

import numpy as np
from pydicom.dataset import Dataset
from pydicom.sr.coding import Code
from pydicom.multival import MultiValue
from pydicom.valuerep import DA, PersonName, TM
from collections.abc import Sequence

from highdicom.color import CIELabColor
from highdicom.content import (
    _add_content_information,
    _add_palette_color_lookup_table_attributes,
    ContentCreatorIdentificationCodeSequence,
    ModalityLUTTransformation,
    PaletteColorLUTTransformation,
    PresentationLUTTransformation,
    ReferencedImageSequence,
    VOILUT,
    VOILUTTransformation,
)
from highdicom.enum import (
    RescaleTypeValues,
    VOILUTFunctionValues,
)
from highdicom.pr.enum import (
    AnnotationUnitsValues,
    BlendingModeValues,
    FillModeValues,
    GraphicTypeValues,
    HorizontalAlignmentValues,
    LineDashingStyleValues,
    ShadowStyleValues,
    TextJustificationValues,
    VerticalAlignmentValues,
)
from highdicom.sr.coding import CodedConcept
from highdicom.uid import UID
from highdicom.spatial import is_tiled_image
from highdicom.valuerep import (
    _check_code_string,
    _check_long_string,
    _check_short_text,
    check_person_name,
)
from highdicom._standard_utils import is_multiframe_image


logger = logging.getLogger(__name__)


class GraphicLayer(Dataset):

    """A layer of graphic annotations that should be rendered together."""

    def __init__(
        self,
        layer_name: str,
        order: int,
        description: str | None = None,
        display_color: CIELabColor | None = None
    ):
        """

        Parameters
        ----------
        layer_name: str
            Name for the layer.  Should be a valid DICOM Code String (CS), i.e.
            16 characters or fewer containing only uppercase letters, spaces
            and underscores.
        order: int
            Integer indicating the order in which this layer should be rendered.
            Lower values are rendered first.
        description: Union[str, None], optional
            A description of the contents of this graphic layer.
        display_color: Union[highdicom.color.CIELabColor, None], optional
            A default color value for rendering this layer.

        """
        super().__init__()
        _check_code_string(layer_name)
        self.GraphicLayer = layer_name
        if not isinstance(order, int):
            raise TypeError('"order" must be an integer.')
        self.GraphicLayerOrder = order
        if description is not None:
            _check_long_string(description)
            self.GraphicLayerDescription = description
        if display_color is not None:
            if not isinstance(display_color, CIELabColor):
                raise TypeError(
                    '"display_color" must be of type '
                    'highdicom.color.CIELabColor.'
                )
            self.GraphicLayerRecommendedDisplayCIELabValue = list(
                display_color.value
            )


class GraphicGroup(Dataset):

    """Dataset describing a grouping of annotations.

    Note
    ----
    ``GraphicGroup`` s represent an independent concept from ``GraphicLayer``
    s. Where a ``GraphicLayer`` (:class:`highdicom.pr.GraphicLayer`) specifies
    which annotations are rendered first, a ``GraphicGroup`` specifies which
    annotations belong together and shall be handled together (e.g., rotate,
    move) independent of the ``GraphicLayer`` to which they are assigned.

    Each annotation (:class:`highdicom.pr.GraphicObject` or
    :class:`highdicom.pr.TextObject`) may optionally be assigned to a single
    ``GraphicGroup`` upon construction, whereas assignment to a
    :class:`highdicom.pr.GraphicLayer` is required.

    For example, suppose a presentation state is to include two
    ``GraphicObject`` s, each accompanied by a corresponding ``TextObject`` that
    indicates the meaning of the graphic and should be rendered above the
    ``GraphicObject`` if they overlap. In this situation, it may be useful to
    group each ``TextObject`` with the corresponding ``GraphicObject`` as a
    distinct ``GraphicGroup`` (giving two ``GraphicGroup`` s each containing one
    ``TextObject`` and one ``GraphicObject``) and also place both
    ``GraphicObject`` s in one ``GraphicLayer`` and both ``TextObject`` s in a
    second ``GraphicLayer`` with a higher ``order`` to control rendering.

    """
    def __init__(
        self,
        graphic_group_id: int,
        label: str,
        description: str | None = None
    ):
        """

        Parameters
        ----------
        graphic_group_id: int
            A positive integer that uniquely identifies this graphic group.
        label: str
            Name used to identify the Graphic Group (maximum 64 characters).
        description: Union[str, None], optional
            Description of the group (maximum 10240 characters).

        """
        super().__init__()
        if not isinstance(graphic_group_id, int):
            raise TypeError(
                'Argument "graphic_group_id" must be an integer.'
            )
        if graphic_group_id < 1:
            raise ValueError(
                'Argument "graphic_group_id" must be a positive integer.'
            )
        self.GraphicGroupID = graphic_group_id
        _check_long_string(label)
        self.GraphicGroupLabel = label
        if description is not None:
            _check_short_text(description)
            self.GraphicGroupDescription = description

    @property
    def graphic_group_id(self) -> int:
        """int: The ID of the graphic group."""
        return self.GraphicGroupID


def _check_style_color(color: CIELabColor, name: str) -> list[int]:
    """Check a color parameter and return the value to store.

    Parameters
    ----------
    color: highdicom.color.CIELabColor
        Color to check.
    name: str
        Name of the parameter, used in error messages.

    Returns
    -------
    list[int]
        Triplet of unsigned 16 bit integers to store in the dataset.

    """
    if not isinstance(color, CIELabColor):
        raise TypeError(
            f'Argument "{name}" must be of type '
            'highdicom.color.CIELabColor.'
        )
    return list(color.value)


def _check_style_opacity(opacity: float, name: str) -> float:
    """Check an opacity parameter and return the value to store.

    Parameters
    ----------
    opacity: float
        Opacity (alpha) value to check.
    name: str
        Name of the parameter, used in error messages.

    Returns
    -------
    float
        Opacity as a float in the range 0.0 to 1.0.

    """
    opacity = float(opacity)
    # The comparison is written such that it also fails for "not a number"
    if not (0.0 <= opacity <= 1.0):
        raise ValueError(
            f'Argument "{name}" must be in the range 0.0 to 1.0.'
        )
    return opacity


def _check_style_shadow_offset(
    shadow_offset: Sequence[float]
) -> tuple[float, float]:
    """Check a shadow offset parameter and return the value to store.

    Parameters
    ----------
    shadow_offset: Sequence[float]
        Offset of the shadow as an (X, Y) pair.

    Returns
    -------
    tuple[float, float]
        Offset of the shadow in the X and Y directions.

    """
    if len(shadow_offset) != 2:
        raise ValueError(
            'Argument "shadow_offset" must contain two values.'
        )
    offset_x, offset_y = float(shadow_offset[0]), float(shadow_offset[1])
    if not (math.isfinite(offset_x) and math.isfinite(offset_y)):
        raise ValueError(
            'Argument "shadow_offset" must contain finite values.'
        )
    return offset_x, offset_y


class TextStyle(Dataset):

    """Dataset describing the recommended style for rendering a text object.

    A text style allows an individual text object to be given its own color
    and font, overriding the recommended display value of the graphic layer
    to which the object belongs.

    See :dcm:`C.10.5.1.3.12 <part03/sect_C.10.5.html#sect_C.10.5.1.3.12>`.

    """

    def __init__(
        self,
        color: CIELabColor,
        css_font_name: str = 'sans-serif',
        font_name: str | None = None,
        horizontal_alignment: HorizontalAlignmentValues | str | None = None,
        vertical_alignment: VerticalAlignmentValues | str | None = None,
        bold: bool = False,
        italic: bool = False,
        underlined: bool = False,
        shadow_style: ShadowStyleValues | str = ShadowStyleValues.OFF,
        shadow_offset: Sequence[float] | None = None,
        shadow_color: CIELabColor | None = None,
        shadow_opacity: float | None = None,
    ):
        """

        Parameters
        ----------
        color: highdicom.color.CIELabColor
            Color in which it is recommended that the text is rendered.
        css_font_name: str, optional
            Generic font name as defined within CSS (Cascading Style Sheets),
            for example ``'sans-serif'``, ``'serif'`` or ``'monospace'``.
            This is the font to use if ``font_name`` is not provided or
            cannot be rendered.
        font_name: Union[str, None], optional
            Name of the font as defined in ISO 32000 (the naming system used
            by PDF).
        horizontal_alignment: Union[highdicom.pr.HorizontalAlignmentValues, str, None], optional
            Horizontal position of the text relative to the vertical edges of
            the bounding box. Required if, and only if, the style is used
            with a text object that has a bounding box. Overrides the text
            justification of that text object.
        vertical_alignment: Union[highdicom.pr.VerticalAlignmentValues, str, None], optional
            Vertical position of the text relative to the horizontal edges of
            the bounding box. Required if, and only if, the style is used
            with a text object that has a bounding box.
        bold: bool, optional
            Whether the text should be rendered in bold.
        italic: bool, optional
            Whether the text should be rendered italicized.
        underlined: bool, optional
            Whether the text should be rendered underlined.
        shadow_style: Union[highdicom.pr.ShadowStyleValues, str], optional
            Style of the shadow of the text.
        shadow_offset: Union[Sequence[float], None], optional
            Offset of the shadow in the X and Y directions, in the units of
            the text object. Required if, and only if, ``shadow_style`` is
            not ``'OFF'``.
        shadow_color: Union[highdicom.color.CIELabColor, None], optional
            Color of the shadow. Required if, and only if, ``shadow_style``
            is not ``'OFF'``.
        shadow_opacity: Union[float, None], optional
            Opacity of the shadow in the range 0.0 (transparent) to 1.0
            (opaque). Required if, and only if, ``shadow_style`` is not
            ``'OFF'``.

        """  # noqa: E501
        super().__init__()
        self.TextColorCIELabValue = _check_style_color(color, 'color')

        _check_long_string(css_font_name)
        self.CSSFontName = css_font_name
        if font_name is not None:
            _check_long_string(font_name)
            self.FontName = font_name
            self.FontNameType = 'ISO_32000'

        if horizontal_alignment is not None:
            horizontal_alignment = HorizontalAlignmentValues(
                horizontal_alignment
            )
            self.HorizontalAlignment = horizontal_alignment.value
        if vertical_alignment is not None:
            vertical_alignment = VerticalAlignmentValues(vertical_alignment)
            self.VerticalAlignment = vertical_alignment.value

        shadow_style = ShadowStyleValues(shadow_style)
        self.ShadowStyle = shadow_style.value
        if shadow_style == ShadowStyleValues.OFF:
            if (
                shadow_offset is not None or
                shadow_color is not None or
                shadow_opacity is not None
            ):
                raise ValueError(
                    'Arguments "shadow_offset", "shadow_color" and '
                    '"shadow_opacity" may only be provided if "shadow_style" '
                    'is not "OFF".'
                )
        else:
            if (
                shadow_offset is None or
                shadow_color is None or
                shadow_opacity is None
            ):
                raise ValueError(
                    'Arguments "shadow_offset", "shadow_color" and '
                    '"shadow_opacity" are required if "shadow_style" is not '
                    '"OFF".'
                )
            offset_x, offset_y = _check_style_shadow_offset(shadow_offset)
            self.ShadowOffsetX = offset_x
            self.ShadowOffsetY = offset_y
            self.ShadowColorCIELabValue = _check_style_color(
                shadow_color,
                'shadow_color'
            )
            self.ShadowOpacity = _check_style_opacity(
                shadow_opacity,
                'shadow_opacity'
            )

        self.Underlined = 'Y' if underlined else 'N'
        self.Bold = 'Y' if bold else 'N'
        self.Italic = 'Y' if italic else 'N'

    @property
    def color(self) -> CIELabColor:
        """highdicom.color.CIELabColor: recommended color of the text"""
        return CIELabColor.from_dicom_value(self.TextColorCIELabValue)

    @property
    def css_font_name(self) -> str:
        """str: generic font name as defined within CSS"""
        return self.CSSFontName

    @property
    def font_name(self) -> str | None:
        """Union[str, None]: font name as defined in ISO 32000, if any"""
        return getattr(self, 'FontName', None)

    @property
    def horizontal_alignment(self) -> HorizontalAlignmentValues | None:
        """Union[highdicom.pr.HorizontalAlignmentValues, None]:
        horizontal position of the text within its bounding box, if any

        """
        if not hasattr(self, 'HorizontalAlignment'):
            return None
        return HorizontalAlignmentValues(self.HorizontalAlignment)

    @property
    def vertical_alignment(self) -> VerticalAlignmentValues | None:
        """Union[highdicom.pr.VerticalAlignmentValues, None]:
        vertical position of the text within its bounding box, if any

        """
        if not hasattr(self, 'VerticalAlignment'):
            return None
        return VerticalAlignmentValues(self.VerticalAlignment)

    @property
    def bold(self) -> bool:
        """bool: whether the text should be rendered in bold"""
        return self.Bold == 'Y'

    @property
    def italic(self) -> bool:
        """bool: whether the text should be rendered italicized"""
        return self.Italic == 'Y'

    @property
    def underlined(self) -> bool:
        """bool: whether the text should be rendered underlined"""
        return self.Underlined == 'Y'

    @property
    def shadow_style(self) -> ShadowStyleValues:
        """highdicom.pr.ShadowStyleValues: style of the shadow"""
        return ShadowStyleValues(self.ShadowStyle)


class LineStyle(Dataset):

    """Dataset describing the recommended style for rendering the line of a
    graphic object.

    A line style allows an individual graphic object to be given its own
    color, overriding the recommended display value of the graphic layer to
    which the object belongs.

    See :dcm:`C.10.5.1.3.13 <part03/sect_C.10.5.html#sect_C.10.5.1.3.13>`.

    """

    def __init__(
        self,
        color: CIELabColor,
        thickness: float = 1.0,
        opacity: float = 1.0,
        dashing_style: (
            LineDashingStyleValues | str
        ) = LineDashingStyleValues.SOLID,
        line_pattern: int | None = None,
        off_color: CIELabColor | None = None,
        off_opacity: float | None = None,
        shadow_style: ShadowStyleValues | str = ShadowStyleValues.OFF,
        shadow_offset: Sequence[float] | None = None,
        shadow_color: CIELabColor | None = None,
        shadow_opacity: float | None = None,
    ):
        """

        Parameters
        ----------
        color: highdicom.color.CIELabColor
            Color in which it is recommended that the line is rendered (the
            foreground, or "pattern on", color).
        thickness: float, optional
            Thickness of the line, in the units of the graphic object.
        opacity: float, optional
            Opacity of the line in the range 0.0 (transparent) to 1.0
            (opaque).
        dashing_style: Union[highdicom.pr.LineDashingStyleValues, str], optional
            Dashing style of the line.
        line_pattern: Union[int, None], optional
            Pattern that defines a dashed line, as a 32 bit unsigned integer.
            Where a bit of the pattern is set the foreground color is drawn,
            otherwise the background color is drawn. For example, ``0x00FF``
            gives dashes and gaps of equal size. Required if, and only if,
            ``dashing_style`` is ``'DASHED'``.
        off_color: Union[highdicom.color.CIELabColor, None], optional
            Color of the parts of a dashed line that are off (the background,
            or "pattern off", color).
        off_opacity: Union[float, None], optional
            Opacity of the parts of a dashed line that are off, in the range
            0.0 (transparent) to 1.0 (opaque).
        shadow_style: Union[highdicom.pr.ShadowStyleValues, str], optional
            Style of the shadow of the line.
        shadow_offset: Union[Sequence[float], None], optional
            Offset of the shadow in the X and Y directions, in the units of
            the graphic object. Required if ``shadow_style`` is not
            ``'OFF'``.
        shadow_color: Union[highdicom.color.CIELabColor, None], optional
            Color of the shadow. Required if ``shadow_style`` is not
            ``'OFF'``.
        shadow_opacity: Union[float, None], optional
            Opacity of the shadow in the range 0.0 (transparent) to 1.0
            (opaque). Required if ``shadow_style`` is not ``'OFF'``.

        Note
        ----
        The standard requires the offset, color and opacity of the shadow to
        be present in a line style whatever the shadow style. If
        ``shadow_style`` is ``'OFF'`` and they are not provided, they are
        stored as a zero offset, black and fully transparent, respectively.

        """  # noqa: E501
        super().__init__()
        self.PatternOnColorCIELabValue = _check_style_color(color, 'color')
        if off_color is not None:
            self.PatternOffColorCIELabValue = _check_style_color(
                off_color,
                'off_color'
            )
        self.PatternOnOpacity = _check_style_opacity(opacity, 'opacity')
        if off_opacity is not None:
            self.PatternOffOpacity = _check_style_opacity(
                off_opacity,
                'off_opacity'
            )

        thickness = float(thickness)
        if not math.isfinite(thickness) or thickness <= 0.0:
            raise ValueError(
                'Argument "thickness" must be a positive, finite number.'
            )
        self.LineThickness = thickness

        dashing_style = LineDashingStyleValues(dashing_style)
        self.LineDashingStyle = dashing_style.value
        if dashing_style == LineDashingStyleValues.DASHED:
            if line_pattern is None:
                raise ValueError(
                    'Argument "line_pattern" is required if "dashing_style" '
                    'is "DASHED".'
                )
            if (
                isinstance(line_pattern, bool) or
                not isinstance(line_pattern, (int, np.integer))
            ):
                raise TypeError('Argument "line_pattern" must be an integer.')
            line_pattern = int(line_pattern)
            if line_pattern < 0 or line_pattern > 0xFFFFFFFF:
                raise ValueError(
                    'Argument "line_pattern" must be a 32 bit unsigned '
                    'integer.'
                )
            self.LinePattern = line_pattern
        elif line_pattern is not None:
            raise ValueError(
                'Argument "line_pattern" may only be provided if '
                '"dashing_style" is "DASHED".'
            )

        shadow_style = ShadowStyleValues(shadow_style)
        self.ShadowStyle = shadow_style.value
        if shadow_style == ShadowStyleValues.OFF:
            if shadow_offset is None:
                shadow_offset = (0.0, 0.0)
            if shadow_color is None:
                shadow_color = CIELabColor(0.0, 0.0, 0.0)
            if shadow_opacity is None:
                shadow_opacity = 0.0
        elif (
            shadow_offset is None or
            shadow_color is None or
            shadow_opacity is None
        ):
            raise ValueError(
                'Arguments "shadow_offset", "shadow_color" and '
                '"shadow_opacity" are required if "shadow_style" is not '
                '"OFF".'
            )
        offset_x, offset_y = _check_style_shadow_offset(shadow_offset)
        self.ShadowOffsetX = offset_x
        self.ShadowOffsetY = offset_y
        self.ShadowColorCIELabValue = _check_style_color(
            shadow_color,
            'shadow_color'
        )
        self.ShadowOpacity = _check_style_opacity(
            shadow_opacity,
            'shadow_opacity'
        )

    @property
    def color(self) -> CIELabColor:
        """highdicom.color.CIELabColor: recommended color of the line"""
        return CIELabColor.from_dicom_value(self.PatternOnColorCIELabValue)

    @property
    def thickness(self) -> float:
        """float: thickness of the line"""
        return float(self.LineThickness)

    @property
    def opacity(self) -> float:
        """float: opacity of the line"""
        return float(self.PatternOnOpacity)

    @property
    def dashing_style(self) -> LineDashingStyleValues:
        """highdicom.pr.LineDashingStyleValues: dashing style of the line"""
        return LineDashingStyleValues(self.LineDashingStyle)

    @property
    def line_pattern(self) -> int | None:
        """Union[int, None]: pattern of a dashed line, if any"""
        return getattr(self, 'LinePattern', None)

    @property
    def shadow_style(self) -> ShadowStyleValues:
        """highdicom.pr.ShadowStyleValues: style of the shadow"""
        return ShadowStyleValues(self.ShadowStyle)


class FillStyle(Dataset):

    """Dataset describing the recommended style for rendering the interior of
    a filled graphic object.

    See :dcm:`C.10.5.1.3.14 <part03/sect_C.10.5.html#sect_C.10.5.1.3.14>`.

    """

    def __init__(
        self,
        color: CIELabColor,
        opacity: float = 1.0,
        off_color: CIELabColor | None = None,
        off_opacity: float = 0.0,
        fill_mode: FillModeValues | str = FillModeValues.SOLID,
        fill_pattern: bytes | None = None,
    ):
        """

        Parameters
        ----------
        color: highdicom.color.CIELabColor
            Color with which it is recommended that the object is filled
            (the foreground, or "pattern on", color).
        opacity: float, optional
            Opacity of the fill in the range 0.0 (transparent) to 1.0
            (opaque).
        off_color: Union[highdicom.color.CIELabColor, None], optional
            Color of the parts of a fill pattern that are off (the
            background, or "pattern off", color).
        off_opacity: float, optional
            Opacity of the parts of a fill pattern that are off, in the range
            0.0 (transparent) to 1.0 (opaque).
        fill_mode: Union[highdicom.pr.FillModeValues, str], optional
            Texture with which the object is filled.
        fill_pattern: Union[bytes, None], optional
            Binary fill pattern of exactly 128 bytes, defining a 32 x 32
            matrix with one bit per display pixel that is replicated in tiles
            inside the object. A set bit corresponds to the foreground and
            the most significant bit of a byte to the leftmost pixel.
            Required if, and only if, ``fill_mode`` is ``'STIPPELED'``.

        """
        super().__init__()
        self.PatternOnColorCIELabValue = _check_style_color(color, 'color')
        if off_color is not None:
            self.PatternOffColorCIELabValue = _check_style_color(
                off_color,
                'off_color'
            )
        self.PatternOnOpacity = _check_style_opacity(opacity, 'opacity')
        self.PatternOffOpacity = _check_style_opacity(
            off_opacity,
            'off_opacity'
        )

        fill_mode = FillModeValues(fill_mode)
        self.FillMode = fill_mode.value
        if fill_mode == FillModeValues.STIPPELED:
            if fill_pattern is None:
                raise ValueError(
                    'Argument "fill_pattern" is required if "fill_mode" is '
                    '"STIPPELED".'
                )
            if not isinstance(fill_pattern, (bytes, bytearray)):
                raise TypeError('Argument "fill_pattern" must be bytes.')
            if len(fill_pattern) != 128:
                raise ValueError(
                    'Argument "fill_pattern" must contain exactly 128 bytes.'
                )
            self.FillPattern = bytes(fill_pattern)
        elif fill_pattern is not None:
            raise ValueError(
                'Argument "fill_pattern" may only be provided if "fill_mode" '
                'is "STIPPELED".'
            )

    @property
    def color(self) -> CIELabColor:
        """highdicom.color.CIELabColor: recommended color of the fill"""
        return CIELabColor.from_dicom_value(self.PatternOnColorCIELabValue)

    @property
    def opacity(self) -> float:
        """float: opacity of the fill"""
        return float(self.PatternOnOpacity)

    @property
    def fill_mode(self) -> FillModeValues:
        """highdicom.pr.FillModeValues: texture of the fill"""
        return FillModeValues(self.FillMode)

    @property
    def fill_pattern(self) -> bytes | None:
        """Union[bytes, None]: binary fill pattern, if any"""
        return getattr(self, 'FillPattern', None)


class GraphicObject(Dataset):

    """Dataset describing a graphic annotation object."""

    def __init__(
        self,
        graphic_type: GraphicTypeValues | str,
        graphic_data: np.ndarray,
        units: AnnotationUnitsValues | str,
        is_filled: bool = False,
        tracking_id: str | None = None,
        tracking_uid: str | None = None,
        graphic_group: GraphicGroup | None = None,
        line_style: LineStyle | None = None,
        fill_style: FillStyle | None = None,
    ):
        """

        Parameters
        ----------
        graphic_type: Union[highdicom.pr.GraphicTypeValues, str]
            Type of the graphic data.
        graphic_data: numpy.ndarray
            Graphic data contained in a 2D NumPy array. The shape of the array
            should be (N, 2), where N is the number of 2D points in this
            graphic object.  Each row of the array therefore describes a
            (column, row) value for a single 2D point, and the interpretation
            of the points depends upon the graphic type. See
            :class:`highdicom.pr.enum.GraphicTypeValues` for details.
        units: Union[highdicom.pr.AnnotationUnitsValues, str]
            The units in which each point in graphic data is expressed.
        is_filled: bool, optional
            Whether the graphic object should be rendered as a solid shape
            (``True``), or just an outline (``False``). Using ``True`` is only
            valid when the graphic type is ``'CIRCLE'`` or ``'ELLIPSE'``, or
            the graphic type is ``'INTERPOLATED'`` or ``'POLYLINE'`` and the
            first and last points are equal giving a closed shape.
        tracking_id: str, optional
            User defined text identifier for tracking this finding or feature.
            Shall be unique within the domain in which it is used.
        tracking_uid: str, optional
            Unique identifier for tracking this finding or feature.
        graphic_group: Union[highdicom.pr.GraphicGroup, None]
            Graphic group to which this annotation belongs.
        line_style: Union[highdicom.pr.LineStyle, None], optional
            Recommended style for rendering the line of this graphic object,
            including its color. Overrides the display color of the graphic
            layer to which the object belongs.
        fill_style: Union[highdicom.pr.FillStyle, None], optional
            Recommended style for rendering the interior of this graphic
            object, including its color. May only be provided if
            ``is_filled`` is ``True``.

        """
        super().__init__()

        self.GraphicDimensions = 2
        graphic_type = GraphicTypeValues(graphic_type)
        self.GraphicType = graphic_type.value
        units = AnnotationUnitsValues(units)
        self.GraphicAnnotationUnits = units.value

        if not isinstance(graphic_data, np.ndarray):
            raise TypeError('Argument "graphic_data" must be a numpy array.')
        if graphic_data.ndim != 2:
            raise ValueError('Argument "graphic_data" must be a 2D array.')
        if graphic_data.shape[1] != 2:
            raise ValueError(
                'Argument "graphic_data" must be an array of shape (N, 2).'
            )
        num_points = graphic_data.shape[0]
        self.NumberOfGraphicPoints = num_points

        if graphic_type == GraphicTypeValues.POINT:
            if num_points != 1:
                raise ValueError(
                    'Graphic data of type "POINT" '
                    'must be a single (column, row)'
                    'pair.'
                )
            if is_filled:
                raise ValueError(
                    'Setting "is_filled" to True is invalid when using a '
                    '"POINT" graphic type.'
                )
        elif graphic_type == GraphicTypeValues.CIRCLE:
            if num_points != 2:
                raise ValueError(
                    'Graphic data of type "CIRCLE" '
                    'must be two (column, row) pairs.'
                )
        elif graphic_type == GraphicTypeValues.ELLIPSE:
            if num_points != 4:
                raise ValueError(
                    'Graphic data of type "ELLIPSE" '
                    'must be four (column, row) pairs.'
                )
        elif graphic_type in (
            GraphicTypeValues.POLYLINE,
            GraphicTypeValues.INTERPOLATED,
        ):
            if num_points < 2:
                raise ValueError(
                    'Graphic data of type "POLYLINE" or "INTERPOLATED" '
                    'must be two or more (column, row) pairs.'
                )
            if is_filled:
                if not np.array_equal(graphic_data[0, :], graphic_data[-1, :]):
                    raise ValueError(
                        'Setting "is_filled" to True when using a '
                        '"POLYLINE" or "INTERPOLATED" graphic type requires '
                        'that the first and last points are equal, '
                        'i.e., that the graphic has a closed contour. '
                    )
        if units in (AnnotationUnitsValues.PIXEL, AnnotationUnitsValues.MATRIX):
            if graphic_data.min() < 0.0:
                raise ValueError('Graphic data must be non-negative.')
        elif units == AnnotationUnitsValues.DISPLAY:
            if graphic_data.min() < 0.0 or graphic_data.max() > 1.0:
                raise ValueError(
                    'Graphic data must be in the range 0.0 to 1.0 when using '
                    '"DISPLAY" units.'
                )
        self.GraphicData = graphic_data.flatten().tolist()
        self.GraphicFilled = 'Y' if is_filled else 'N'

        if (tracking_id is None) != (tracking_uid is None):
            raise TypeError(
                'If either "tracking_id" or "tracking_uid" is provided, the '
                'other must also be provided.'
            )
        if tracking_id is not None:
            self.TrackingID = tracking_id
            self.TrackingUID = tracking_uid

        if graphic_group is not None:
            if not isinstance(graphic_group, GraphicGroup):
                raise TypeError(
                    'Argument "graphic_group" should be of type '
                    'highdicom.pr.GraphicGroup.'
                )
            self.GraphicGroupID = graphic_group.graphic_group_id

        if line_style is not None:
            if not isinstance(line_style, LineStyle):
                raise TypeError(
                    'Argument "line_style" should be of type '
                    'highdicom.pr.LineStyle.'
                )
            self.LineStyleSequence = [line_style]

        if fill_style is not None:
            if not isinstance(fill_style, FillStyle):
                raise TypeError(
                    'Argument "fill_style" should be of type '
                    'highdicom.pr.FillStyle.'
                )
            if not is_filled:
                raise ValueError(
                    'Argument "fill_style" may only be provided if '
                    '"is_filled" is True.'
                )
            self.FillStyleSequence = [fill_style]

    @property
    def graphic_data(self) -> np.ndarray:
        """numpy.ndarray: n x 2 array of 2D coordinates"""
        return np.array(self.GraphicData).reshape(-1, 2)

    @property
    def graphic_type(self) -> GraphicTypeValues:
        """highdicom.pr.GraphicTypeValues: graphic type"""
        return GraphicTypeValues(self.GraphicType)

    @property
    def units(self) -> AnnotationUnitsValues:
        """highdicom.pr.AnnotationUnitsValues: annotation units"""
        return AnnotationUnitsValues(self.GraphicAnnotationUnits)

    @property
    def tracking_id(self) -> str | None:
        """Union[str, None]: tracking identifier"""
        return getattr(self, 'TrackingID', None)

    @property
    def tracking_uid(self) -> UID | None:
        """Union[highdicom.UID, None]: tracking UID"""
        if hasattr(self, 'TrackingUID'):
            return UID(self.TrackingUID)
        return None

    @property
    def graphic_group_id(self) -> int | None:
        """Union[int, None]: The ID of the graphic group, if any."""
        return getattr(self, 'GraphicGroupID', None)

    @property
    def line_style(self) -> Dataset | None:
        """Union[pydicom.Dataset, None]: The style of the line, if any.

        This is a :class:`highdicom.pr.LineStyle` if the object was created
        with one.

        """
        if not hasattr(self, 'LineStyleSequence'):
            return None
        return self.LineStyleSequence[0]

    @property
    def fill_style(self) -> Dataset | None:
        """Union[pydicom.Dataset, None]: The style of the fill, if any.

        This is a :class:`highdicom.pr.FillStyle` if the object was created
        with one.

        """
        if not hasattr(self, 'FillStyleSequence'):
            return None
        return self.FillStyleSequence[0]


class TextObject(Dataset):

    """Dataset describing a text annotation object."""

    def __init__(
        self,
        text_value: str,
        units: AnnotationUnitsValues | str,
        bounding_box: tuple[float, float, float, float] | None = None,
        anchor_point: tuple[float, float] | None = None,
        text_justification: (
            TextJustificationValues | str
        ) = TextJustificationValues.CENTER,
        anchor_point_visible: bool = True,
        tracking_id: str | None = None,
        tracking_uid: str | None = None,
        graphic_group: GraphicGroup | None = None,
        text_style: TextStyle | None = None,
    ):
        """

        Parameters
        ----------
        text_value: str
            The unformatted text value.
        units: Union[highdicom.pr.AnnotationUnitsValues, str]
            The units in which the coordinates of the bounding box and/or
            anchor point are expressed.
        bounding_box: Union[Tuple[float, float, float, float], None], optional
            Coordinates of the bounding box in which the text should be
            displayed, given in the following order [left, top, right, bottom],
            where 'left' and 'right' are the horizontal offsets of the left and
            right sides of the box, respectively, and 'top' and 'bottom' are
            the vertical offsets of the upper and lower sides of the box.
        anchor_point: Union[Tuple[float, float], None], optional
            Location of a point in the image to which the text value is related,
            given as a (Column, Row) pair.
        anchor_point_visible: bool, optional
            Whether the relationship between the anchor point and the text
            should be displayed in the image, for example via a line or arrow.
            This parameter is ignored if the anchor_point is not provided.
        tracking_id: str, optional
            User defined text identifier for tracking this finding or feature.
            Shall be unique within the domain in which it is used.
        tracking_uid: str, optional
            Unique identifier for tracking this finding or feature.
        graphic_group: Union[highdicom.pr.GraphicGroup, None], optional
            Graphic group to which this annotation belongs.
        text_style: Union[highdicom.pr.TextStyle, None], optional
            Recommended style for rendering this text object, including its
            color and font. Overrides the display color of the graphic layer
            to which the object belongs. The style must specify a horizontal
            and a vertical alignment if, and only if, ``bounding_box`` is
            provided.

        Note
        ----
        Either the ``anchor_point`` or the ``bounding_box`` parameter (or both)
        must be provided to localize the text in the image.

        """
        super().__init__()
        _check_short_text(text_value)
        self.UnformattedTextValue = text_value

        units = AnnotationUnitsValues(units)

        if bounding_box is None and anchor_point is None:
            raise TypeError(
                'Either an anchor point or a bounding box (or both) must be '
                'specified.'
            )

        if bounding_box is not None:
            if len(bounding_box) != 4:
                raise ValueError('Bounding box must contain four values.')
            if min(bounding_box) < 0.0:
                raise ValueError(
                    'All coordinates in the bounding box must be non-negative.'
                )
            if (
                bounding_box[0] >= bounding_box[2] or
                bounding_box[1] >= bounding_box[3]
            ):
                raise ValueError(
                    'The bottom right hand corner of the bounding box must be '
                    'below and to the right of the top left hand corner.'
                )
            self.BoundingBoxTopLeftHandCorner = list(bounding_box[:2])
            self.BoundingBoxBottomRightHandCorner = list(bounding_box[2:])
            text_justification = TextJustificationValues(text_justification)
            self.BoundingBoxTextHorizontalJustification = \
                text_justification.value
            self.BoundingBoxAnnotationUnits = units.value
            if units == AnnotationUnitsValues.DISPLAY:
                if max(bounding_box) > 1.0:
                    raise ValueError(
                        'All coordinates in the bounding box must be less '
                        'than or equal to 1 when using DISPLAY units.'
                    )

        if anchor_point is not None:
            if len(anchor_point) != 2:
                raise ValueError('Anchor point must contain two values.')
            if min(anchor_point) < 0.0:
                raise ValueError(
                    'All coordinates in the bounding box must be non-negative.'
                )
            self.AnchorPoint = list(anchor_point)
            self.AnchorPointAnnotationUnits = units.value
            self.AnchorPointVisibility = 'Y' if anchor_point_visible else 'N'
            if units == AnnotationUnitsValues.DISPLAY:
                if max(anchor_point) > 1.0:
                    raise ValueError(
                        'All coordinates in the anchor point must be less '
                        'than or equal to 1 when using DISPLAY units.'
                    )

        if (tracking_id is None) != (tracking_uid is None):
            raise TypeError(
                'If either "tracking_id" or "tracking_uid" is provided, the '
                'other must also be provided.'
            )
        if tracking_id is not None:
            self.TrackingID = tracking_id
            self.TrackingUID = tracking_uid

        if graphic_group is not None:
            if not isinstance(graphic_group, GraphicGroup):
                raise TypeError(
                    'Argument "graphic_group" should be of type '
                    'highdicom.pr.GraphicGroup.'
                )
            self.GraphicGroupID = graphic_group.graphic_group_id

        if text_style is not None:
            if not isinstance(text_style, TextStyle):
                raise TypeError(
                    'Argument "text_style" should be of type '
                    'highdicom.pr.TextStyle.'
                )
            has_alignment = (
                text_style.horizontal_alignment is not None,
                text_style.vertical_alignment is not None,
            )
            if bounding_box is not None and not all(has_alignment):
                raise ValueError(
                    'Argument "text_style" must specify a horizontal and a '
                    'vertical alignment if a bounding box is provided.'
                )
            if bounding_box is None and any(has_alignment):
                raise ValueError(
                    'Argument "text_style" must not specify a horizontal or '
                    'vertical alignment if no bounding box is provided.'
                )
            self.TextStyleSequence = [text_style]

    @property
    def text_value(self) -> str:
        """str: unformatted text value"""
        return self.UnformattedTextValue

    @property
    def bounding_box(self) -> tuple[float, float, float, float] | None:
        """Union[Tuple[float, float, float, float], None]:
        bounding box in the format [left, top, right, bottom]

        """
        if not hasattr(self, 'BoundingBoxTopLeftHandCorner'):
            return None
        return tuple(self.BoundingBoxTopLeftHandCorner) + tuple(
            self.BoundingBoxBottomRightHandCorner
        )

    @property
    def anchor_point(self) -> tuple[float, float] | None:
        """Union[Tuple[float, float], None]:
        anchor point as a (Row, Column) pair of image coordinates

        """
        if not hasattr(self, 'AnchorPoint'):
            return None
        return tuple(self.AnchorPoint)

    @property
    def units(self) -> AnnotationUnitsValues:
        """highdicom.pr.AnnotationUnitsValues: annotation units"""
        if hasattr(self, 'BoundingBoxAnnotationUnits'):
            return AnnotationUnitsValues(self.BoundingBoxAnnotationUnits)
        return AnnotationUnitsValues(self.AnchorPointAnnotationUnits)

    @property
    def tracking_id(self) -> str | None:
        """Union[str, None]: tracking identifier"""
        return getattr(self, 'TrackingID', None)

    @property
    def tracking_uid(self) -> UID | None:
        """Union[highdicom.UID, None]: tracking UID"""
        if hasattr(self, 'TrackingUID'):
            return UID(self.TrackingUID)
        return None

    @property
    def graphic_group_id(self) -> int | None:
        """Union[int, None]: The ID of the graphic group, if any."""
        return getattr(self, 'GraphicGroupID', None)

    @property
    def text_style(self) -> Dataset | None:
        """Union[pydicom.Dataset, None]: The style of the text, if any.

        This is a :class:`highdicom.pr.TextStyle` if the object was created
        with one.

        """
        if not hasattr(self, 'TextStyleSequence'):
            return None
        return self.TextStyleSequence[0]


class GraphicAnnotation(Dataset):

    """Dataset describing related graphic and text objects."""

    def __init__(
        self,
        referenced_images: Sequence[Dataset] | None,
        graphic_layer: GraphicLayer,
        referenced_frame_number: int | Sequence[int] | None = None,
        referenced_segment_number: int | Sequence[int] | None = None,
        graphic_objects: Sequence[GraphicObject] | None = None,
        text_objects: Sequence[TextObject] | None = None,
    ):
        """
        Parameters
        ----------
        referenced_images: Sequence[pydicom.dataset.Dataset] | None
            Sequence of referenced datasets. Graphic and text objects shall be
            rendered on all images in this list. If explicitly set to ``None``,
            the Referenced Image Sequence will not be included in the resulting
            dataset, which communicates that the graphic and text objects apply
            to all frames of all images in the Referenced Series Sequence of
            the presentation state that contains this Graphic Annotation (i.e.
            images passed to the ``referenced_images`` parameter of the
            constructor of the presentation state object that also includes
            this Graphic Annotation).
        graphic_layer: highdicom.pr.GraphicLayer
            Graphic layer to which this annotation should belong.
        referenced_frame_number: Union[int, Sequence[int], None], optional
            Frame number(s) in a multiframe image upon which annotations shall
            be rendered.
        referenced_segment_number: Union[int, Sequence[int], None], optional
            Frame number(s) in a multi-frame image upon which annotations shall
            be rendered.
        graphic_objects: Union[Sequence[highdicom.pr.GraphicObject], None], optional
            Graphic objects to render over the referenced images.
        text_objects: Union[Sequence[highdicom.pr.TextObject], None], optional
            Text objects to render over the referenced images.

        """  # noqa: E501
        super().__init__()

        if not isinstance(graphic_layer, GraphicLayer):
            raise TypeError(
                'Argument "graphic_layer" should be of type '
                'highdicom.pr.GraphicLayer.'
            )

        self.GraphicLayer = graphic_layer.GraphicLayer

        have_graphics = graphic_objects is not None and len(graphic_objects) > 0
        have_text = text_objects is not None and len(text_objects) > 0
        if not have_graphics and not have_text:
            raise TypeError(
                'Either "graphic_objects" or "text_objects" must contain at '
                'least one item.'
            )
        if graphic_objects is not None:
            for go in graphic_objects:
                if not isinstance(go, GraphicObject):
                    raise TypeError(
                        'All items in "graphic_objects" must be of type '
                        'highdicom.pr.GraphicObject'
                    )

            if len(graphic_objects) > 0:
                self.GraphicObjectSequence = graphic_objects

        if text_objects is not None:
            for to in text_objects:
                if not isinstance(to, TextObject):
                    raise TypeError(
                        'All items in text_objects must be of type '
                        'highdicom.pr.TextObject'
                    )

            if len(text_objects) > 0:
                self.TextObjectSequence = text_objects

        if referenced_images is None:
            if referenced_frame_number is not None:
                raise TypeError(
                    "Specifying 'referenced_frame_number' is invalid if "
                    "'referenced_images' is None."
                )
            if referenced_segment_number is not None:
                raise TypeError(
                    "Specifying 'referenced_segment_number' is invalid if "
                    "'referenced_images' is None."
                )
        else:
            self._check_referenced_images(
                referenced_images=referenced_images,
                referenced_frame_number=referenced_frame_number,
                referenced_segment_number=referenced_segment_number,
            )
            self.ReferencedImageSequence = ReferencedImageSequence(
                referenced_images=referenced_images,
                referenced_frame_number=referenced_frame_number,
                referenced_segment_number=referenced_segment_number
            )

    def _check_referenced_images(
        self,
        referenced_images: Sequence[Dataset],
        referenced_frame_number: int | Sequence[int] | None = None,
        referenced_segment_number: int | Sequence[int] | None = None,
    ):
        """Check references are valid and coordinates are consistent.

        """
        if len(referenced_images) == 0:
            raise ValueError('List of referenced images must not be empty.')

        referenced_series_uid = referenced_images[0].SeriesInstanceUID
        rows = referenced_images[0].Rows
        columns = referenced_images[0].Columns

        is_multiframe = any(
            is_multiframe_image(im) for im in referenced_images
        )
        if is_multiframe and len(referenced_images) > 1:
            raise ValueError(
                'If referenced images are multi-frame, only a single image '
                'should be passed.'
            )

        if (
            is_multiframe and
            referenced_frame_number is not None and
            referenced_segment_number is not None
        ):
            raise TypeError(
                'At most one of "referenced_frame_number" or '
                '"referenced_segment_number" should be provided.'
            )

        for ref_im in referenced_images:
            if ref_im.SeriesInstanceUID != referenced_series_uid:
                raise ValueError(
                    'All referenced images must belong to the same series.'
                )
            if (
                not is_tiled_image(ref_im) and
                (ref_im.Columns != columns or ref_im.Rows != rows)
            ):
                raise ValueError(
                    'All referenced images must have the same number '
                    'of rows and columns.'
                )

        if 'GraphicObjectSequence' in self:
            for go in self.GraphicObjectSequence:
                if (
                    go.units == AnnotationUnitsValues.MATRIX and
                    not is_tiled_image(referenced_images[0])
                ):
                    raise ValueError(
                        'Graphic Objects may only use MATRIX units if the '
                        'referenced images are tiled images. '
                    )
                self._check_coords(
                    go.graphic_data,
                    referenced_images[0],
                    go.units,
                )

        if 'TextObjectSequence' in self:
            for to in self.TextObjectSequence:
                if (
                    to.units == AnnotationUnitsValues.MATRIX and
                    not is_tiled_image(referenced_images[0])
                ):
                    raise ValueError(
                        'Text Objects may only use MATRIX units if the '
                        'referenced images are tiled images. '
                    )
                if to.bounding_box is not None:
                    graphic_data = np.array(to.bounding_box).reshape((2, 2))
                    self._check_coords(
                        graphic_data,
                        referenced_images[0],
                        to.units,
                    )
                if to.anchor_point is not None:
                    graphic_data = np.array(to.anchor_point).reshape((1, 2))
                    self._check_coords(
                        graphic_data,
                        referenced_images[0],
                        to.units,
                    )

    @staticmethod
    def _check_coords(
        graphic_data: np.ndarray,
        referenced_image: Dataset,
        units: AnnotationUnitsValues,
    ) -> None:
        """Check whether graphic data is valid for an image.

        Parameters
        ----------
        graphic_data: np.ndarray
            Graphic data as stored within a GraphicObject.
        referenced_image: pydicom.Dataset
            Image to which the graphic data refers.
        units: highdicom.pr.AnnotationUnitsValues
            Units in which the graphic data are expressed.

        Raises
        ------
        ValueError:
            Raises an exception if any value in graphic_data is outside the
            valid range of coordinates for referenced_image when using the
            units specified by the units parameter.

        """
        min_col = graphic_data[:, 0].min()
        max_col = graphic_data[:, 0].max()
        min_row = graphic_data[:, 1].min()
        max_row = graphic_data[:, 1].max()

        if units == AnnotationUnitsValues.DISPLAY:
            col_limit = 1.0
            row_limit = 1.0
            col_limit_msg = '1.0'
            row_limit_msg = '1.0'
        elif units == AnnotationUnitsValues.PIXEL:
            col_limit = float(referenced_image.Columns)
            row_limit = float(referenced_image.Rows)
            col_limit_msg = 'Columns'
            row_limit_msg = 'Rows'
        elif units == AnnotationUnitsValues.MATRIX:
            col_limit = float(referenced_image.TotalPixelMatrixColumns)
            row_limit = float(referenced_image.TotalPixelMatrixRows)
            col_limit_msg = 'TotalPixelMatrixColumns'
            row_limit_msg = 'TotalPixelMatrixRows'

        if (
            min_col < 0.0 or
            min_row < 0.0 or
            max_col > col_limit or
            max_row > row_limit
        ):
            raise ValueError(
                'Found graphic data outside the valid range within one or '
                'more GraphicObjects or TextObjects. When using units '
                f'of type {units.value}, all column coordinates must lie in '
                f'the range 0.0 to {col_limit_msg} and all row coordinates '
                f'must lie in the range 0.0 to {row_limit_msg}.'
            )


class SoftcopyVOILUTTransformation(VOILUTTransformation):

    """Dataset describing the VOI LUT Transformation as part of the Pixel
    Transformation Sequence to transform the modality pixel values into
    pixel values that are of interest to a user or an application.

    The description is specific to the application of the VOI LUT
    Transformation in the context of a Softcopy Presentation State, where
    potentially only a subset of explicitly referenced images should be
    transformed.

    """

    def __init__(
        self,
        window_center: float | Sequence[float] | None = None,
        window_width: float | Sequence[float] | None = None,
        window_explanation: str | Sequence[str] | None = None,
        voi_lut_function: VOILUTFunctionValues | str | None = None,
        voi_luts: Sequence[VOILUT] | None = None,
        referenced_images: ReferencedImageSequence | None = None,
    ):
        """

        Parameters
        ----------
        window_center: Union[float, Sequence[float], None], optional
            Center value of the intensity window used for display.
        window_width: Union[float, Sequence[float], None], optional
            Width of the intensity window used for display.
        window_explanation: Union[str, Sequence[str], None], optional
            Free-form explanation of the window center and width.
        voi_lut_function: Union[highdicom.VOILUTFunctionValues, str, None], optional
            Description of the LUT function parametrized by ``window_center``.
            and ``window_width``.
        voi_luts: Union[Sequence[highdicom.VOILUT], None], optional
            Intensity lookup tables used for display.
        referenced_images: Union[highdicom.ReferencedImageSequence, None], optional
            Images to which the VOI LUT Transformation described in this
            dataset applies. Note that if unspecified, the VOI LUT
            Transformation applies to every frame of every image referenced in
            the presentation state object that this dataset is included in.

        Note
        ----
        Either ``window_center`` and ``window_width`` should be provided or
        ``voi_luts`` should be provided, or both. ``window_explanation`` should
        only be provided if ``window_center`` is provided.

        """  # noqa: E501
        super().__init__(
            window_center=window_center,
            window_width=window_width,
            window_explanation=window_explanation,
            voi_lut_function=voi_lut_function,
            voi_luts=voi_luts
        )
        if referenced_images is not None:
            if not isinstance(referenced_images, ReferencedImageSequence):
                raise TypeError(
                    'Argument "referenced_images" must be of type '
                    'highdicom.ReferencedImageSequence.'
                )
            self.ReferencedImageSequence = referenced_images


def _add_presentation_state_identification_attributes(
    dataset: Dataset,
    content_label: str,
    content_description: str | None = None,
    concept_name: Code | CodedConcept | None = None,
    content_creator_name: str | PersonName | None = None,
    content_creator_identification: None | (
        ContentCreatorIdentificationCodeSequence
    ) = None,
) -> None:
    """Add attributes of module Presentation State Identification.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Dataset to which attributes should be added
    content_label: str
        A label used to describe the content of this presentation state.
        Must be a valid DICOM code string consisting only of capital
        letters, underscores and spaces.
    content_description: Union[str, None], optional
        Description of the content of this presentation state.
    concept_name: Union[pydicom.sr.coding.Code, highdicom.sr.CodedConcept], optional
        A coded description of the content of this presentation state.
    content_creator_name: Union[str, pydicom.valuerep.PersonName, None], optional
        Name of the person who created the content of this presentation
        state.
    content_creator_identification: Union[highdicom.ContentCreatorIdentificationCodeSequence, None], optional
        Identifying information for the person who created the content of
        this presentation state.

    """  # noqa: E501
    _add_content_information(
        dataset=dataset,
        content_label=content_label,
        content_description=content_description,
        content_creator_name=content_creator_name,
        content_creator_identification=content_creator_identification,
    )
    now = datetime.datetime.now()
    dataset.PresentationCreationDate = DA(now.date())
    dataset.PresentationCreationTime = TM(now.time())

    if concept_name is not None:
        if not isinstance(concept_name, (Code, CodedConcept)):
            raise TypeError(
                'Argument "concept_name" should be of type '
                'pydicom.sr.coding.Code or '
                'highdicom.sr.CodedConcept.'
            )
        dataset.ConceptNameCodeSequence = [
            CodedConcept(
                concept_name.value,
                concept_name.scheme_designator,
                concept_name.meaning,
                concept_name.scheme_version
            )
        ]

    if content_creator_name is not None:
        check_person_name(content_creator_name)
    dataset.ContentCreatorName = content_creator_name

    if content_creator_identification is not None:
        if not isinstance(
            content_creator_identification,
            ContentCreatorIdentificationCodeSequence
        ):
            raise TypeError(
                'Argument "content_creator_identification" must be of type '
                'ContentCreatorIdentificationCodeSequence.'
            )
        dataset.ContentCreatorIdentificationCodeSequence = (
            content_creator_identification
        )


def _add_presentation_state_relationship_attributes(
    dataset: Dataset,
    referenced_images: Sequence[Dataset]
) -> None:
    """Add attributes of module Presentation State Relationship.

    Also perform checks that the referenced images are suitable.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Dataset to which attributes should be added
    referenced_images: Sequence[pydicom.Dataset]
        Images that should be referenced

    """
    # Assert referenced images are from the same series and have the same size
    ref_im = referenced_images[0]
    ref_im_items_mapping = defaultdict(list)
    for im in referenced_images:
        if im.Rows != ref_im.Rows or im.Columns != ref_im.Columns:
            raise ValueError(
                'All referenced images must have the same dimensions.'
            )
        item = Dataset()
        item.ReferencedSOPClassUID = im.SOPClassUID
        item.ReferencedSOPInstanceUID = im.SOPInstanceUID
        ref_im_items_mapping[im.SeriesInstanceUID].append(item)

    dataset.ReferencedSeriesSequence = []
    for series_instance_uid, ref_images in ref_im_items_mapping.items():
        item = Dataset()
        item.SeriesInstanceUID = series_instance_uid
        item.ReferencedImageSequence = ref_images
        dataset.ReferencedSeriesSequence.append(item)


def _add_graphic_group_annotation_layer_attributes(
    dataset: Dataset,
    referenced_images: Sequence[Dataset],
    graphic_groups: Sequence[GraphicGroup] | None = None,
    graphic_annotations: Sequence[GraphicAnnotation] | None = None,
    graphic_layers: Sequence[GraphicLayer] | None = None
) -> None:
    """Add attributes of modules Graphic Group/Annotation/Layer.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Dataset to which attributes should be added
    referenced_images: Sequence[pydicom.Dataset]
        Images that should be referenced
    graphic_groups: Union[Sequence[highdicom.pr.GraphicGroup], None], optional
        Description of graphic groups used in this presentation state.
    graphic_annotations: Union[Sequence[highdicom.pr.GraphicAnnotation], None], optional
        Graphic annotations to include in this presentation state.
    graphic_layers: Union[Sequence[highdicom.pr.GraphicLayer], None], optional
        Graphic layers to include in this presentation state. All graphic
        layers referenced in "graphic_annotations" must be included.

    """  # noqa: E501
    # Graphic Group
    group_ids = []
    if graphic_groups is not None:
        for grp in graphic_groups:
            if not isinstance(grp, GraphicGroup):
                raise TypeError(
                    'Items of "graphic_groups" must be of type '
                    'highdicom.pr.GraphicGroup.'
                )
            group_ids.append(grp.graphic_group_id)
        described_groups_ids = set(group_ids)
        if len(described_groups_ids) != len(group_ids):
            raise ValueError(
                'Each item in "graphic_groups" must have a unique graphic '
                'group ID.'
            )
        dataset.GraphicGroupSequence = graphic_groups
    else:
        described_groups_ids = set()

    # Graphic Annotation and Graphic Layer
    ref_images_lut = {
        (ds.SOPClassUID, ds.SOPInstanceUID): ds
        for ds in referenced_images
    }
    if graphic_layers is not None:
        labels = [layer.GraphicLayer for layer in graphic_layers]
        if len(labels) != len(set(labels)):
            raise ValueError(
                'Labels of graphic layers must be unique.'
            )
        labels_unique = set(labels)
        dataset.GraphicLayerSequence = graphic_layers
    else:
        labels_unique = set()

    if graphic_annotations is not None:
        for i, ann in enumerate(graphic_annotations):
            if not isinstance(ann, GraphicAnnotation):
                raise TypeError(
                    f'Item #{i} of "graphic_annotations" must be of type '
                    'highdicom.pr.GraphicAnnotation.'
                )
            if ann.GraphicLayer not in labels_unique:
                raise ValueError(
                    f'Graphic layer with name "{ann.GraphicLayer}" is '
                    f'referenced in item #{i} of "graphic_annotations", '
                    'but not included "graphic_layers".'
                )

            if 'ReferencedImageSequence' in ann:
                for item in ann.ReferencedImageSequence:
                    uids = (
                        item.ReferencedSOPClassUID,
                        item.ReferencedSOPInstanceUID
                    )
                    if uids not in ref_images_lut:
                        raise ValueError(
                            f'Instance with SOP Instance UID {uids[1]} and '
                            f'SOP Class UID {uids[0]} is referenced in item '
                            f'#{i} of "graphic_annotations", but not '
                            'included in "referenced_images".'
                        )
            else:
                # If ReferencedImageSequence is not present in the Graphic
                # Annotation, it applies to all images in the PR. In this case,
                # the consistency checks will not have been run when the
                # Graphic Annotation was created, and so they should be run now
                ann._check_referenced_images(referenced_images)

            for obj in getattr(ann, 'GraphicObjectSequence', []):
                grp_id = obj.graphic_group_id
                if grp_id is not None and grp_id not in described_groups_ids:
                    raise ValueError(
                        'Found graphic object with graphic group '
                        f'ID "{grp_id}", but no such group is '
                        'described in the "graphic_groups" '
                        'argument.'
                    )
            for obj in getattr(ann, 'TextObjectSequence', []):
                grp_id = obj.graphic_group_id
                if grp_id is not None and grp_id not in described_groups_ids:
                    raise ValueError(
                        'Found text object with graphic group ID '
                        f'"{grp_id}", but no such group is '
                        'described in the "graphic_groups" '
                        'argument.'
                    )
        dataset.GraphicAnnotationSequence = graphic_annotations


def _add_displayed_area_attributes(
    dataset: Dataset,
    referenced_images: Sequence[Dataset],
) -> None:
    """Add attributes of module Displayed Area.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Dataset to which attributes should be added
    referenced_images: Sequence[pydicom.Dataset]
        Images that should be referenced

    """
    # This implements the simplest case - the entire area is selected for
    # display and the selection applies to all referenced images.
    # We may want to generalize this later.
    ref_im = referenced_images[0]
    display_area_item = Dataset()
    display_area_item.PixelOriginInterpretation = 'VOLUME'
    display_area_item.DisplayedAreaTopLeftHandCorner = [1, 1]
    if is_tiled_image(ref_im):
        # In case the images form a multi-resolution pyramid, select the image
        # at lowest resolution (top of the pyramid).
        sorted_images = sorted(
            referenced_images,
            key=lambda im: im.TotalPixelMatrixRows * im.TotalPixelMatrixColumns
        )
        low_res_im = sorted_images[0]
        display_area_item.ReferencedImageSequence = ReferencedImageSequence(
            referenced_images=[low_res_im],
        )
        display_area_item.DisplayedAreaBottomRightHandCorner = [
            low_res_im.TotalPixelMatrixColumns,
            low_res_im.TotalPixelMatrixRows,
        ]
    else:
        display_area_item.DisplayedAreaBottomRightHandCorner = [
            ref_im.Columns,
            ref_im.Rows,
        ]
    display_area_item.PresentationSizeMode = 'SCALE TO FIT'
    display_area_item.PresentationPixelAspectRatio = [1, 1]
    dataset.DisplayedAreaSelectionSequence = [display_area_item]


def _add_modality_lut_attributes(
    dataset: Dataset,
    modality_lut_transformation: ModalityLUTTransformation,
) -> None:
    """Add attributes of module Modality LUT.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Dataset to which attributes should be added
    modality_lut_transformation: highdicom.ModalityLUTTransformation
        Description of the Modality LUT Transformation for transforming modality
        dependent into modality independent pixel values

    """
    if not isinstance(modality_lut_transformation, ModalityLUTTransformation):
        raise ValueError(
            'Argument "modality_lut_transformation" must have type '
            'ModalityLUTTransformation.'
        )
    for element in modality_lut_transformation:
        dataset[element.tag] = element


def _get_modality_lut_transformation(
    referenced_images: Sequence[Dataset]
) -> ModalityLUTTransformation | None:
    """Get Modality LUT Transformation from the referenced images.

    Parameters
    ----------
    referenced_images: Sequence[pydicom.Dataset]
        The referenced images from which the attributes should be copied.

    Returns
    -------
    Union[highdicom.ModalityLUTTransformation, None]
        Description of the Modality LUT Transformation for transforming modality
        dependent into modality independent pixel values. None if no such
        attributes are found in the referenced images.

    Raises
    ------
    ValueError
        In case the presence or value of the RescaleSlope, RescaleIntercept,
        or RescaleType attributes are inconsistent between referenced images.

    """
    # Multframe images
    if any(is_multiframe_image(im) for im in referenced_images):
        im = referenced_images[0]
        if len(referenced_images) > 1 and not is_tiled_image(im):
            raise ValueError(
                "Attributes of Modality LUT module are not available when "
                "multiple images are passed and any of them are multiframe."
            )

        # Check only the Shared Groups, as PRs require all frames to have
        # the same Modality LUT
        slope = None
        intercept = None
        rescale_type = None
        shared_grps = im.SharedFunctionalGroupsSequence[0]
        if hasattr(shared_grps, 'PixelValueTransformationSequence'):
            trans_seq = shared_grps.PixelValueTransformationSequence[0]
            if hasattr(trans_seq, 'RescaleSlope'):
                slope = trans_seq.RescaleSlope
            if hasattr(trans_seq, 'RescaleIntercept'):
                intercept = trans_seq.RescaleIntercept
            if hasattr(trans_seq, 'RescaleType'):
                rescale_type = trans_seq.RescaleType

        # Modality LUT data in the Per Frame Functional Groups will not
        # be copied, but we should check for it rather than silently
        # failing to copy it
        if hasattr(im, 'PerFrameFunctionalGroupsSequence'):
            perframe_grps = im.PerFrameFunctionalGroupsSequence
            if any(
                hasattr(frm_grps, 'PixelValueTransformationSequence')
                for frm_grps in perframe_grps
            ):
                raise ValueError(
                    'This multiframe image contains modality LUT '
                    'table data in the Per-Frame Functional Groups '
                    'Sequence. This is not compatible with the '
                    'Modality LUT module.'
                )

    else:
        have_slopes = [
            hasattr(ds, 'RescaleSlope') for ds in referenced_images
        ]
        have_intercepts = [
            hasattr(ds, 'RescaleIntercept') for ds in referenced_images
        ]
        have_type = [
            hasattr(ds, 'RescaleType') for ds in referenced_images
        ]

        if any(have_slopes) and not all(have_slopes):
            raise ValueError(
                'Error while copying Modality LUT attributes: presence of '
                '"RescaleSlope" is inconsistent among referenced images.'
            )
        if any(have_intercepts) and not all(have_intercepts):
            raise ValueError(
                'Error while copying Modality LUT attributes: presence of '
                '"RescaleIntercept" is inconsistent among referenced '
                'images.'
            )
        if any(have_type) and not all(have_type):
            raise ValueError(
                'Error while copying Modality LUT attributes: presence of '
                '"RescaleType" is inconsistent among referenced images.'
            )

        if all(have_intercepts) != all(have_slopes):
            raise ValueError(
                'Error while copying Modality LUT attributes: datasets '
                'should have both "RescaleIntercept" and "RescaleSlope", '
                'or neither.'
            )

        if all(have_intercepts):
            if any(
                ds.RescaleSlope != referenced_images[0].RescaleSlope
                for ds in referenced_images
            ):
                raise ValueError(
                    'Error while copying Modality LUT attributes: values '
                    'of "RescaleSlope" are inconsistent among referenced '
                    'images.'
                )
            if any(
                ds.RescaleIntercept != referenced_images[0].RescaleIntercept
                for ds in referenced_images
            ):
                raise ValueError(
                    'Error while copying Modality LUT attributes: values '
                    'of "RescaleIntercept" are inconsistent among '
                    'referenced images.'
                )
            slope = referenced_images[0].RescaleSlope
            intercept = referenced_images[0].RescaleIntercept
        else:
            slope = None
            intercept = None

        if all(have_type):
            if any(
                ds.RescaleType != referenced_images[0].RescaleType
                for ds in referenced_images
            ):
                raise ValueError(
                    'Error while copying Modality LUT attributes: values '
                    'of "RescaleType" are inconsistent among referenced '
                    'images.'
                )
            rescale_type = referenced_images[0].RescaleType
        else:
            if intercept is None:
                rescale_type = None
            else:
                rescale_type = RescaleTypeValues.US.value

    if intercept is None:
        return None

    return ModalityLUTTransformation(
        rescale_intercept=intercept,
        rescale_slope=slope,
        rescale_type=rescale_type
    )


def _add_softcopy_voi_lut_attributes(
    dataset: Dataset,
    referenced_images: Sequence[Dataset],
    voi_lut_transformations: Sequence[SoftcopyVOILUTTransformation]
) -> None:
    """Add attributes of module Softcopy VOI LUT.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Dataset to which attributes should be added
    referenced_images: Sequence[pydicom.Dataset]
        Images that should be referenced
    voi_lut_transformations: Sequence[highdicom.pr.SoftcopyVOILUTTransformation]
        Description of the VOI LUT Transformation for transforming modality
        pixel values into pixel values that are of interest to a user or an
        application

    """  # noqa: E501
    if len(voi_lut_transformations) == 0:
        raise ValueError(
            'Argument "voi_lut_transformations" must not be empty.'
        )
    for i, v in enumerate(voi_lut_transformations):
        if not isinstance(v, SoftcopyVOILUTTransformation):
            raise TypeError(
                f'Item #{i} of "voi_lut_transformations" must have '
                'highdicom.pr.SoftcopyVOILUTTransformation.'
            )

    if len(voi_lut_transformations) > 1:
        if not all(
            hasattr(v, 'ReferencedImageSequence')
            for v in voi_lut_transformations
        ):
            raise ValueError(
                'If multiple items of argument '
                '"voi_lut_transformations" are passed, '
                'each must reference the images that it applies to.'
            )

    ref_images_lut = {
        (ds.SOPClassUID, ds.SOPInstanceUID): ds
        for ds in referenced_images
    }
    prev_ref_frames = defaultdict(list)
    prev_ref_segs = defaultdict(list)
    for transformation in voi_lut_transformations:
        # If the softcopy VOI LUT references specific images,
        # check that the references are valid
        if hasattr(transformation, 'ReferencedImageSequence'):
            for item in transformation.ReferencedImageSequence:
                uids = (
                    item.ReferencedSOPClassUID,
                    item.ReferencedSOPInstanceUID
                )
                if uids not in ref_images_lut:
                    raise ValueError(
                        f'Instance with SOP Instance UID {uids[1]} and '
                        f'SOP Class UID {uids[0]} is referenced in '
                        'items of "voi_lut_transformations", but not '
                        'included in "referenced_images".'
                    )
                ref_im = ref_images_lut[uids]
                is_multiframe = is_multiframe_image(ref_im)
                if uids in prev_ref_frames and not is_multiframe:
                    raise ValueError(
                        f'Instance with SOP Instance UID {uids[1]} '
                        'is referenced in more than one item of the '
                        '"softcopy_voi_luts".'
                    )
                nframes = getattr(ref_im, 'NumberOfFrames', 1)
                if hasattr(item, 'ReferencedFrameNumber'):
                    ref_frames = item.ReferencedFrameNumber
                    if not isinstance(ref_frames, MultiValue):
                        ref_frames = [ref_frames]
                else:
                    if hasattr(item, 'ReferencedSegmentNumber'):
                        # Do not check frames if segments are specified
                        ref_frames = []
                    else:
                        # If ReferencedFrameNumber is not present, the
                        # reference refers to all frames
                        ref_frames = list(range(1, nframes + 1))

                for f in ref_frames:
                    if f in prev_ref_frames[uids]:
                        raise ValueError(
                            f'Frame {f} in image with SOP Instance '
                            f'UID {uids[1]} is referenced in more '
                            'than one item of the '
                            '"softcopy_voi_luts".'
                        )
                    prev_ref_frames[uids].append(f)

                if hasattr(item, 'ReferencedSegmentNumber'):
                    ref_segs = item.ReferencedSegmentNumber
                    if not isinstance(ref_segs, MultiValue):
                        ref_segs = [ref_segs]

                if hasattr(ref_im, 'SegmentSequence'):
                    nsegments = len(ref_im.SegmentSequence)
                    if not hasattr(item, 'ReferencedSegmentNumber'):
                        ref_segs = list(range(1, nsegments))
                    for s in ref_segs:
                        if s in prev_ref_segs[uids]:
                            raise ValueError(
                                f'Segment {s} in image with SOP '
                                f'Instance  UID {uids[1]} is '
                                'referenced in more than one item of '
                                'the "softcopy_voi_luts".'
                            )
                        prev_ref_segs[uids].append(s)

    dataset.SoftcopyVOILUTSequence = voi_lut_transformations


def _get_voi_lut_transformations(
    referenced_images: Sequence[Dataset]
) -> Sequence[SoftcopyVOILUTTransformation]:
    """Get Softcopy VOI LUT Transformation from referenced images.

    Any Window Center, Window Width, Window Explanation, VOI LUT Function,
    or VOI LUT Sequence attributes the referenced images are copied to the
    new sequence.  Missing values will cause no errors, and
    will result in the relevant (optional) attributes being omitted from
    the presentation state object.  Inconsistent values between
    referenced images will result in multiple different items of the
    Softcopy VOI LUT Sequence in the presentation state object.

    Parameters
    ----------
    referenced_images: Sequence[pydicom.Dataset]
        The referenced images from which the attributes should be copied.

    Returns
    -------
    Sequence[highdicom.SoftcopyVOILUTTransformation]
        Dataset containing attributes of module Softcopy VOI LUT

    """
    transformations = []
    if any(is_multiframe_image(im) for im in referenced_images):
        if len(referenced_images) > 1:
            raise ValueError(
                "If multiple images are passed and any of them are multiframe, "
                "a 'softcopy_voi_lut_transformation' must be explicitly "
                "provided."
            )

        im = referenced_images[0]
        shared_grps = im.SharedFunctionalGroupsSequence[0]
        perframe_grps = im.PerFrameFunctionalGroupsSequence
        if hasattr(shared_grps, 'FrameVOILUTSequence'):
            # Simple case where VOI information is in the Shared functional
            # groups and therefore are consistent between frames
            voi_seq = shared_grps.FrameVOILUTSequence[0]

            softcopy_voi_lut_transformation = SoftcopyVOILUTTransformation(
                window_center=voi_seq.WindowCenter,
                window_width=voi_seq.WindowWidth,
                window_explanation=getattr(
                    voi_seq,
                    'WindowCenterWidthExplanation',
                    None
                ),
                voi_lut_function=getattr(voi_seq, 'VOILUTFunction', None),
            )
            transformations.append(softcopy_voi_lut_transformation)

        else:
            # Check the per-frame functional groups, which may be
            # inconsistent between frames and require multiple entries
            # in the GSPS SoftcopyVOILUTSequence
            by_window = defaultdict(list)
            for frame_number, frm_grp in enumerate(perframe_grps, 1):
                if hasattr(frm_grp, 'FrameVOILUTSequence'):
                    voi_seq = frm_grp.FrameVOILUTSequence[0]

                    # Create unique ID for this VOI lookup as a tuple
                    # of the contents
                    width = voi_seq.WindowWidth
                    center = voi_seq.WindowCenter
                    exp = getattr(
                        voi_seq,
                        'WindowCenterWidthExplanation',
                        None
                    )

                    # MultiValues are not hashable so make into tuples
                    if isinstance(width, MultiValue):
                        width = tuple(width)
                    if isinstance(center, MultiValue):
                        center = tuple(center)
                    if isinstance(exp, MultiValue):
                        exp = tuple(exp)

                    by_window[(
                        width,
                        center,
                        exp,
                        getattr(voi_seq, 'VOILUTFunction', None),
                    )].append(frame_number)

            for (width, center, exp, func), frame_list in by_window.items():
                if len(frame_list) == im.NumberOfFrames:
                    # All frames included, no need to include the
                    # referenced frames explicitly
                    refs_to_include = None
                else:
                    # Include specific references
                    refs_to_include = ReferencedImageSequence(
                        referenced_images=referenced_images,
                        referenced_frame_number=frame_list,
                    )

                transformations.append(
                    SoftcopyVOILUTTransformation(
                        window_center=center,
                        window_width=width,
                        window_explanation=exp,
                        voi_lut_function=func,
                        referenced_images=refs_to_include
                    )
                )

    else:  # single frame
        by_window = defaultdict(list)
        by_lut = defaultdict(list)
        for ref_im in referenced_images:
            has_width = hasattr(ref_im, 'WindowWidth')
            has_center = hasattr(ref_im, 'WindowCenter')
            has_lut = hasattr(ref_im, 'VOILUTSequence')

            if has_width != has_center:
                raise ValueError(
                    'Error while copying VOI LUT attributes: found dataset '
                    'with mismatched WindowWidth and WindowCenter '
                    'attributes.'
                )

            if has_width and has_lut:
                raise ValueError(
                    'Error while copying VOI LUT attributes: found dataset '
                    'with both window width/center and VOI LUT Sequence '
                    'attributes.'
                )

            if has_width:
                width = ref_im.WindowWidth
                center = ref_im.WindowCenter
                exp = getattr(ref_im, 'WindowCenterWidthExplanation', None)
                # MultiValues are not hashable so make into tuples
                if isinstance(width, MultiValue):
                    width = tuple(width)
                if isinstance(center, MultiValue):
                    center = tuple(center)
                if isinstance(exp, MultiValue):
                    exp = tuple(exp)
                by_window[(
                    width,
                    center,
                    exp,
                    getattr(ref_im, 'VOILUTFunction', None),
                )].append(ref_im)
            elif has_lut:
                # Create a unique identifier for this list of LUTs
                lut_id = (
                    (
                        voi_lut.LUTDescriptor[1],
                        voi_lut.LUTDescriptor[2],
                        getattr(voi_lut, 'LUTExplanation', None),
                        voi_lut.LUTData
                    )
                    for voi_lut in ref_im.VOILUTSequence
                )
                by_lut[lut_id].append(ref_im)

        for (width, center, exp, func), im_list in by_window.items():
            if len(im_list) == len(referenced_images):
                # All datasets included, no need to include the referenced
                # images explicitly
                refs_to_include = None
            else:
                # Include specific references
                refs_to_include = ReferencedImageSequence(im_list)

            transformations.append(
                SoftcopyVOILUTTransformation(
                    window_center=center,
                    window_width=width,
                    window_explanation=exp,
                    voi_lut_function=func,
                    referenced_images=refs_to_include
                )
            )

        for lut_id, im_list in by_lut.items():
            if len(im_list) == len(referenced_images):
                # All datasets included, no need to include the referenced
                # images explicitly
                refs_to_include = None
            else:
                # Include specific references
                refs_to_include = ReferencedImageSequence(im_list)

            luts = [
                VOILUT(
                    first_mapped_value=fmv,
                    lut_data=np.frombuffer(
                        data,
                        np.uint8 if ba == 8 else np.uint16
                    ),
                    lut_explanation=exp
                )
                for (fmv, ba, exp, data) in lut_id
            ]
            transformations.append(
                SoftcopyVOILUTTransformation(
                    referenced_images=refs_to_include,
                    voi_luts=luts
                )
            )

    return transformations


def _get_icc_profile(referenced_images: Sequence[Dataset]) -> bytes:
    """Get ICC Profile from a referenced image.

    Parameters
    ----------
    referenced_images: Sequence[pydicom.Dataset]
        Image datasets from which to extract an ICC profile

    Returns
    -------
    bytes
        ICC Profile

    Raises
    ------
    ValueError:
        When no ICC profile is found in any of the referenced images or if
        more than one unique profile is found.

    """
    icc_profiles = []
    for im in referenced_images:
        if hasattr(im, 'ICCProfile'):
            icc_profiles.append(im.ICCProfile)
        elif hasattr(im, 'OpticalPathSequence'):
            if len(im.OpticalPathSequence) > 1:
                raise ValueError(
                    'Cannot extract ICC Profile from referenced image. '
                    'Color image is expected to contain only a single optical '
                    'path.'
                )
            icc_profiles.append(im.OpticalPathSequence[0].ICCProfile)

    if len(icc_profiles) == 0:
        raise ValueError(
            'Could not find an ICC Profile in any of the referenced images.'
        )
    if len(set(icc_profiles)) > 1:
        raise ValueError(
            'Found more than one ICC Profile in referenced images.'
        )

    return icc_profiles[0]


def _add_softcopy_presentation_lut_attributes(
    dataset: Dataset,
    presentation_lut_transformation: PresentationLUTTransformation,
) -> None:
    """Add attributes of module Softcopy Presentation LUT.

    Parameters
    ----------
    dataset: pydicom.Dataset
        Dataset to which attributes should be added
    presentation_lut_transformation: highdicom.PresentationLUTTransformation
        Description of the Modality LUT Transformation for transforming modality
        dependent into modality independent pixel values

    """
    if not isinstance(
        presentation_lut_transformation,
        PresentationLUTTransformation
    ):
        raise ValueError(
            'Argument "presenation_lut_transformation" must have type '
            'PresentationLUTTransformation.'
        )
    for element in presentation_lut_transformation:
        dataset[element.tag] = element


class AdvancedBlending(Dataset):

    """Class for an item of the Advanced Blending Sequence."""

    def __init__(
        self,
        referenced_images: Sequence[Dataset],
        blending_input_number: int,
        modality_lut_transformation: None | (
            ModalityLUTTransformation
        ) = None,
        voi_lut_transformations: None | (
            Sequence[SoftcopyVOILUTTransformation]
        ) = None,
        palette_color_lut_transformation: None | (
            PaletteColorLUTTransformation
        ) = None,
    ) -> None:
        """

        Parameters
        ----------
        referenced_images: Sequence[pydicom.Dataset]
            Images that should be referenced
        blending_input_number: int
            Relative one-based index of the item for input into the blending
            operation
        modality_lut_transformation: Union[highdicom.ModalityLUTTransformation, None], optional
            Description of the Modality LUT Transformation for transforming modality
            dependent into modality independent pixel values
        voi_lut_transformations: Union[Sequence[highdicom.pr.SoftcopyVOILUTTransformation], None], optional
            Description of the VOI LUT Transformation for transforming
            modality pixel values into pixel values that are of interest to a
            user or an application
        palette_color_lut_transformation: Union[highdicom.PaletteColorLUTTransformation, None], optional
            Description of the Palette Color LUT Transformation for transforming
            grayscale into RGB color pixel values

        """  # noqa: E501
        super().__init__()
        ref_im = referenced_images[0]
        if ref_im.SamplesPerPixel == 1:
            if palette_color_lut_transformation is None:
                raise ValueError(
                    'For advanced blending presentation, if referenced images '
                    'are grayscale a palette color lookup table must be '
                    'provided to pseudo-color the image prior to blending.'
                )
        for im in referenced_images:
            if im.SamplesPerPixel != ref_im.SamplesPerPixel:
                raise ValueError(
                    'For advanced blending presentation, all referenced '
                    'images of an advanced blending item must have the same '
                    'number of samples per pixel.'
                )
            if im.StudyInstanceUID != ref_im.StudyInstanceUID:
                raise ValueError(
                    'For advanced blending presentation, all referenced '
                    'images of an advanced blending item must be part of the '
                    'same study.'
                )
            if im.SeriesInstanceUID != ref_im.SeriesInstanceUID:
                raise ValueError(
                    'For advanced blending presentation, all referenced '
                    'images of an advanced blending item must be part of the '
                    'same series.'
                )

        self.BlendingInputNumber = blending_input_number

        ref_im = referenced_images[0]
        ref_series_uid = ref_im.SeriesInstanceUID
        ref_im_seq = []
        for im in referenced_images:
            series_uid = im.SeriesInstanceUID
            if series_uid != ref_series_uid:
                raise ValueError(
                    'All referenced images must belong to the same series.'
                )
            if not is_tiled_image(im):
                if im.Rows != ref_im.Rows or im.Columns != ref_im.Columns:
                    raise ValueError(
                        'All referenced images must have the same dimensions.'
                    )
            ref_im_item = Dataset()
            ref_im_item.ReferencedSOPClassUID = im.SOPClassUID
            ref_im_item.ReferencedSOPInstanceUID = im.SOPInstanceUID
            ref_im_seq.append(ref_im_item)
        self.ReferencedImageSequence = ref_im_seq
        self.StudyInstanceUID = ref_im.StudyInstanceUID
        self.SeriesInstanceUID = ref_im.SeriesInstanceUID

        if modality_lut_transformation is not None:
            _add_modality_lut_attributes(
                self,
                modality_lut_transformation=modality_lut_transformation
            )
        else:
            modality_lut_transformation = _get_modality_lut_transformation(
                referenced_images
            )
            if modality_lut_transformation is None:
                logger.debug(
                    'no Modality LUT attributes found in referenced images'
                )
            else:
                logger.debug(
                    'use Modality LUT attributes from referenced images'
                )
                _add_modality_lut_attributes(
                    self,
                    modality_lut_transformation=modality_lut_transformation
                )

        # Softcopy VOI LUT
        if voi_lut_transformations is not None:
            if len(voi_lut_transformations) == 0:
                raise ValueError(
                    'Argument "voi_lut_transformations" must not be '
                    'empty.'
                )
            for v in voi_lut_transformations:
                if not isinstance(v, SoftcopyVOILUTTransformation):
                    raise TypeError(
                        'Items of argument "voi_lut_transformations" '
                        'must be of type SoftcopyVOILUTTransformation.'
                    )

            if len(voi_lut_transformations) > 1:
                if not all(
                    hasattr(v, 'ReferencedImageSequence')
                    for v in voi_lut_transformations
                ):
                    raise ValueError(
                        'If argument "voi_lut_transformations" '
                        'contains multiple items, each item must reference the '
                        'images that it applies to.'
                    )
            _add_softcopy_voi_lut_attributes(
                self,
                referenced_images=referenced_images,
                voi_lut_transformations=voi_lut_transformations
            )
        else:
            voi_lut_transformations = _get_voi_lut_transformations(
                referenced_images
            )
            if len(voi_lut_transformations) > 0:
                logger.debug('use VOI LUT attributes from referenced images')
                _add_softcopy_voi_lut_attributes(
                    self,
                    referenced_images=referenced_images,
                    voi_lut_transformations=voi_lut_transformations
                )
            else:
                logger.debug('no VOI LUT attributes found in referenced images')

        # Palette Color Lookup Table
        if palette_color_lut_transformation is not None:
            palette_color_lut_item = Dataset()
            if palette_color_lut_transformation.is_segmented:
                raise ValueError(
                    "palette_color_lut_transformation for presentation states "
                    "may not be segmented."
                )
            _add_palette_color_lookup_table_attributes(
                palette_color_lut_item,
                palette_color_lut_transformation
            )
            self.PaletteColorLookupTableSequence = [palette_color_lut_item]


class BlendingDisplayInput(Dataset):

    """Class for an item of the Blending Display Input Sequence attribute."""

    def __init__(
        self,
        blending_input_number: int
    ) -> None:
        """

        Parameters
        ----------
        blending_input_number: int
            One-based identification index number of the input series to which
            the blending information should be applied

        """
        super().__init__()
        self.BlendingInputNumber = blending_input_number


class BlendingDisplay(Dataset):

    """Class for an item of the Blending Display Sequence attribute."""

    def __init__(
        self,
        blending_mode: BlendingModeValues | str,
        blending_display_inputs: Sequence[BlendingDisplayInput],
        blending_input_number: int | None = None,
        relative_opacity: float | None = None,
    ) -> None:
        """

        Parameters
        ----------
        blending_mode: Union[str, highdicom.pr.BlendingModeValues]
            Method for weighting the different input images during the blending
            operation using alpha composition with premultiplication
        blending_display_inputs: Sequence[highdicom.pr.BlendingDisplayInput]
            Inputs for the blending operation. The order of items determines
            the order in which images will be blended.
        blending_input_number: Union[int, None], optional
            One-based identification index number of the result.  Required if
            the output of the blending operation should not be directly
            displayed but used as input for a subsequent blending operation.
        relative_opacity: Union[float, None], optional
            Relative opacity (alpha value) that should be premultiplied with
            pixel values of the foreground image. Pixel values of the background
            image will be premultilied with 1 - `relative_opacity`.
            Required if `blending_mode` is ``"FOREGROUND"``. Will be ignored
            otherwise.

        """
        super().__init__()
        blending_mode = BlendingModeValues(blending_mode)
        self.BlendingMode = blending_mode.value

        if not isinstance(blending_display_inputs, Sequence):
            raise TypeError(
                'Argument "blending_display_inputs" must be a sequence.'
            )

        if blending_mode == BlendingModeValues.FOREGROUND:
            if len(blending_display_inputs) != 2:
                raise ValueError(
                    'Argument "blending_display_inputs" must contain exactly '
                    'two items if blending mode is "FOREGROUND".'
                )
            if relative_opacity is None:
                raise TypeError(
                    'Argument "relative_opacity" is required if blending mode '
                    'is "FOREGROUND".'
                )
            self.RelativeOpacity = float(relative_opacity)
        elif blending_mode == BlendingModeValues.EQUAL:
            if len(blending_display_inputs) == 0:
                raise ValueError(
                    'Argument "blending_display_input" must contain one or '
                    'more items if blending mode is "EQUAL".'
                )
        for item in blending_display_inputs:
            if not isinstance(item, BlendingDisplayInput):
                raise TypeError(
                    'Items of argument "blending_display_input" must have '
                    'type BlendingDisplayInput.'
                )
        self.BlendingDisplayInputSequence = blending_display_inputs
