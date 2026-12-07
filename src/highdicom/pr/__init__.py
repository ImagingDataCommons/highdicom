"""Package for creation of Presentation State instances."""

from highdicom.pr.sop import (
    AdvancedBlendingPresentationState,
    ColorSoftcopyPresentationState,
    GrayscaleSoftcopyPresentationState,
    PseudoColorSoftcopyPresentationState,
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
from highdicom.pr.content import (
    AdvancedBlending,
    BlendingDisplay,
    BlendingDisplayInput,
    FillStyle,
    GraphicAnnotation,
    GraphicGroup,
    GraphicLayer,
    GraphicObject,
    LineStyle,
    SoftcopyVOILUTTransformation,
    TextObject,
    TextStyle,
)


SOP_CLASS_UIDS = {
    '1.2.840.10008.5.1.4.1.1.11.1',  # Grayscale Softcopy Presentation State
    '1.2.840.10008.5.1.4.1.1.11.2',  # Color Softcopy Presentation State
    '1.2.840.10008.5.1.4.1.1.11.3',  # Pseudo Color Softcopy Presentation State
    '1.2.840.10008.5.1.4.1.1.11.8',  # Advanced Blending Presentation State
}


__all__ = [
    'AdvancedBlending',
    'AdvancedBlendingPresentationState',
    'AnnotationUnitsValues',
    'BlendingDisplay',
    'BlendingDisplayInput',
    'BlendingModeValues',
    'ColorSoftcopyPresentationState',
    'FillModeValues',
    'FillStyle',
    'GraphicAnnotation',
    'GraphicGroup',
    'GraphicLayer',
    'GraphicObject',
    'GraphicTypeValues',
    'GrayscaleSoftcopyPresentationState',
    'HorizontalAlignmentValues',
    'LineDashingStyleValues',
    'LineStyle',
    'PseudoColorSoftcopyPresentationState',
    'ShadowStyleValues',
    'SoftcopyVOILUTTransformation',
    'TextJustificationValues',
    'TextObject',
    'TextStyle',
    'VerticalAlignmentValues',
]
