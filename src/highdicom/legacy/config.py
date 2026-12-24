"""Rules for harmonizing legacy attributes into enhanced attributes."""
from collections.abc import Callable, Sequence
from inspect import signature
import re
from typing import Any

from pydicom.datadict import keyword_for_tag, tag_for_keyword
from pydicom.tag import BaseTag


# Rule names: lowercase letters and digits, optionally separated by single
# hyphens
_RULE_NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class HarmonizationRule:

    """Rule for deriving the value of a standard attribute in a Legacy
    Converted Enhanced image from attributes of the legacy images.

    Rules may use standard and/or private attributes of the legacy images as
    their sources. Highdicom includes a default set of rules (see
    :func:`highdicom.legacy.get_default_harmonization_rules`), and users may
    disable these by name or provide additional rules when converting.

    """

    def __init__(
        self,
        name: str,
        destination_keyword: str,
        destination_sequence_keyword: str | None,
        source_tags: Sequence[BaseTag | str],
        private_creator_name: str | None = None,
        mapping: Callable[..., Any] | None = None,
        description: str | None = None,
    ) -> None:
        """

        Parameters
        ----------
        name: str
            Short, unique, human-readable name of the rule, consisting of
            lowercase letters, digits, and single hyphens (e.g.
            ``"philips-epi-factor"``). Names are used to disable rules and in
            log messages.
        destination_keyword: str
            DICOM keyword of the (standard) attribute that the result will be
            placed into.
        destination_sequence_keyword: str | None
            DICOM keyword of the (standard) functional group sequence that the
            resulting attribute will be placed into. If ``None``, the
            attribute is placed at the top level of the converted image. In
            this case, the result is only used if it is the same for all
            legacy images.
        source_tags: Sequence[pydicom.tag.BaseTag | str]
            List of tags for attributes that are required in the legacy images
            in order to determine the value for the destination attribute. Tags
            may be either standard (even group number) or private (odd group
            number), and the two types may be mixed. Standard attributes may
            alternatively be specified by keyword. If any tag is private,
            ``private_creator_name`` must be provided and must apply to all
            private tags in this list. The rule is only applied to a legacy
            image if all of these attributes are present and non-empty.
        private_creator_name: str | None, optional
            Name of the private creator of the source attributes, if any are
            private. May be omitted if all items of ``source_tags`` are
            standard.
        mapping: Callable[..., Any] | None, optional
            A callable that takes as positional arguments the values of the
            attributes defined in ``source_tags``, in the same order, and
            returns the output value for the destination attribute, or
            ``None`` if no value should be set. If this parameter is ``None``
            (the default), the ``source_tags`` list must contain a single
            item, and the value of that attribute is used as-is.
        description: str | None, optional
            Human-readable description of the rule.

        """  # noqa: E501
        if not _RULE_NAME_PATTERN.match(name):
            raise ValueError(
                f"Invalid rule name '{name}'. Names must consist of lowercase "
                "letters, digits, and single hyphens, and must not begin or "
                "end with a hyphen."
            )

        if tag_for_keyword(destination_keyword) is None:
            raise ValueError(
                f"{destination_keyword} is not a valid DICOM keyword."
            )
        if (
            destination_sequence_keyword is not None and
            tag_for_keyword(destination_sequence_keyword) is None
        ):
            raise ValueError(
                f"{destination_sequence_keyword} is not a valid DICOM keyword."
            )

        if len(source_tags) == 0:
            raise ValueError(
                "'source_tags' may not be empty."
            )

        tags: list[BaseTag] = []
        for t in source_tags:
            if isinstance(t, str):
                tag = tag_for_keyword(t)
                if tag is None:
                    raise ValueError(f"{t} is not a valid DICOM keyword.")
                tags.append(BaseTag(tag))
            elif isinstance(t, BaseTag):
                tags.append(t)
            else:
                raise TypeError(
                    "Items of 'source_tags' must be of type pydicom.BaseTag "
                    "or str."
                )

        # Mask the variable position bits of private tags
        tags = [
            BaseTag(t & 0xFFFF_00FF) if t.is_private else t
            for t in tags
        ]

        for t in tags:
            if not t.is_private and keyword_for_tag(t) == "":
                raise ValueError(f"Unrecognized standard tag: {t}")

        if (
            private_creator_name is None and
            any(t.is_private for t in tags)
        ):
            raise TypeError(
                "'private_creator_name' must be specified because one or more "
                "tags are private."
            )

        if mapping is None:
            if len(tags) != 1:
                raise TypeError(
                    "'mapping' must be provided when multiple source tags are "
                    "specified."
                )
        else:
            if not callable(mapping):
                raise TypeError(
                    "'mapping' must be a callable object"
                )

            if len(signature(mapping).parameters) != len(tags):
                raise TypeError(
                    "Number of parameters taken by 'mapping' must match number "
                    "of items in 'source_tags'"
                )

        self.name = name
        self.destination_keyword = destination_keyword
        self.destination_sequence_keyword = destination_sequence_keyword
        self.source_tags = tags
        self.private_creator_name = private_creator_name
        self.mapping = mapping
        self.description = description

    def __repr__(self) -> str:
        if self.destination_sequence_keyword is None:
            destination = self.destination_keyword
        else:
            destination = (
                f"{self.destination_sequence_keyword} > "
                f"{self.destination_keyword}"
            )
        return f"HarmonizationRule('{self.name}' -> {destination})"


def get_default_harmonization_rules(modality: str) -> list[HarmonizationRule]:
    """Get the harmonization rules that highdicom applies by default.

    Parameters
    ----------
    modality: str
        Modality of the legacy images, as given in the Modality attribute:
        ``"MR"``, ``"CT"`` or ``"PT"``.

    Returns
    -------
    list[highdicom.legacy.HarmonizationRule]:
        Rules applied by default when converting legacy images of the given
        modality. These may be disabled by name using the
        ``disabled_harmonization_rules`` parameter of the conversion classes.

    """
    # Import here to avoid a circular import, since the vendor configurations
    # are defined using HarmonizationRule
    from highdicom.legacy._vendors_mr import MR_DEFAULT_CONFIG

    if modality == "MR":
        return list(MR_DEFAULT_CONFIG.harmonization_rules)
    if modality in ("CT", "PT"):
        return []
    raise ValueError(
        f"Unsupported modality '{modality}'. Must be 'MR', 'CT' or 'PT'."
    )


def _code_string_values(value: Any) -> set[str]:
    """Get the set of values of a (possibly multi-valued) CS attribute.

    Parameters
    ----------
    value: Any
        Value of the attribute, as returned by pydicom (either a single string
        or a sequence of strings).

    Returns
    -------
    set[str]:
        Set of (stripped, upper case) values of the attribute.

    """
    if value is None:
        return set()
    if isinstance(value, str):
        value = [value]
    return {str(v).strip().upper() for v in value if v}
