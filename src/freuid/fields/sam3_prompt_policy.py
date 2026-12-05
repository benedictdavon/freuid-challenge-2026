from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptConceptGroup:
    name: str
    display_name: str
    region_type: str
    aliases: tuple[str, ...]
    max_selected: int
    diagnostic_only: bool = False
    allow_near_full_aliases: tuple[str, ...] = ()


CONCEPT_GROUPS: tuple[PromptConceptGroup, ...] = (
    PromptConceptGroup(
        name="portrait_identity",
        display_name="portrait/photo identity",
        region_type="sam3_portrait_identity_box",
        aliases=("face", "portrait photo", "profile photo", "headshot", "ID photo", "passport photo"),
        max_selected=2,
    ),
    PromptConceptGroup(
        name="signature_handwritten",
        display_name="signature / handwritten region",
        region_type="sam3_signature_region_box",
        aliases=("signature", "handwritten signature", "signature line"),
        max_selected=2,
    ),
    PromptConceptGroup(
        name="text_header",
        display_name="text/header fields",
        region_type="sam3_text_header_box",
        aliases=("document title", "document header", "printed text", "text block"),
        max_selected=4,
    ),
    PromptConceptGroup(
        name="official_symbols",
        display_name="official symbols",
        region_type="sam3_official_symbol_box",
        aliases=("national flag", "coat of arms", "emblem", "official seal", "stamp", "logo", "crest"),
        max_selected=4,
    ),
    PromptConceptGroup(
        name="machine_readable_codes",
        display_name="machine-readable codes",
        region_type="sam3_machine_code_box",
        aliases=("barcode", "QR code", "PDF417 barcode", "machine readable code", "MRZ"),
        max_selected=2,
    ),
    PromptConceptGroup(
        name="security_background",
        display_name="security/background artifacts",
        region_type="sam3_security_background_box",
        aliases=("watermark", "hologram", "security pattern", "guilloche pattern", "document outline", "card border"),
        max_selected=2,
        diagnostic_only=True,
        allow_near_full_aliases=("document outline", "card border"),
    ),
)


PROMPT_TO_GROUP: dict[str, PromptConceptGroup] = {
    alias: group
    for group in CONCEPT_GROUPS
    for alias in group.aliases
}


PROMPTS: tuple[str, ...] = tuple(alias for group in CONCEPT_GROUPS for alias in group.aliases)


GROUP_CAPS: dict[str, int] = {group.name: group.max_selected for group in CONCEPT_GROUPS}


GROUP_REGION_TYPES: dict[str, str] = {group.name: group.region_type for group in CONCEPT_GROUPS}


FAST_PROMPTS: tuple[str, ...] = (
    "face",
    "headshot",
    "signature",
    "document title",
    "logo",
    "barcode",
    "QR code",
    "PDF417 barcode",
    "guilloche pattern",
)


FAST_PROMPT_TO_GROUP: dict[str, PromptConceptGroup] = {alias: PROMPT_TO_GROUP[alias] for alias in FAST_PROMPTS}


FAST_CONCEPT_GROUPS: tuple[PromptConceptGroup, ...] = tuple(
    group
    for group in CONCEPT_GROUPS
    if any(alias in FAST_PROMPT_TO_GROUP for alias in group.aliases)
)


FAST_GROUP_CAPS: dict[str, int] = {group.name: group.max_selected for group in FAST_CONCEPT_GROUPS}


def group_for_prompt(prompt: str) -> PromptConceptGroup:
    try:
        return PROMPT_TO_GROUP[prompt]
    except KeyError as exc:
        raise KeyError(f"Unknown SAM3 prompt alias: {prompt}") from exc


def fast_group_for_prompt(prompt: str) -> PromptConceptGroup:
    try:
        return FAST_PROMPT_TO_GROUP[prompt]
    except KeyError as exc:
        raise KeyError(f"Unknown fast SAM3 prompt alias: {prompt}") from exc


def is_near_full_allowed(prompt: str) -> bool:
    group = group_for_prompt(prompt)
    return prompt in group.allow_near_full_aliases
