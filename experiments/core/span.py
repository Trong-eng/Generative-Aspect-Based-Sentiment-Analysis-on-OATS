"""Conservative target and opinion boundaries from OATS gold phrases."""

from __future__ import annotations

from collections.abc import Sequence
from unicodedata import category

from capstone.types import Quadruple


SPAN_FIELDS = ("target", "opinion")
SPAN_IGNORE = -100


def _fold_with_offsets(text: str) -> tuple[str, list[int]]:
    characters: list[str] = []
    raw_offsets: list[int] = []
    for index, character in enumerate(text):
        if character.isspace():
            if not characters or characters[-1] == " ":
                continue
            folded = " "
        else:
            folded = character.casefold()
        characters.extend(folded)
        raw_offsets.extend([index] * len(folded))
    return "".join(characters), raw_offsets


def _is_word_character(character: str) -> bool:
    return character.isalnum() or character == "_" or category(character).startswith("M")


def _source_matches(text: str, raw_offsets: list[int], phrase: str) -> list[tuple[int, int]]:
    matches = []
    search_from = 0
    while (start := text.find(phrase, search_from)) >= 0:
        end = start + len(phrase)
        search_from = start + 1
        if start > 0 and (
            raw_offsets[start - 1] == raw_offsets[start]
            or (_is_word_character(text[start - 1]) and _is_word_character(text[start]))
        ):
            continue
        if end < len(text) and (
            raw_offsets[end - 1] == raw_offsets[end]
            or (_is_word_character(text[end - 1]) and _is_word_character(text[end]))
        ):
            continue
        matches.append((raw_offsets[start], raw_offsets[end - 1] + 1))
    return matches


def span_targets(
    text: str,
    quads: Sequence[Quadruple],
    offset_mapping: Sequence[Sequence[int]],
) -> list[list[int]]:
    """Return target start/end and opinion start/end labels for each token.

    Offsets are half-open positions in the original sentence. Only unique
    whole-phrase matches with both boundaries visible in the tokenizer's
    offsets yield positive labels. Possible positions for ambiguous or partially
    aligned spans are ignored for their field, and missing phrases mask that
    field's unknown negatives. Definite positives survive these masks. Implicit
    gold phrases add no token boundaries, and the generation labels are separate.
    """
    content_offsets = {}
    for token, (start, end) in enumerate(offset_mapping):
        if not 0 <= start < end <= len(text):
            continue
        while start < end and text[start].isspace():
            start += 1
        while start < end and text[end - 1].isspace():
            end -= 1
        if start < end:
            content_offsets[token] = (start, end)

    labels = [[0 if token in content_offsets else SPAN_IGNORE] * 4 for token in range(len(offset_mapping))]
    folded_text, raw_offsets = _fold_with_offsets(text)
    for field_index, field in enumerate(SPAN_FIELDS):
        masked = set()
        positives = []
        phrases = {" ".join(getattr(quad, field).split()).casefold() for quad in quads}
        for phrase in phrases - {"", "null", "none"}:
            matches = _source_matches(folded_text, raw_offsets, phrase)
            if not matches:
                masked.update(content_offsets)
            for left, right in matches:
                covered = [
                    token for token, (start, end) in content_offsets.items()
                    if start < right and left < end
                ]
                if (
                    len(matches) == 1 and covered
                    and content_offsets[covered[0]][0] == left
                    and content_offsets[covered[-1]][1] == right
                ):
                    positives.append((covered[0], covered[-1]))
                else:
                    masked.update(covered)

        start_column = field_index * 2
        for token in masked:
            labels[token][start_column : start_column + 2] = [SPAN_IGNORE, SPAN_IGNORE]
        for first, last in positives:
            labels[first][start_column] = 1
            labels[last][start_column + 1] = 1
    return labels
