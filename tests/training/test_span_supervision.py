import re

from capstone.types import Quadruple
from experiments.core.span import span_targets


def test_labels_normalized_bounds_including_subwords_and_ignores_specials():
    text = "Straße\t  room was fantastic"
    quads = [Quadruple("strasse room", "room general", "fantastic", "positive")]
    offsets = [(0, 6), (6, 13), (14, 17), (17, 22), (22, 27), (0, 0), (0, 0)]

    assert span_targets(text, quads, offsets) == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [-100, -100, -100, -100],
        [-100, -100, -100, -100],
    ]


def test_duplicate_beyond_truncation_stays_ambiguous_and_keeps_certain_positive():
    text = "fine great fine"
    quads = [
        Quadruple("NULL", "room general", "fine", "positive"),
        Quadruple("NULL", "room general", "fine great", "positive"),
    ]

    assert span_targets(text, quads, [(0, 4), (5, 10), (0, 0)]) == [
        [0, 0, 1, -100],
        [0, 0, 0, 1],
        [-100, -100, -100, -100],
    ]


def test_unaligned_annotation_masks_overlap_without_masking_the_other_role():
    text = "excellent room."
    quads = [Quadruple("room", "room general", "excellent", "positive")]

    assert span_targets(text, quads, [(0, 9), (10, 15), (0, 0)]) == [
        [0, 0, 1, 1],
        [-100, -100, 0, 0],
        [-100, -100, -100, -100],
    ]


def test_subword_match_inside_a_different_word_is_not_supervision():
    text = "bedroom is nice"
    quads = [Quadruple("room", "room general", "nice", "positive")]

    assert span_targets(text, quads, [(0, 3), (3, 7), (8, 10), (11, 15)]) == [
        [-100, -100, 0, 0],
        [-100, -100, 0, 0],
        [-100, -100, 0, 0],
        [-100, -100, 1, 1],
    ]


def test_repeated_opinions_are_masked_while_unique_targets_survive():
    text = "Great location , great service ."
    quads = [
        Quadruple("location", "location general", "great", "positive"),
        Quadruple("service", "service general", "great", "positive"),
    ]
    offsets = [token.span() for token in re.finditer(r"\S+", text)]
    labels = span_targets(text, quads, offsets)

    assert labels[:5] == [
        [0, 0, -100, -100],
        [1, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, -100, -100],
        [1, 1, 0, 0],
    ]
