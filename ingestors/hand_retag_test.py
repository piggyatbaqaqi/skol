"""Tests for ingestors/hand_retag.py (Trello oivFyAuC)."""
from __future__ import annotations

import pytest

from ingestors.hand_retag import (
    ILLUSTRATION_CITATION_OPENINGS,
    RULES,
    Retag,
    RetagRule,
    is_illustration_citation,
    retag_spans,
    unknown_labels,
)
from skol_classifier.label_set import load_label_set


# ---------------------------------------------------------------------
# The rule table
# ---------------------------------------------------------------------

def test_the_rules_and_their_targets() -> None:
    assert [(rule.name, rule.target) for rule in RULES] == [
        ('illustration-citations', 'Nomenclature'),
        ('legend-headings', 'Figure-caption'),
    ]


def test_rule_names_are_unique() -> None:
    names = [rule.name for rule in RULES]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize('rule', RULES, ids=lambda rule: rule.name)
def test_rules_use_hand_v2_labels(rule: RetagRule) -> None:
    """A typo in a new row can't put an unknown label in the files."""
    assert {rule.target, *rule.sources} <= set(load_label_set('hand-v2').tags)


# ---------------------------------------------------------------------
# is_illustration_citation
# ---------------------------------------------------------------------

@pytest.mark.parametrize('opening', ILLUSTRATION_CITATION_OPENINGS)
def test_every_opening_in_the_table(opening: str) -> None:
    assert is_illustration_citation(opening + ' Barla, pl. 14')


# Openings from the hand files (2026-12-20).
@pytest.mark.parametrize('text', [
    'Icon.: R. Heim, Fl. Iconogr. Champignons Congo 4 (1955) pl. 14',
    'Illustration: Ellis (1976: 281, fig. 213 B).',
    'Illustrations: Kauffman, Agar. Mich. 2, pl. 23; Cooke, pl. 883',
    'ILLUSTRATIONS: Rossman, et al. (1998: cover [Tulloss 6-16-95-0])',
    'Selected icons. Jamoni, Funghi Ambiente 47 (1988) between 16 and 17',
    # e9587501 line 4289, which the one-time fix missed.
    'Selected icons, Barla, pl. 14',
    '  Icon.: Fig. 2A (ascospore-ontogeny).',
    'Selected\nicons: Cetto, Funghi Vero 5: pl. 1721. 1987',
])
def test_citations(text: str) -> None:
    assert is_illustration_citation(text)


@pytest.mark.parametrize('text', [
    # A citation word elsewhere in the span is not where it opens.
    'Amanita nova Smith, sp. nov. Icon.: Fig. 1.',
    'Further illustrations: MATZER et al. (1994: 106, fig. 1A)',
    # Not the citation words.
    'Illustrated by the author.',
    'Illustrations of the type are lacking.',
    'Icones Fungorum Malayensium 3 (1990).',
    'Selected specimens examined: USA.',
    'Fig. 1. Spores.',
    '',
])
def test_not_citations(text: str) -> None:
    assert not is_illustration_citation(text)


# ---------------------------------------------------------------------
# retag_spans with the real rules
# ---------------------------------------------------------------------

ANN = ('[@Amanita nova Smith, sp. nov.#Nomenclature*]\n'
       '\n'
       '[@Icon.: R. Heim, Fl. Iconogr.\n'
       'Champignons Congo 4 (1955) pl. 14.#Bibliography*]\n'
       'text outside any span\n'
       '[@EXPLANATION OF FIGURES#Misc-exposition*]\n'
       '[@Fig. 1. Spores.#Figure-caption*]\n')

RETAGGED = ('[@Amanita nova Smith, sp. nov.#Nomenclature*]\n'
            '\n'
            '[@Icon.: R. Heim, Fl. Iconogr.\n'
            'Champignons Congo 4 (1955) pl. 14.#Nomenclature*]\n'
            'text outside any span\n'
            '[@EXPLANATION OF FIGURES#Figure-caption*]\n'
            '[@Fig. 1. Spores.#Figure-caption*]\n')


def test_every_rule_runs_by_default() -> None:
    assert retag_spans(ANN) == (RETAGGED, [
        Retag(line=3, rule='illustration-citations', old='Bibliography',
              new='Nomenclature',
              text='Icon.: R. Heim, Fl. Iconogr.\n'
                   'Champignons Congo 4 (1955) pl. 14.'),
        Retag(line=6, rule='legend-headings', old='Misc-exposition',
              new='Figure-caption', text='EXPLANATION OF FIGURES'),
    ])


def test_a_second_pass_finds_nothing() -> None:
    assert retag_spans(RETAGGED) == (RETAGGED, [])


# ---------------------------------------------------------------------
# retag_spans with made-up rules
# ---------------------------------------------------------------------

def _rule(name: str, start: str, target: str, *sources: str) -> RetagRule:
    return RetagRule(name=name, description='',
                     matches=lambda text: text.startswith(start),
                     target=target, sources=sources)


def test_only_the_given_rules_run() -> None:
    ann = '[@EXPLANATION OF FIGURES#Misc-exposition*]\n'
    assert retag_spans(ann, [_rule('a', 'Icon', 'Notes')]) == (ann, [])


def test_no_rules_change_nothing() -> None:
    assert retag_spans(ANN, []) == (ANN, [])


def test_sources_limit_what_a_rule_replaces() -> None:
    ann = '[@Key to species#Notes*]\n[@Key to species#Description*]\n'
    retagged, retags = retag_spans(ann, [_rule('k', 'Key', 'Key', 'Notes')])
    assert retagged == ('[@Key to species#Key*]\n'
                        '[@Key to species#Description*]\n')
    assert [retag.line for retag in retags] == [1]


def test_the_first_rule_that_applies_decides() -> None:
    """Also on a second pass: the first rule keeps the span it already
    retagged, although its target is not one of its sources."""
    rules = [_rule('first', 'Key', 'Key', 'Notes'),
             _rule('second', 'Key', 'Description')]
    retagged, retags = retag_spans('[@Key to species#Notes*]', rules)
    assert retagged == '[@Key to species#Key*]'
    assert [retag.rule for retag in retags] == ['first']
    assert retag_spans(retagged, rules) == (retagged, [])


def test_a_rule_whose_sources_exclude_the_label_is_passed_over() -> None:
    rules = [_rule('first', 'Key', 'Key', 'Notes'),
             _rule('second', 'Key', 'Description')]
    retagged, _ = retag_spans('[@Key to species#Bibliography*]', rules)
    assert retagged == '[@Key to species#Description*]'


def test_only_the_label_changes() -> None:
    """Whitespace, CRLF line ends and a "#" in the text are kept."""
    ann = '\r\n[@ Key # 2\r\n to species \r\n #Notes*]  \r\n'
    assert retag_spans(ann, [_rule('k', 'Key', 'Key')])[0] == (
        '\r\n[@ Key # 2\r\n to species \r\n #Key*]  \r\n')


# ---------------------------------------------------------------------
# unknown_labels
# ---------------------------------------------------------------------

pending = pytest.mark.xfail(raises=NotImplementedError, strict=True,
                            reason='unknown_labels is a skeleton')

TAGS = ('Key', 'Notes', 'Description')


@pending
def test_known_labels_are_not_reported() -> None:
    assert unknown_labels([_rule('a', 'Key', 'Key', 'Notes'),
                           _rule('b', 'Key', 'Description')], TAGS) == []


@pending
def test_unknown_targets_and_sources_are_reported() -> None:
    rules = [_rule('a', 'Key', 'Icones'),
             _rule('b', 'Key', 'Key', 'Notes', 'Remarks')]
    assert unknown_labels(rules, TAGS) == ['a: Icones', 'b: Remarks']


@pending
def test_labels_are_compared_exactly() -> None:
    """A label that differs only in case is another label."""
    assert unknown_labels([_rule('a', 'Key', 'key')], TAGS) == ['a: key']


@pending
def test_the_real_rules_have_no_unknown_labels() -> None:
    assert unknown_labels(RULES, load_label_set('hand-v2').tags) == []
