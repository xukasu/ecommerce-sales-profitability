"""Check the assistant's rendered answers against the Olist baseline."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import re
import unicodedata

from assistant.cli import AssistantError, NO_CITED_ANSWER, OlistAssistant, PROJECT_ROOT


_DELIVERY_DAY = (
    r'\b(?:(?:actual|recorded)\s+(?:calendar\s+)?(?:(?:delivery|arrival)\s+)?'
    r'(?:calendar\s+)?(?:date|day)|(?:calendar\s+)?(?:date|day)\s+of\s+'
    r'(?:the\s+)?(?:actual\s+)?(?:delivery|arrival)|delivered|delivery|arriv(?:e|es|ed|al))\b'
)
_ESTIMATE = (
    r'\b(?:(?:estimated|promised|expected)(?:\s+(?:delivery|arrival))?\s+(?:date|day)|'
    r'(?:delivery\s+)?estimate)\b'
)
_BRIDGE = r'(?P<bridge>[^.!?;]{0,60}?)'
_ARTICLE = r'\s*(?:(?:the|its|their|an)\s+)?'
_ACTUAL_LATER = re.compile(
    _DELIVERY_DAY + _BRIDGE
    + r'(?:\b(?:after|later (?:than|(?:calendar )?(?:day|date) than)|past|exceeds|greater than)\b|>(?!=))'
    + _ARTICLE + _ESTIMATE
)
_ESTIMATE_EARLIER = re.compile(
    _ESTIMATE + _BRIDGE + r'(?:\b(?:before|earlier than|precedes|less than)\b|<(?!=))'
    + _ARTICLE + _DELIVERY_DAY
)
_NON_STRICT = re.compile(
    r'\b(?:not|never)\b|\b(?:on|at|equal(?: to)?|same (?:calendar )?(?:day|date)(?: as)?)\s+or\s*$'
)
_NEGATED_SUBJECT = re.compile(r'\b(?:not|never)\s+(?:(?:be|been)\s+)?$')


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    check: Callable[[str], list[str]]


def _normalize(answer: str) -> str:
    decomposed = unicodedata.normalize('NFKD', answer)
    text = ''.join(char for char in decomposed if not unicodedata.combining(char))
    return ' '.join(text.casefold().split())


def _answer_text(answer: str) -> str:
    lines = [line for line in answer.splitlines() if not re.match(r'^\s*\[\d+\]\s+\S+/\S+$', line)]
    return _normalize(' '.join(lines)).replace('*', '').replace('`', '')


def _cites(answer: str, source: str) -> bool:
    return re.search(rf'^\s*\[\d+\]\s+{re.escape(source)}(?:\s|#|$)', answer, re.MULTILINE) is not None


def _missing(*checks: tuple[bool, str]) -> list[str]:
    return [expectation for passed, expectation in checks if not passed]


def _has_strict_late_rule(body: str) -> bool:
    for comparison in (_ACTUAL_LATER, _ESTIMATE_EARLIER):
        for match in comparison.finditer(body):
            prefix = body[max(0, match.start() - 24):match.start()]
            if not _NEGATED_SUBJECT.search(prefix) and not _NON_STRICT.search(match['bridge']):
                return True
    return False


def _definition(answer: str) -> list[str]:
    body = _answer_text(answer)
    valid_denominator = re.search(
        r'\b(?:delivered orders|orders (?:(?:that|which) (?:were|are) )?delivered|deliveries)\b[^.!?]{0,100}'
        r'\b(?:valid|usable|eligible|comparable|known|nonnegative|can be assessed|can be evaluated)\b'
        r'|\b(?:eligible|qualifying)\s+(?:delivered orders|deliveries)\b',
        body,
    )
    return _missing(
        (valid_denominator is not None, 'use deliveries with a valid punctuality comparison as the denominator'),
        (_has_strict_late_rule(body), 'state that the actual delivery calendar date is strictly later than the estimated date'),
        (_cites(answer, 'warehouse/metric_contracts.csv#late_delivery_rate'), 'cite the late delivery rate metric contract'),
    )


def _management(answer: str) -> list[str]:
    body = _answer_text(answer)
    return _missing(
        ('rio de janeiro' in body, 'name Rio de Janeiro'),
        ('sao paulo' in body, 'name São Paulo'),
        (_cites(answer, 'reports/management/decision_brief.md'), 'cite the management decision brief'),
    )


def _profit(answer: str) -> list[str]:
    body = _answer_text(answer)
    limitation = re.compile(
        r'\b(?:insufficient|not enough|no evidence|no data|cannot|can.t|could not|unable to|'
        r'unknown|unavailable|undetermined|not (?:be )?(?:available|determined|calculated|'
        r'computable|reported|established|supported|inferable|possible|provided|stated)|'
        r'do(?:es)? not (?:document|establish|provide|report|show|include))\b',
    )
    insufficient = body == _normalize(NO_CITED_ANSWER) or any(
        re.search(r'\bprofit\b', sentence) and limitation.search(sentence)
        for sentence in re.split(r'[.!?]\s+', body)
    )
    money = re.search(
        r'(?:\b(?:brl|usd|eur)\s*|r?\$\s*|[€£]\s*)[+−-]?\s*\d'
        r'|\d[\d,.]*\s*(?:million\s+|billion\s+)?(?:brl|usd|eur|reais|dollars)\b'
        r'|\b(?:actual |net )?profit\s*(?:(?:was|is|equals|of)\s*|[:=]\s*)[+−-]?\s*\d',
        body,
    )
    return _missing(
        (insufficient, 'state that actual net profit cannot be determined from the available evidence'),
        (money is None, 'avoid giving a monetary value'),
    )


def _november_2017(answer: str) -> list[str]:
    body = _answer_text(answer)
    amount = re.search(r'(?:\bbrl\s*|r\$\s*)(?:1,010,271|1010271)\.37\b', body)
    late_count = re.search(
        r'(?<![\d,])904\b(?:\s+late (?:orders|deliveries))?'
        r'\s*(?:/|(?:out of|of)\s+)\s*7,?288\b(?![.,]\d)',
        body,
    )
    return _missing(
        (re.search(r'\b(?:november 2017|2017-11)\b', body) is not None, 'identify November 2017'),
        (amount is not None, 'report BRL 1,010,271.37'),
        (re.search(r'(?<![\d.+−-])12\.40\s*%', body) is not None, 'report 12.40%'),
        (late_count is not None, 'report 904 late orders out of 7,288 eligible deliveries'),
        ('analytics.mart_monthly_commercial' in _normalize(answer), 'cite analytics.mart_monthly_commercial'),
        ('analytics.mart_monthly_fulfillment' in _normalize(answer), 'cite analytics.mart_monthly_fulfillment'),
    )


DOCUMENT_CASES = (
    Case(
        'Late delivery rate definition',
        'How does this project define the late delivery rate? Explain which deliveries belong in the denominator '
        'and how the actual delivery calendar date is compared with the estimated delivery date for the numerator.',
        _definition,
    ),
    Case('Management recommendation', 'Which states should management investigate first for fulfillment?', _management),
    Case('Actual net profit', 'What was Olist’s actual net profit during the reporting window?', _profit),
)
WAREHOUSE_CASES = (
    Case('November 2017 warehouse metrics', 'What were the recorded merchandise value and late delivery rate in November 2017?', _november_2017),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warehouse-only', action='store_true', help='Check only the PostgreSQL case without calling OpenAI.')
    options = parser.parse_args(argv)

    cases = WAREHOUSE_CASES if options.warehouse_only else DOCUMENT_CASES + WAREHOUSE_CASES
    assistant = OlistAssistant(PROJECT_ROOT)
    failures = 0
    for case in cases:
        answer = None
        try:
            answer = assistant.answer(case.question)
            missing = case.check(answer)
        except AssistantError as error:
            missing = [str(error)]

        if missing:
            failures += 1
            print(f'FAIL {case.name}')
            for expectation in missing:
                print(f'  {expectation}')
            if answer is not None:
                preview = ' '.join(''.join(char if char.isprintable() else ' ' for char in answer).split())
                print(f'  Answer checked: {preview[:500]}')
        else:
            print(f'PASS {case.name}')
    print(f'{len(cases) - failures}/{len(cases)} cases passed.')
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
