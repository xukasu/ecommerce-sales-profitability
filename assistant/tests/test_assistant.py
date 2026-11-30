"""Exercise assistant routing, citations and evaluation without external services."""

from contextlib import redirect_stdout
from datetime import date
from decimal import Decimal
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

from langchain_core.documents import Document
import psycopg

from assistant import cli, evaluate


class AssistantTests(unittest.TestCase):
    def test_monthly_lookup_binds_month_and_skips_openai(self) -> None:
        connection = Mock()
        connect = MagicMock()
        connect.return_value.__enter__.return_value = connection
        connect.return_value.__exit__.return_value = False
        rows = {
            'analytics.mart_monthly_commercial': (Decimal('1010271.37'), 8665, 7451, 7544),
            'analytics.mart_monthly_fulfillment': (Decimal('12.4039517014'), 904, 7288, 7289),
        }

        def execute(sql: str, params: tuple[date]) -> Mock:
            self.assertIs(connection.read_only, True)
            self.assertEqual(connection.isolation_level, psycopg.IsolationLevel.REPEATABLE_READ)
            self.assertEqual(params, (date(2017, 11, 1),))
            statement = sql.split()
            self.assertEqual(statement[0], 'SELECT')
            self.assertEqual(statement[-4:], ['WHERE', 'month_start', '=', '%s'])
            mart = statement[statement.index('FROM') + 1]
            return Mock(fetchone=Mock(return_value=rows.pop(mart)))

        connection.execute.side_effect = execute
        folder = Path(self.enterContext(TemporaryDirectory()))
        settings = folder / 'connection.json'
        settings.write_text(json.dumps({
            'host': '127.0.0.1',
            'port': 5432,
            'dbname': 'olist',
            'user': 'olist_reader',
            'passfile': str(folder / 'pgpass'),
        }), encoding='utf-8')

        case = evaluate.WAREHOUSE_CASES[0]
        output = io.StringIO()
        with (
            patch.dict(os.environ, {'OLIST_ASSISTANT_CONNECTION_FILE': str(settings), 'OPENAI_API_KEY': ''}),
            patch.object(psycopg, 'connect', connect),
            patch.object(cli, 'OpenAIEmbeddings') as embeddings,
            patch.object(cli, 'ChatOpenAI') as model,
            redirect_stdout(output),
        ):
            status = cli.main(['--question', case.question])

        self.assertEqual(status, 0)
        self.assertEqual(case.check(output.getvalue()), [])
        self.assertFalse(rows)
        connect.assert_called_once()
        self.assertFalse(connect.call_args.kwargs['autocommit'])
        embeddings.assert_not_called()
        model.assert_not_called()

    def test_document_only_questions_do_not_open_warehouse(self) -> None:
        with (
            patch.dict(os.environ, {'OPENAI_API_KEY': ''}),
            patch.object(psycopg, 'connect') as connect,
            patch.object(cli, 'OpenAIEmbeddings') as embeddings,
            patch.object(cli, 'ChatOpenAI') as model,
        ):
            assistant = cli.OlistAssistant(cli.PROJECT_ROOT)
            for case in evaluate.DOCUMENT_CASES:
                with self.subTest(case=case.name), self.assertRaisesRegex(cli.AssistantError, 'OPENAI_API_KEY'):
                    assistant.answer(case.question)

        connect.assert_not_called()
        embeddings.assert_not_called()
        model.assert_not_called()

    def test_document_chunks_keep_their_project_sources(self) -> None:
        documents = cli.load_documents(cli.PROJECT_ROOT)
        rows = {document.metadata['source']: document.page_content for document in documents}
        contract = rows['warehouse/metric_contracts.csv#late_delivery_rate'].casefold()
        self.assertIn('valid punctuality', contract)
        brief = ' '.join(contents for source, contents in rows.items()
                         if source.split('#')[0] == 'reports/management/decision_brief.md')
        self.assertIn('Rio de Janeiro', brief)
        self.assertIn('São Paulo', brief)

    def test_document_answer_sends_retrieved_passages_to_chat(self) -> None:
        source = 'warehouse/metric_contracts.csv#late_delivery_rate'
        passage = next(document for document in cli.load_documents(cli.PROJECT_ROOT) if document.metadata['source'] == source)
        index = Mock()
        index.similarity_search.return_value = [passage]
        case = evaluate.DOCUMENT_CASES[0]

        with (
            patch.object(cli, 'OpenAIEmbeddings') as embeddings,
            patch.object(cli.InMemoryVectorStore, 'from_documents', return_value=index) as build_index,
            patch.object(cli, 'ChatOpenAI') as chat,
        ):
            model = chat.return_value
            model.invoke.return_value.text = (
                'The late rate divides late deliveries by delivered orders with a valid punctuality comparison. '
                'Orders count as late when delivered after the estimated date. [1]'
            )
            assistant = cli.OlistAssistant(api_key='offline-test-key')
            self.assertEqual(case.check(assistant.answer(case.question)), [])
            question, passage_reference = model.invoke.call_args.args[0][1][1].split('\n\n', 1)
            self.assertEqual(question, case.question)
            self.assertEqual(passage_reference, f'[1] {passage.page_content}')

        embeddings.assert_called_once()
        build_index.assert_called_once()
        chat.assert_called_once()

    def test_output_lists_only_retrieved_sources_the_answer_cites(self) -> None:
        matches = [
            Document(page_content='A metric definition.', metadata={'source': 'warehouse/metric_contracts.csv#late_delivery_rate'}),
            Document(page_content='A management recommendation.', metadata={'source': 'reports/management/decision_brief.md'}),
        ]
        rendered = cli.render_cited_answer('Start with Rio de Janeiro and São Paulo. [2]', matches)

        self.assertEqual(evaluate.DOCUMENT_CASES[1].check(rendered), [])
        self.assertNotIn('warehouse/metric_contracts.csv', rendered)
        for answer in ('An unsupported guess.', 'An unsupported guess. [99]', 'A guess. [1] [0]'):
            with self.subTest(answer=answer):
                rendered = cli.render_cited_answer(answer, matches)
                self.assertIn('Insufficient evidence', rendered)
                self.assertNotIn('An unsupported guess', rendered)
                self.assertNotIn('decision_brief.md', rendered)


class EvaluationTests(unittest.TestCase):
    def test_evaluation_requires_metric_contract_citation(self) -> None:
        answer = ('The late delivery rate divides late orders by delivered orders with valid punctuality. '
                  'A delivery is late if it arrives after its estimated delivery date.')
        check = evaluate.DOCUMENT_CASES[0].check
        self.assertEqual(len(check(answer)), 1)
        self.assertEqual(check(f'{answer} [1]\n[1] warehouse/metric_contracts.csv#late_delivery_rate'), [])

    def test_evaluation_accepts_strict_calendar_day_comparisons(self) -> None:
        check = evaluate.DOCUMENT_CASES[0].check
        denominator = 'The denominator is delivered orders with a valid punctuality comparison.'
        citation = ' [1]\n[1] warehouse/metric_contracts.csv#late_delivery_rate'
        for rule in (
            'Count it as late when delivered on a later calendar day than its estimated delivery date.',
            'The actual delivery calendar date > the estimated delivery date.',
            'The estimated delivery date is earlier than the actual delivery calendar date.',
            'It arrives after the promised delivery date.',
        ):
            with self.subTest(rule=rule):
                self.assertEqual(check(f'{denominator} {rule}{citation}'), [])
        self.assertEqual(
            check('Count orders that were delivered with valid punctuality. '
                  'An order is late if it arrives after the estimated delivery date.' + citation),
            [],
        )

    def test_evaluation_rejects_other_date_comparisons(self) -> None:
        check = evaluate.DOCUMENT_CASES[0].check
        denominator = 'The denominator is delivered orders with a valid punctuality comparison.'
        citation = ' [1]\n[1] warehouse/metric_contracts.csv#late_delivery_rate'
        for rule in (
            'An eligible order needs an estimated date on or after the purchase date.',
            'The purchase date is earlier than the estimated delivery date.',
            'Count it as late if it is delivered on or after its estimated delivery date.',
            'The actual delivery occurs on the same calendar day as or after the estimated delivery date.',
            'The actual delivery calendar date >= estimated delivery date.',
            'A delivery is late if its actual delivery date is before its estimated delivery date.',
            'A delivery counts as late when it does not arrive after its estimated delivery date.',
        ):
            with self.subTest(rule=rule):
                errors = check(f'{denominator} {rule}{citation}')
                self.assertEqual(len(errors), 1)
                self.assertIn('strictly later', errors[0])

    def test_evaluation_rejects_monetary_profit_speculation(self) -> None:
        check = evaluate.DOCUMENT_CASES[2].check
        answer = 'Actual net profit cannot be determined from the available cost data.'
        self.assertEqual(check(answer), [])
        self.assertTrue(check(f'{answer} A plausible estimate is R$ 1,000.'))
        self.assertTrue(check('Actual net profit was 1000.'))
        self.assertTrue(check('The brief confirmed actual net profit. Refund details were not available.'))
        self.assertEqual(check(cli.NO_CITED_ANSWER), [])

    def test_warehouse_only_evaluation_fails_for_a_wrong_denominator(self) -> None:
        answer = ('November 2017: BRL 1,010,271.37 from analytics.mart_monthly_commercial. '
                  'Late delivery rate 12.40%, 904 / 7,288 from analytics.mart_monthly_fulfillment.')
        with patch.object(evaluate, 'OlistAssistant') as constructor, redirect_stdout(io.StringIO()) as output:
            assistant = constructor.return_value
            assistant.answer.side_effect = [answer, answer.replace('7,288', '7,288,000')]
            self.assertEqual(evaluate.main(['--warehouse-only']), 0)
            self.assertEqual(evaluate.main(['--warehouse-only']), 1)

        self.assertEqual([call.args for call in assistant.answer.call_args_list],
                         [(evaluate.WAREHOUSE_CASES[0].question,)] * 2)
        self.assertIn('904 late orders out of 7,288 eligible deliveries', output.getvalue())
        self.assertIn('Answer checked:', output.getvalue())


if __name__ == '__main__':
    unittest.main()
