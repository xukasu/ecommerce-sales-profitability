"""Verify orchestration evidence gates without invoking external executables."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import olist_jobs


class OlistJobsTests(unittest.TestCase):
    def setUp(self) -> None:
        workspace = self.enterContext(TemporaryDirectory())
        self.run_id = 'manual__2026-11-28T06:00:00+00:00'
        self.target = {'host': '127.0.0.1', 'port': '55432', 'dbname': 'olist / history?source=warehouse'}
        self.enterContext(patch.dict(os.environ, {
            'OLIST_RUN_DIR': workspace,
            'OLIST_DBT_HOST': self.target['host'],
            'OLIST_DBT_PORT': self.target['port'],
            'OLIST_DBT_DATABASE': self.target['dbname'],
            'OLIST_DBT_SCHEMA': 'analytics',
            'OLIST_DBT_USER': 'dbt_reader',
            'OLIST_WAREHOUSE_USER': 'warehouse user+role@local',
        }))
        self.folder = olist_jobs.artifact_directory(self.run_id)
        self.receipt = self.folder / 'build_complete.json'

    def write_load_receipt(self, **changes) -> None:
        receipt = {
            'run_id': self.run_id,
            'database': self.target,
            'source_version': 'olist-test-snapshot',
            'batch_id': 7,
            'status': 'already_loaded',
        }
        receipt.update(changes)
        olist_jobs.write_json(self.folder / 'load_complete.json', receipt)

    def mock_dbt_results(self, tests: list[dict]):
        results = [{'unique_id': 'model.olist_analytics.fct_order_items', 'status': 'success'}, *tests]

        def run(command, *, cwd, env, check):
            self.assertEqual(command[:2], ['dbt', 'build'])
            self.assertEqual(cwd, olist_jobs.ROOT)
            self.assertTrue(check)
            self.assertEqual(env['OLIST_DBT_HOST'], self.target['host'])
            self.assertEqual(env['OLIST_DBT_PORT'], self.target['port'])
            self.assertEqual(env['OLIST_DBT_DATABASE'], self.target['dbname'])
            self.assertEqual(env['OLIST_DBT_SCHEMA'], 'analytics')
            target_path = Path(command[command.index('--target-path') + 1])
            olist_jobs.write_json(target_path / 'run_results.json', {'results': results})

        return run

    def test_run_id_cannot_escape_artifact_directory(self) -> None:
        run_id = '../other/folder/manual__01:15+00:00'
        path = olist_jobs.artifact_directory(run_id)
        self.assertEqual(path.parent, self.folder.parent)
        self.assertRegex(path.name, r'^run-[a-f0-9]{24}$')
        self.assertEqual(path, olist_jobs.artifact_directory(run_id))
        self.assertNotEqual(path, olist_jobs.artifact_directory(run_id + '-next'))

    def test_load_quotes_the_shared_database_endpoint_and_username(self) -> None:
        self.assertEqual(olist_jobs.database_target(), self.target)
        user = os.environ['OLIST_WAREHOUSE_USER']

        def run(command, *, cwd, env, check):
            self.assertEqual(command[:2], ['analysis-python', '-B'])
            self.assertEqual(cwd, olist_jobs.ROOT)
            self.assertTrue(check)
            self.assertNotIn(user, ' '.join(command))
            uri = env['OLIST_WAREHOUSE_DSN']
            self.assertIn('warehouse%20user%2Brole%40local', uri)
            supplied = {key: values[0] for key, values in parse_qs(urlsplit(uri).query).items()}
            self.assertEqual(supplied, {**self.target, 'user': user})
            report = Path(command[command.index('--report-dir') + 1])
            olist_jobs.write_json(report / 'load_summary.json', {
                'status': 'already_loaded',
                'focused_reconciliation': {'passed': 11, 'total': 11},
                'source_version': 'olist-test-snapshot',
                'batch_id': 7,
            })

        with (patch.object(olist_jobs, 'executable', return_value='analysis-python'),
              patch.object(olist_jobs.subprocess, 'run', side_effect=run)):
            olist_jobs.load(self.run_id, self.folder, self.target)
        receipt = json.loads((self.folder / 'load_complete.json').read_text(encoding='utf-8'))
        self.assertEqual(receipt['database'], self.target)
        self.assertEqual(receipt['batch_id'], 7)
        self.assertEqual(receipt['run_id'], self.run_id)

    def test_build_blocks_missing_mismatched_or_incomplete_load_receipts(self) -> None:
        for description, changes in (
            ('missing receipt', None),
            ('mismatched run', {'run_id': 'other-run'}),
            ('mismatched database', {'database': {**self.target, 'dbname': 'other-database'}}),
            ('incomplete receipt', {'source_version': None}),
        ):
            with self.subTest(description=description):
                if changes is not None:
                    self.write_load_receipt(**changes)
                olist_jobs.write_json(self.receipt, {'run_id': self.run_id})
                with patch.object(olist_jobs.subprocess, 'run') as run:
                    with self.assertRaises(olist_jobs.JobError):
                        olist_jobs.build(self.run_id, self.folder, self.target)
                    run.assert_not_called()
                self.assertFalse(self.receipt.exists())

    def test_successful_build_writes_readiness_receipt(self) -> None:
        self.write_load_receipt()
        baseline = {'unique_id': olist_jobs.BASELINE_TEST, 'status': 'pass'}
        with (patch.object(olist_jobs, 'executable', return_value='dbt'),
              patch.object(olist_jobs.subprocess, 'run', side_effect=self.mock_dbt_results([baseline]))):
            olist_jobs.build(self.run_id, self.folder, self.target)

        self.assertEqual(olist_jobs.read_json(self.receipt), {
            'run_id': self.run_id,
            'source_version': 'olist-test-snapshot',
            'batch_id': 7,
            'schema': 'analytics',
            'models_built': 1,
            'data_tests_passed': 1,
        })

    def test_failed_or_missing_baseline_does_not_publish_readiness(self) -> None:
        self.write_load_receipt()
        for unique_id, status in (
            (olist_jobs.BASELINE_TEST, 'fail'),
            ('test.olist_analytics.some_other_check', 'pass'),
        ):
            with self.subTest(unique_id=unique_id, status=status):
                olist_jobs.write_json(self.receipt, {'run_id': self.run_id})
                result = {'unique_id': unique_id, 'status': status}
                with (patch.object(olist_jobs, 'executable', return_value='dbt'),
                      patch.object(olist_jobs.subprocess, 'run', side_effect=self.mock_dbt_results([result]))):
                    with self.assertRaisesRegex(olist_jobs.JobError, 'focused Olist baseline'):
                        olist_jobs.build(self.run_id, self.folder, self.target)
                self.assertFalse(self.receipt.exists())


if __name__ == '__main__':
    unittest.main()
