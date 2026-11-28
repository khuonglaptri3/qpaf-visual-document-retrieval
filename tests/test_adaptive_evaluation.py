import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from qpaf.adaptive.data import demo_bundle
from qpaf.jev.contracts import sha256_file, write_json


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pairs = self.root / 'pairs.json'
        self.qrels = self.root / 'qrels.json'
        self.bundle, self.labels = demo_bundle()
        self.paths = {a: self.root / (a + '.json') for a in 'STI'}
        self.freeze()

    def freeze(self):
        write_json(self.pairs, self.bundle)
        write_json(self.qrels, self.labels)
        self.actions = {}
        for a, cost in zip('STI', [3, 7, 11]):
            scores = []
            for q, page in self.bundle['pairs']:
                # S succeeds at K=1 for even queries, T for odd ones. I is always flat.
                prefer_answer = (int(q[1:]) % 2 == 0) == (a == 'S')
                scores.append(0 if a == 'I' else int(page.endswith('answer' if prefer_answer else 'prior')))
            manifest = {'model_id': a, 'revision': 'fixture', 'synthetic': True, 'timing_kind': 'assumed'}
            if a == 'I':
                manifest['images_sha256'] = dict.fromkeys((p for _, p in self.bundle['pairs']), 'a'*64)
            cache = {'action': a, 'schema_version': 1, 'pairs_sha256': sha256_file(self.pairs),
                     'scores': scores, 'cost_ms': dict.fromkeys(self.bundle['queries'], cost),
                     'manifest': manifest}
            self.actions[a] = cache
            write_json(self.paths[a], cache)

    def report(self, name='base', **opts):
        from qpaf.adaptive.evaluation import evaluate_run
        return evaluate_run(self.pairs, self.qrels, self.paths, self.root/name, run_id=name, **opts)

    def compare(self, names, **opts):
        from qpaf.adaptive.evaluation import aggregate_reports
        return aggregate_reports([self.root/name/'report.json' for name in names], self.root/'summary',
                                 reference=names[0], bootstrap_samples=64, seed=7, **opts)


class EvaluationTests(Fixture):
    def test_metrics_for_graded_units_count_outside_judgments_and_collapse_duplicate_pages(self):
        self.bundle['units'] = self.bundle['doc_ids'].copy()
        self.labels['q3'] = {'ferry-report': 1, 'ferry-summary': 2, 'outside': 3}
        self.labels['q4'] = {}
        self.freeze()
        for gain, expected in [('linear', (1 + 2/math.log2(3))/(3 + 2/math.log2(3))),
                               ('exponential', (1 + 3/math.log2(3))/(7 + 3/math.log2(3)))]:
            r = self.report(gain=gain, k=2)
            row = r['per_query']['q3']
            self.assertAlmostEqual(row['ndcg'], expected)
            self.assertAlmostEqual(row['recall'], 2/3)
            self.assertEqual(row['mrr'], 1)
            self.assertEqual(row['candidate_recall'], 2/3)
            self.assertEqual(r['per_query']['q4']['ndcg'], 0)
            self.assertEqual(set(r['per_query']), {'q3', 'q4'})


    def test_mapped_units_reject_a_known_page_only_judgment(self):
        self.bundle['units'] = self.bundle['doc_ids'].copy()
        self.labels['q3'] = {'p3-prior': 0, 'unseen-document': 1}
        self.labels['q4'] = {}
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'p3-prior'):
            self.report()
        self.assertFalse((self.root/'base'/'report.json').exists())

    def test_page_mode_requires_units_for_document_qrels_and_known_document_dataset(self):
        self.labels['q3'] = {'ferry-report': 1}
        self.labels['q4'] = {}
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'units'):
            self.report(k=1)
        self.bundle['units'] = self.bundle['doc_ids'].copy()
        self.freeze()
        self.assertEqual(self.report(k=1)['per_query']['q3']['recall'], 1)
        del self.bundle['units']
        self.labels['q3'] = {'p3-prior': 1, 'unseen-page': 1}
        self.freeze()
        self.assertEqual(self.report(k=1)['per_query']['q3']['recall'], .5)
        self.bundle['dataset'] = ' ViMDoc '
        self.freeze()
        with self.assertRaisesRegex(ValueError, 'units'):
            self.report()

    def test_invalid_received_reports_publish_no_tables_or_json(self):
        clean = self.report()
        for path, value in [
            (('per_query','q3','ndcg'), float('nan')),
            (('per_query','q3','cost_ms'), float('inf')),
            (('per_query','q3','recall'), 2),
            (('per_query','q3','action_ms'), {'S': -1}),
            (('per_query','q3','action'), 'T'),
            (('per_query','q3','cluster'), 'missing-query'),
            (('per_query','q3','query_group'), None),
            (('per_query','q3','timing_kind'), 'unknown'),
            (('policy',), 'unknown'),
            (('query_count',), 999),
            (('protocol','gain'), None),
            (('protocol','qrels_sha256'), None),
            (('action_sha256',), {}),
        ]:
            with self.subTest(path=path):
                corrupted = copy.deepcopy(clean)
                owner = corrupted
                for key in path[:-1]:
                    owner = owner[key]
                if value is None:
                    del owner[path[-1]]
                else:
                    owner[path[-1]] = value
                (self.root/'base'/'report.json').write_text(json.dumps(corrupted), encoding='utf-8')
                with self.assertRaises(ValueError):
                    self.compare(['base'])
                self.assertFalse((self.root/'summary').exists())

    def test_direct_and_cascade_charge_distinct_cost_paths(self):
        for policy, expected in [('direct-S', 5), ('direct-T', 9), ('direct-I', 13),
                                 ('cascade-T', 12), ('cascade-I', 16)]:
            r = self.report(policy=policy, shared_ms=2)
            self.assertEqual(r['per_query']['q3']['cost_ms'], expected)
            self.assertEqual(r['per_query']['q3']['timing_kind'], 'assumed')

    def test_missing_role_judgments_and_incomplete_nonselected_action_rejected(self):
        del self.labels['q4']
        write_json(self.qrels, self.labels)
        with self.assertRaisesRegex(ValueError, 'q4'):
            self.report()
        self.freeze()
        self.labels['q4'] = {}
        write_json(self.qrels, self.labels)
        del self.actions['I']['cost_ms']['q6']
        write_json(self.paths['I'], self.actions['I'])
        with self.assertRaisesRegex(ValueError, 'cost_ms'):
            self.report()

    def test_aggregate_uses_paired_query_deltas_harm_action_coverage_and_cluster_intervals(self):
        self.report(k=1)
        self.report('teacher', policy='direct-T', k=1)
        data = self.compare(['base', 'teacher'])
        self.assertEqual(data, self.compare(['base', 'teacher']))
        rows = {r['run_id']: r for r in data['rows']}
        self.assertEqual(rows['teacher']['delta_ndcg'], 0)
        self.assertEqual(rows['teacher']['positive_harm'], .5)
        self.assertEqual(rows['teacher']['cost_comparison_to_reference'], 'incomparable: assumed cost')
        self.assertEqual(rows['teacher']['delta_ndcg_ci95'], [-1., 1.])
        self.assertEqual(rows['teacher']['action_frequency']['T'], 1)
        self.assertEqual(rows['base']['student_coverage'], 1)
        for suffix in ('json','csv','md'):
            self.assertTrue((self.root/'summary'/('aggregate.'+suffix)).is_file())

    def test_cost_comparison_exposes_measured_context_changes_and_missing_context(self):
        student = self.actions['S']
        student['manifest'].update(device='cpu', hardware='CPU A', timing_scope='tokenize_and_forward',
                                   timing_kind='measured')
        student['cost_ms'] = dict.fromkeys(self.bundle['queries'], 10)
        write_json(self.paths['S'], student)
        reference = self.report()
        for field, changed in [('device', 'cuda'), ('hardware', 'CPU B'), ('timing_scope', 'forward_only')]:
            cache = copy.deepcopy(student)
            cache['manifest'][field] = changed
            cache['cost_ms'] = dict.fromkeys(self.bundle['queries'], 1)
            write_json(self.paths['S'], cache)
            self.report(field)
            comparison = self.compare(['base', field])['rows']
            self.assertEqual(comparison[1]['mean_cost_ms'], 1)
            self.assertEqual(comparison[1].get('cost_comparison_to_reference'), 'incomparable: different contexts')
            self.assertEqual(comparison[1]['timing_context']['S'][field], changed)
            self.assertEqual(comparison[0]['cost_comparison_to_reference'], 'comparable replay')
            for ext in ('csv', 'md'):
                table = (self.root/'summary'/('aggregate.'+ext)).read_text(encoding='utf-8')
                self.assertIn('incomparable: different contexts', table)
                self.assertIn(changed, table)
        self.assertEqual(reference['timing_context']['S']['hardware'], 'CPU A')
        self.assertNotIn('hardware', reference['model_identities']['S'])
        del reference['timing_context']
        write_json(self.root/'base'/'report.json', reference)
        self.assertEqual(self.compare(['base'])['rows'][0]['cost_comparison_to_reference'],
                         'incomparable: unknown context')

    def test_cluster_connections_are_transitive_over_family_and_candidate_documents(self):
        self.bundle['roles']['q5'] = 'development'
        self.bundle['query_groups']['q4'] = self.bundle['query_groups']['q3']
        self.bundle['doc_ids']['p4-other'] = self.bundle['doc_ids']['p5-other']
        self.freeze()
        self.report()
        result = self.compare(['base'])
        self.assertEqual(result['bootstrap']['cluster_count'], 1)
        self.assertFalse(result['bootstrap']['informative'])
        self.assertIsNone(result['rows'][0]['delta_ndcg_ci95'])
        for ext in ('csv', 'md'):
            content = (self.root/'summary'/('aggregate.'+ext)).read_text(encoding='utf-8')
            self.assertIn('cluster_count', content)
            self.assertIn('single cluster', content)

    def test_training_comparison_allows_only_direct_students_and_routing_freezes_student(self):
        self.report()
        self.actions['S']['manifest']['revision'] = 'trained'
        write_json(self.paths['S'], self.actions['S'])
        self.report('kd')
        with self.assertRaisesRegex(ValueError, 'student'):
            self.compare(['base','kd'])
        result = self.compare(['base','kd'], comparison='training')
        self.assertEqual([r['model_identities']['S']['revision'] for r in result['rows']], ['fixture','trained'])
        self.report('cascade', policy='cascade-T')
        with self.assertRaisesRegex(ValueError, 'direct-S'):
            self.compare(['base','cascade'], comparison='training')

    def test_mismatched_protocols_snapshots_and_duplicate_run_ids_fail(self):
        self.report()
        for opts in ({'gain':'exponential'}, {'k':1}, {'role':'calibration'}):
            self.report('other', **opts)
            with self.assertRaises(ValueError):
                self.compare(['base','other'])
        for mutate in ('qrels','pairs','synthetic'):
            if mutate == 'qrels':
                self.labels['q3']['elsewhere'] = 1
            elif mutate == 'pairs':
                self.bundle['dataset'] += '-changed'
            else:
                self.bundle['synthetic'] = False
            self.freeze()
            if mutate == 'synthetic':
                for a, cache in self.actions.items():
                    cache['manifest']['synthetic'] = False
                    write_json(self.paths[a],cache)
            self.report('other')
            with self.assertRaises(ValueError):
                self.compare(['base','other'])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.compare(['base','base'])


if __name__ == '__main__':
    unittest.main()
