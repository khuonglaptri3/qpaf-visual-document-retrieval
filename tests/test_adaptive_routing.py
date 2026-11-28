import copy
import unittest

from qpaf.jev.contracts import sha256_file, write_json
from test_adaptive_evaluation import Fixture


class RoutingTests(Fixture):
    def setUp(self):
        super().setUp()
        # Perfectly observable train/dev difference: two equally scored S votes for odd queries.
        for i, (qid, page) in enumerate(self.bundle['pairs']):
            if int(qid[1:]) % 2 and page.endswith('overview'):
                self.actions['S']['scores'][i] = 1
        write_json(self.paths['S'], self.actions['S'])
        self.router_path = self.root/'router.json'

    def fit(self, **opts):
        from qpaf.adaptive.routing import fit_router
        return fit_router(self.pairs,self.qrels,self.paths,self.router_path,k=1,**opts)

    def test_fit_learns_signed_improvement_uses_only_train_rows_and_train_costs(self):
        from qpaf.adaptive.routing import select_actions
        fitted = self.fit(eta=.01)
        chosen = select_actions(self.bundle,self.actions,fitted)
        self.assertEqual([chosen[q] for q in ('q1','q2','q3','q4')], ['T','S','T','S'])
        self.labels['q3'] = 'deliberately invalid non-train label'
        write_json(self.qrels,self.labels)
        refit = self.fit(eta=.01)
        self.actions['T']['cost_ms']['q3'] = 9999999
        self.actions['T']['scores'] = [-s for s in self.actions['T']['scores']]
        self.assertEqual(select_actions(self.bundle,self.actions,refit), chosen)
        costly = self.fit(eta=2)
        self.assertEqual(set(select_actions(self.bundle,self.actions,costly).values()), {'S'})

    def test_fit_requires_explicit_units_for_document_judgments(self):
        self.labels['q1'] = {'harbor-report': 2}
        write_json(self.qrels, self.labels)
        with self.assertRaisesRegex(ValueError, 'units'):
            self.fit()
        self.bundle['units'] = self.bundle['doc_ids'].copy()
        self.freeze()
        self.labels['q2'] = {'p2-answer': 1}
        write_json(self.qrels, self.labels)
        with self.assertRaisesRegex(ValueError, 'p2-answer'):
            self.fit()
        self.labels['q2'] = {'outside-document': 1}
        write_json(self.qrels, self.labels)
        self.assertEqual(self.fit()['unit'], 'mapped')

    def test_fit_rejects_nontrain_role_missing_heavy_and_costs(self):
        for role in ('test','development','calibration'):
            with self.assertRaisesRegex(ValueError, 'train'):
                self.fit(role=role)
        del self.paths['I']
        self.fit()
        del self.actions['T']['cost_ms']['q1']
        write_json(self.paths['T'],self.actions['T'])
        with self.assertRaisesRegex(ValueError, 'cost_ms'):
            self.fit()
        del self.paths['T']
        with self.assertRaises(ValueError):
            self.fit()

    def test_router_rejects_stale_identity_but_accepts_new_external_source_images_and_timings(self):
        from qpaf.adaptive.routing import select_actions
        manifest = self.actions['I']['manifest']
        manifest.update(backend='external',revision='a'*40,scoring_spec_sha256='b'*64,raw_sha256='c'*64)
        write_json(self.paths['I'], self.actions['I'])
        model = self.fit()
        manifest.update(raw_sha256='d'*64, images_sha256=dict.fromkeys(manifest['images_sha256'],'e'*64))
        self.actions['S']['manifest']['timing_kind'] = 'measured'
        select_actions(self.bundle,self.actions,model)
        for a,key,value in [('I','scoring_spec_sha256','f'*64),('S','revision','new'),('T','revision','new')]:
            other = copy.deepcopy(self.actions)
            other[a]['manifest'][key] = value
            with self.assertRaisesRegex(ValueError, 'identity'):
                select_actions(self.bundle,other,model)


    def test_held_out_pool_cannot_reuse_training_query_family_or_document(self):
        from qpaf.adaptive.routing import select_actions
        model = self.fit()
        # Independent development-only bundle. No internal role overlap is visible.
        self.bundle['roles'] = {'q3': 'development'}
        self.bundle['queries'] = {'q3': self.bundle['queries']['q3']}
        self.bundle['query_groups'] = {'q3': 'ferry-figures'}
        filtered = [(pair, score) for pair, score in zip(self.bundle['pairs'], self.bundle['base_scores'])
                    if pair[0] == 'q3']
        self.bundle['pairs'] = [pair for pair, _ in filtered]
        self.bundle['base_scores'] = [score for _, score in filtered]
        self.freeze()
        select_actions(self.bundle, self.actions, model)
        for field, key, reused in [('query_groups', 'q3', 'harbor-figures'),
                                   ('doc_ids', 'p3-answer', 'harbor-report')]:
            previous = self.bundle[field][key]
            self.bundle[field][key] = reused
            self.freeze()
            with self.assertRaisesRegex(ValueError, 'train'):
                select_actions(self.bundle, self.actions, model)
            self.bundle[field][key] = previous

    def test_route_binds_bytes_and_selected_whole_rankings_and_charges_router_once(self):
        from qpaf.adaptive.routing import route
        self.fit()
        output = self.root/'route.json'
        routed = route(self.pairs, self.paths, self.router_path, output)
        replay = self.report('context', policy=routed, k=1)
        self.assertEqual(replay.get('timing_context', {}).get('router', {}).get('device'), 'cpu')
        self.assertEqual(replay['timing_context']['router']['timing_scope'], routed['router_timing_scope'])
        self.assertIn('hardware', replay['timing_context']['router'])
        self.assertEqual(routed['router_sha256'], sha256_file(self.router_path))
        self.assertEqual(routed['action_sha256']['T'], sha256_file(self.paths['T']))
        row = routed['queries']['q3']
        self.assertEqual(row['action'], 'T')
        self.assertEqual(row['ranking'], [{'page_id':'p3-answer','score':1},
                                          {'page_id':'p3-prior','score':0},
                                          {'page_id':'p3-overview','score':0},
                                          {'page_id':'p3-other','score':0}])
        measured = self.report(policy=routed, k=1, shared_ms=2)
        for q, expected in [('q3',12), ('q4',5)]:
            self.assertAlmostEqual(measured['per_query'][q]['cost_ms'], expected+routed['queries'][q]['router_ms'])
        for key in ('router_sha256','pairs_sha256','action_sha256','ranking','router_ms','action'):
            bad = copy.deepcopy(routed)
            if key == 'ranking':
                bad['queries']['q3'][key].reverse()
            elif key == 'action':
                bad['queries']['q3'][key] = 'S'
            elif key == 'router_ms':
                bad['queries']['q3'][key] = -1
            else:
                bad[key] = '0'*64
            with self.assertRaises(ValueError):
                self.report(policy=bad, k=1)
        with self.paths['T'].open('ab') as f:
            f.write(b' ')
        with self.assertRaisesRegex(ValueError, 'action'):
            self.report(policy=routed, k=1)


if __name__ == '__main__':
    unittest.main()
