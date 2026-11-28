### Task 1: Data contracts and training-group construction

**Files:** Create src/qpaf/adaptive/{__init__,contracts,data}.py and tests/test_adaptive_data.py.
**Interfaces:** Reuse qpaf.jev.contracts JSON/hash helpers. Expose validate_bundle(bundle)->dict, load_bundle(path)->dict, validate_action(cache,bundle,pairs_sha256)->dict, read_action(path,pairs_path)->dict; data.prepare(pairs_path,documents_path,groups_path,roles_path,out_dir)->dict; data.training_groups(bundle,qrels,teacher_cache,*,role='train',size=20,strategy='sibling',seed=42)->dict; data.demo_bundle()->tuple[bundle,qrels].

Bundle additions: doc_ids map page→document, query_groups map query→group, roles map query→role. qrels is mapping query→mapping label-unit→nonnegative grade. Action cache keeps old pairs_sha256/scores/manifest, adds schema_version=1, action S/T/I, cost_ms mapping every query→nonnegative finite milliseconds; manifest requires model_id, revision, synthetic bool, timing_kind measured|assumed; I additionally requires image provenance. Unknowns remain absent from qrels. Training group output has schema_version, dataset, synthetic, role, strategy, groups list; each {query_id,group,query,pages:[{page_id,doc_id,text,teacher_score,relevance:null|number}]}.

- [ ] Write tests for missing doc IDs, group/doc overlap across roles, tampered pair hash, score/cost holes, NaN, positives reserved, unknown relevance null, deterministic sampling, size overflow and test-role training rejection.
- [ ] Run `python -m unittest discover -s tests -p test_adaptive_data.py -v` with PYTHONPATH=src; Expected: RED because new module unavailable.
- [ ] Implement validation, preparation, group sampling and synthetic fixture. Use test-only files for injected fake models; synthetic fixture may serve demo users.
- [ ] Run same command; Expected: all PASS; run affected existing Jev contract tests. Commit task files and evidence only.

