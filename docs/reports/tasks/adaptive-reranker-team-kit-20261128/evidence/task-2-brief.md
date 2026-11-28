### Task 2: Real student training and action scoring

Controller interface clarification: local checkpoint identity must hash scoring-affecting weight/config/tokenizer bytes (relative filenames included), not the directory string. Propagate imported image digests to manifest.images_sha256. Reuse existing TransformerAdapter for BGE/Qwen where possible; local tiny model is a single-logit encoder. Remote real inference requires explicit pinned revision; tests are fully offline. Unknown relevance participates in teacher KD but never as a verified negative in pair/gold losses. Preserve complete source/action provenance in exports/manifests; do not silently accept mixed-role groups. Output directory must be new to avoid overwriting checkpoints. Full suite here means Task1+2 focused package tests, not the 146-file unrelated project suite (root runs baseline separately).

**Files:** Create src/qpaf/adaptive/{training,scoring}.py, tests/test_adaptive_training.py, tests/test_adaptive_scoring.py, requirements/adaptive-models.txt.
**Consumes:** Task1 bundle/action/group schemas.
**Produces:** training.train_encoder(groups_path,model_path,output_dir,*,revision=None,epochs=1,learning_rate=2e-5,temperature=1.0,pair_weight=0.0,seed=42,max_length=512,device='cpu',objective='kd')->dict. Complete save_pretrained checkpoint + tokenizer, training manifest with source hash/role/model identity. scoring.score_action(pairs_path,output_path,*,action,backend,model_path=None,revision=None,device='cpu',max_length=512)->dict and scoring.import_action(pairs_path,raw_path,output_path,*,action,model_id,revision,timing_kind)->dict. Import raw format {scores:[[query_id,page_id,score],...],cost_ms:{query_id:ms},images_sha256:{page_id:sha256} for I}; complete coverage, no silent fallback. BGE/Qwen adapter mapping must use official input/readout; local encoder checkpoint tested.

- [ ] Write meaningful loss/mask/guard tests plus tiny local Bert sequence-classifier + tokenizer step/save/reload integration and action import coverage/provenance tests.
- [ ] Run focused tests, capture RED. Expected: absent training/scoring behavior; no downloads.
- [ ] Implement seeded actual Torch training KL, optional verified pair term, judged-only supervised objective; lazy imports. Reuse existing inference adapters where compatible, keep loaded model and scoring readout identity in manifest; no synthetic-as-real fallback.
- [ ] Run focused tests with existing CPU runtime; Expected: real parameters change, finite losses, reload scores match tolerance, all guards pass. Commit task.

