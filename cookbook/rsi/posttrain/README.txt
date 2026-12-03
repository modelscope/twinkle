Qwen self-review post-training

This cookbook runs a resumable review/design/train/validate/adopt loop on Twinkle.
Research inference uses vLLMSampler; SFT uses TransformersModel with native FSDP.
twinkle.harness executes dependency graphs with frozen inputs and process receipts.

Workflow
  Selected Qwen -> paired-error and training-data review -> recipe/code design
  -> CPU audits -> SFT -> independent dev -> selection -> checkpoint adoption
  -> updated Qwen reviews the next round.

Qwen chooses the data mixture, optimization parameters and selection rule.
Review artifacts bind executed case partitions, encoded supervision counts and
split checks. The training data must match the reviewed file or encoding manifest.
Final-test steps depend on selection; selection depends on independent-dev scores.

Checkpoint state
  init selects the initial research checkpoint explicitly.
  active_checkpoint.json binds review, inference and the next training parent.
  Adoption checks positive optimizer updates, exported weights, successful worker
  receipts, measured capability scores and the selected dev-report digest.
  Committed selection records recover a stale pointer after a crash. Missing or
  inconsistent selection state raises an error. Tool actions following adoption
  are deferred to a new inference call using the adopted checkpoint.

Execution
  Run on the head of an existing Ray allocation. Configure capacity, inference
  topology, context length and artifact roots in config.json.
  The allocation backend releases research inference before a GPU recipe starts.
  Job tokens recover existing workers; output predicates and SHA256 checks bind
  stage completion. Failed steps return their receipts to the research loop.
  The bundled SFT entry exports final full weights. LoRA and evaluation drivers
  can implement the same plan/result contracts.

Usage
  Install this Twinkle checkout with its model, Ray and vLLM dependencies.
  Replace the example paths and settings in config.example.json.
  contracts points to CONTRACTS.txt; request_file optionally supplies run instructions.

  PYTHONPATH=src:. python -m cookbook.rsi.posttrain init \
    --root /srv/posttrain/run --checkpoint /srv/models/selected-sft \
    --config /srv/posttrain/config.json
  PYTHONPATH=src:. python -m cookbook.rsi.posttrain run --root /srv/posttrain/run
  PYTHONPATH=src:. python -m cookbook.rsi.posttrain inspect --root /srv/posttrain/run

  STOP_REQUESTED stops the controller after the current turn. Restart run with
  the same root to resume. Running tasks retain their process receipts.

Interfaces
  CONTRACTS.txt defines review, plan, stage-result and adoption fields.
  checkpoints.py: selected checkpoint and lineage persistence.
  review.py: case, supervision and split checks.
  loop.py: research tools and workflow continuation.
  policy.py: checkpoint-specific inference process and context fitting.
  backend.py: allocation process backend.
  sft.py: native-FSDP SFT entry.
  trace.py: typed execution-metadata export.

Trace export
  PYTHONPATH=src:. python -m cookbook.rsi.posttrain export-trace \
    --source /srv/posttrain/run/events.jsonl --output /srv/posttrain/trace.json
  The export contains numeric usage, task status, event types and checkpoint
  aliases. Conversation text, tool arguments and filesystem paths are excluded.
  Runtime history and policy RPC files stay in the run directory.

Tests
  PYTHONPATH=src:. python -m pytest tests/cookbook/rsi/posttrain -q

  Accelerator integration (existing allocation, explicit checkpoint and fresh root):
  TWINKLE_POSTTRAIN_TEST_MODEL=/srv/models/selected-sft \
  TWINKLE_POSTTRAIN_TEST_ROOT=/srv/posttrain/integration \
  TWINKLE_POSTTRAIN_TEST_NODES=5 TWINKLE_POSTTRAIN_TEST_GPUS_PER_NODE=8 \
    PYTHONPATH=src:. python -m pytest tests/cookbook/rsi/posttrain/test_gpu_integration.py -q
  This check runs real Qwen calls, one SFT update, independent fixture scoring,
  checkpoint adoption and inference from the adopted weights.
