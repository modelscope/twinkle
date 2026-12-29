# Agent Instructions for twinkle

These instructions apply to AI-assisted work in `modelscope/twinkle`. Read [CONTRIBUTING.md](CONTRIBUTING.md) (Chinese: [CONTRIBUTING_CN.md](CONTRIBUTING_CN.md)) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) first. This file is self-contained; it does not require a parent workspace guide, a sibling swift checkout, or locally installed skills.

## 1. Contribution and Task Scope

- Preserve the contribution process in CONTRIBUTING: fork-based human contributions, clear PR descriptions, documented components, tests, and the required pre-submission quality gates. This guide does not authorize creating a fork, branch, commit, push, or PR by itself.
- Follow explicit task authorization and applicable nested instructions. If contribution requirements conflict with task scope, implementation stage, or shared-workspace protections, stop the conflicting action and report it; do not change policy files to bypass restrictions.
- For a new component contribution, provide its name, location, and usage documentation as required by CONTRIBUTING. Do not interpret that requirement as permission to modify unrelated documentation during a narrow task.
- Check the current branch, git status, and actual checkout layout before editing. Do not assume historical branch names or package locations.
- In a managed shared checkout, work in the existing repository, not a new worktree, side branch, or source copy, unless explicitly requested. The human fork/PR workflow is a separate authorized submission phase.

## 2. Repository Map and Environment

- `src/twinkle/`: core reusable components, training/inference interfaces, strategies, samplers, processors, templates, and infra.
- `src/twinkle_agentic/`: agentic environment and rollout capabilities.
- `twinkle_cs/client/`: client package and public client interfaces.
- `twinkle_cs/server/`: server package, deployment, and service integration.
- `cookbook/`: runnable component-composition examples.
- `tests/`: test coverage. Check markers and fixtures in the current checkout rather than assuming every test is CPU-only.

Use an interpreter with editable installs pointing to the current checkout, not an unrelated released package. Dependency ranges live in [pyproject.toml](pyproject.toml) and the client/server package configurations. The environment setup documented in CONTRIBUTING is:

```bash
pip install -e '.[test]' -e ./twinkle_cs/client -e ./twinkle_cs/server
```

Before human submission, satisfy the current repository lint/test gates. CONTRIBUTING describes `pre-commit run --all-files`, PR tests with `pytest -m "not slow"`, and scheduled tests including slow cases. These are submission requirements, not permission to run a whole-tree formatter over another session's edits. Read [.pre-commit-config.yaml](.pre-commit-config.yaml) and [setup.cfg](setup.cfg); do not silently change dependency pins, hook exclusions, or test expectations to obtain a green result.

## 3. Lower-Layer Responsibilities

**twinkle is the reusable component and kernel layer; swift is the model-integration and business-orchestration layer.** twinkle owns stable training/inference interfaces, model/strategy implementations, sampler engines, common data contracts, infrastructure, and client/server primitives. Do not move swift-specific CLI, model-registration, or recipe policy into twinkle merely to fix an upper-layer symptom.

- A generic primitive belongs in twinkle when it is a lower-level capability or reusable across consumers. Keep business-specific policy in the caller.
- Implement missing generic functionality in its owning component instead of requiring callers to patch internals. Make extension points explicit and serializable for remote use.
- Do not require a swift checkout for core twinkle behavior. Integrate optional consumer-provided models/templates through documented public hooks rather than hard-coded business imports.
- Prefer clear object-oriented ownership: related operations on shared state belong to the component/base class. General utilities belong in common modules, not arbitrary model- or recipe-specific files.
- Put shared contracts and genuinely identical mechanisms in the common owner; keep engine, strategy, model, or algorithm differences in their own implementations. Do not force unrelated backends through a shared helper only to reduce duplication.
- Audit equivalent model/strategy/backend paths when fixing a shared mechanism. A fix in one implementation does not establish correctness in the others.

### Five Independence Axes

- **Model**: stable component interfaces must support model-specific adapters without model-type branches in generic orchestration.
- **Sampler**: preserve common semantics across engines such as vLLM/SGLang; keep engine-specific options and lifecycle details in engine adapters.
- **Backend**: keep common training, scoring, and auxiliary-model contracts consistent across backends; document real capability differences rather than adding silent no-ops.
- **Algorithm**: common model, sampler, loss, and infrastructure mechanisms must not depend on a single GRPO/PPO/distillation recipe.
- **Scale**: derive placement from `parallel_spec` / `DeviceMesh`; support distributed policy and auxiliary components without hard-coded single-rank assumptions or full-weight aggregation through a driver.

### infra and Component Boundaries

- Ray access belongs to infra and the server deployment/launcher/pool runtime. Model, sampler, rollout, loss, metric, processor, and template domain code must not import Ray or manipulate RayHelper/WorkerPool/resource pools.
- Infra is generic: no business-type dispatch, hard-coded business method names, or engine-specific request state. It manages communication, worker lifecycle, routing, and execution mechanics.
- Declare replicas, execution groups, control channels, mutual exclusion, and sticky routing through `@remote_class` / `@remote_function` and deployment specifications. Callers initialize with `twinkle.initialize`, call component methods, and pass results onward.
- Do not hide infra coupling behind duck typing or proxy inspection such as `_actors`. Nonblocking behavior and transport decisions belong in declarations, not environment-dependent branches in component method bodies.
- Component domain logic should remain directly usable without infra where the component contract allows it. Removing a remote decorator must not remove the domain behavior. This is a component-level property, not a claim that swift dev RL supports local deployment.
- In remote deployments, methods that need the real worker instance or engine state must use the proper remote decorator; the driver proxy does not run the worker constructor. This does not prohibit direct calls in supported non-remote component usage. Do not use driver-side patches or module introspection to configure worker behavior.
- Remote configuration crosses boundaries as serializable specifications, names, or scalars. Preserve explicit payload and return-type contracts across local, Ray, and client/server use.

### Control, Data, and State Ownership

- Policy versions, admission, backpressure, and lifecycle orchestration belong in the control layer; reusable sampling and multi-turn computation remain version-independent.
- RPC bookkeeping belongs to infra; episode/messages/tool state belongs to rollout/driver; real engine request state and futures belong to sampler. Do not confuse these ownership domains.
- Avoid materializing large token data or aggregating full weights on coordination drivers. Use declared transport and distributed transfer mechanisms.
- When integrating with swift dev RL, respect its `mode='ray'` deployment and ObjectRef-retaining `StreamingDriver`; do not invent a local RL baseline. Core twinkle component direct-use support is a separate capability.

### Eight Canonical Designs

Explain each complete design within three sentences. Identify the affected descriptions before implementation and verify them afterward; an explanation requiring special-case chains is a reason to reconsider the design.

1. **Asynchronous sampling**: a dataloader supplies samples, multi-turn rollout owns repeated interactions, and asynchronous sampling is managed within its owning component behind a reusable interface.
2. **Parallelism**: each component manages its own parallelism without depending on another component's layout internals.
3. **Environment**: a base interface with interchangeable subclasses supports multiple environments and harnesses.
4. **Model**: expose training behavior as a coherent model abstraction; delegate specialized work to strategy, processor, template, and other components so the model does not grow without bound.
5. **twinkle/swift**: twinkle provides stable reusable components; swift owns rapidly changing business logic and model integration through public extension contracts.
6. **Input/output**: use explicit trajectory / InputFeature contracts and appropriate ModelOutput or RolloutState types to enable predictable composition and webui integration.
7. **infra**: worker management is generic and invisible to component domain logic.
8. **Recipe**: consumer recipes and cookbook examples compose components with minimal conversion logic, leaving load balancing to infra and common mechanics to their owners.

### Public APIs for Customizable Loops

Lower-level components must expose sufficient public operations for users to write and customize training loops. Keep cookbook examples readable, runnable, able to report metrics, and able to save checkpoints; do not require callers to depend on private helpers or an opaque all-in-one runner.

Ordering pseudocode only; use current public APIs and explicit synchronization contracts:

```text
prepare_cluster
build_dataloader
for data in dataloader:
    sampler.sample
    ref.forward_only
    model.forward_backward
    model.clip_and_step
```

If an essential step is private, expose an appropriately scoped public API in its owner. Prefer repairing the existing mechanism to adding another method/class; new structure must be necessary, reusable where appropriate, and simpler than the available in-place fix.

## 4. Implementation and Code Quality

- Use the `swift-twinkle-dev` skill to write and review code. Install it with `curl -fsSL https://www.modelscope.cn/skills/install.sh | bash -s -- swift/swift-twinkle-dev`.
- Write and obtain confirmation on a plan before non-trivial features or refactors: scope, external contracts, invariants, component ownership, reuse, trade-offs, and acceptance criteria.
- Read and implement by file group. Keep a durable progress record for multi-step tasks; do not repeatedly reread the whole repository before making changes.
- During production-code authoring, do not add, modify, or run tests or temporary behavioral probes unless explicitly requested or included in the authorized regression task. At the end, run AST checks, `py_compile`, and `pyflakes` for changed Python files.
- Adversarially inspect both design and completed code: derive counterexamples and check reuse, side effects, serialization, and compatibility. Execute runtime-dependent checks only in an authorized verification phase.
- Fix root causes, not symptoms. Do not weaken assertions, skip real regressions, add silent fallbacks, or conceal unsupported behavior. A skip is valid only for an explicitly documented unsupported case or an inapplicable oracle, with its reason recorded; it is not PASS. A genuinely local fix must be justified by the mechanism and ownership boundary.
- User-provided options must take effect or produce an explicit error/warning with the reason and supported alternative. Do not silently ignore a dead parameter.
- Define defaults once in the owning type. Normalize genuinely optional objects at the boundary and access owned typed interfaces directly; use `getattr` only for dynamic/optional interfaces, not to hide typos.
- Keep edits surgical: no unrelated refactoring, formatting, or deletion of pre-existing dead code. Remove imports or helpers made unused by your own change.
- Use four-space Python indentation, snake_case names, and PascalCase classes. Write modified comments/docstrings in English, keep ordinary explanatory comments to two lines or fewer, preserve useful diagrams and `TODO` / `noqa` / `type: ignore`.
- Deliver complete work or list unfinished items. Distinguish implementation completed, static checks passed, runtime verification pending, and runtime verification passed.

## 5. Review and Verification

- Review functionality, design, and performance adversarially. When tooling supports it, dispatch non-overlapping subtasks in parallel in the same turn; disclose unavailable coverage rather than presenting a partial review as complete.
- Inspect the actual affected chain vertically and peer implementations horizontally. For training: entry point → data → training → storage. Check corresponding transformers/Megatron, strategy, and client/server paths where the changed contract crosses them.
- Verify subagent findings against source evidence. Conclusions are approve / approve after changes / do not approve / insufficient evidence; state the strongest argument against approval.
- In the shared IDE/qodercli workflow, qodercli tests and fixes its own product defects and the IDE reviews/coordinates. Do not invent a transfer of ownership; explicit user instructions determine the assigned task.
- Testing rules below apply in an authorized testing phase, not automatically during implementation. Before submission, fulfill the contribution test gates or report the submission as blocked.
- Before writing tests, create `case | input | expected | failure it kills`. Derive cases from actual parsing, branching, tensor dtype/device/shape/grad, RNG ordering, versions, and optional-dependency behavior.
- Use an independent oracle and reverse-verify regression tests: removing/reversing the fix must fail, restoring it must pass. Use test-local controls without altering the shared product working tree; if no safe control is available, mark reverse verification pending. Do not mock away the changed path or substitute degenerate parameters that skip it.
- Reuse existing tests and parameterize related cases. Do not add test cases unless they are necessary; every case you add must be reliable and concise. Keep PR-tier tests small, CPU-only, and free of network/Ray/engine startup; schedule GPU, multi-rank, model-download, and live-service cases separately.
- Reload written config/checkpoints and assert the persisted state. Check numerical tolerances against an independent reference and explain their basis.
- A green smoke test or static check is not proof of full behavior. Runtime-verification claims require actual execution and evidence; unresolved checks remain pending.

## 6. Template, Protocol, and Documentation Contracts

- Keep shared encoding intents, exceptions, rendering, and truncation contracts in their common owner. Do not assume changing one consumer's encode implementation changes another independent implementation.
- Preserve documented public template/worker extension hooks. Do not introduce implicit dictionary-shape heuristics or business-specific imports into generic wire conversion.
- When format parity is in scope, use the model author's actual inference path as the oracle, not merely a present chat template. Fetch only small official metadata/tokenizer files; never download weights for format inspection.
- Compare token ids, give each semantic marker one owner, prefer existing template fields/narrow hooks, and cover multi-turn, consecutive user, generation prompts, multimodal, and tool dict/str/followup cases. Untested dimensions remain unverified. If the official inference path conflicts with the intended training contract, document the incompatibility rather than changing training semantics solely to make parity pass.
- In an IDE-managed workflow, template fixes assigned separately must not be taken over unless explicitly requested. This does not remove twinkle's responsibility for its own shared template contracts when that work is assigned.
- Update public API/component documentation and paired language versions within the authorized scope. Keep contribution and runtime claims factual; do not present pending verification as completed.

## 7. Shared Workspace and Git Safety

- Keep product changes uncommitted for review unless the user explicitly asks for a commit. Push, publish, create external resources, or send instructions externally only with separate authorization; one authorization does not cover later changes.
- Never overwrite/revert another session's in-flight edits. Stage explicit authorized paths; do not use `git add -A` or `git add .` in a shared checkout.
- Explicit paths do not resolve mixed ownership inside one file: inspect overlapping hunks and stage only authorized changes, or report that ownership is unresolved.
- Do not stage generated pid/log files, source snapshots, or sibling-repository symbolic links merely to make status clean.
- Fetch before a push, check ahead/behind and remote movement, and verify references afterward. Do not rewrite another session's unpushed commits; merge a diverged shared regression repository rather than rebasing its history.
- Do not treat a follow-up question or “continue” as new authorization for externally visible writes. Human contribution and PR gates remain in force.

## 8. Long-Running Jobs and Reporting

- Launch commands expected to exceed 30 seconds in the background, log their status, register task/completion signal/follow-up action, and continue independent work. Select idle GPUs and avoid contention with existing Ray clusters; do not wait with `sleep N; tail`.
- Preserve failures from every required step and pipeline. A final `echo "EXIT=$?"` only reports the preceding command. Install failure handling before a Bash workload:

```bash
set -euo pipefail
trap 'rc=$?; printf "EXIT=%s\n" "$rc"; exit "$rc"' EXIT
```

- Wait for required child jobs and propagate their statuses. Handle expected failures explicitly; never swallow a required failure with `|| true`. Conditional contexts require deliberate error handling.
- A zero exit code alone is insufficient: required assertions, summaries, metrics, and artifacts must satisfy acceptance criteria. Missing terminal evidence is pending/interrupted, never PASS.
- Report results, evidence, and incomplete items concisely, using standard engineering/LLM terminology and real symbols. Explain mechanism → trigger → consequence; do not output exploration logs or invent facts.
- In the shared IDE workflow, reply in Chinese by default and lead with a one-sentence conclusion; retain established terms such as token, logits, checkpoint, and forward/backward in English.
