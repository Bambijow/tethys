---
specs_dir: docs/engineering/specs
plans_dir: docs/engineering/plans
solutions_dir: docs/solutions
tracker: github
base_branch: main
max_parallel_workers: 3
max_cycles: 3
learning_policy: conditional
token_profile: efficient
output_style: standard
quality_profile: standard
result_cache_policy: read-only
execution_mode: delegated-control-plane
orchestrator_product_writes: forbidden
implementation_policy: workers-only
task_review_policy: cross-provider-in-hybrid
post_pr_policy: manual
model_selection: ask-once
model_policy: gemini-heavy
orchestrator_model: gemini-4-neon-medium
autopilot_runner: auto
claude_models:
  fast: haiku
  standard: sonnet
  deep: claude-opus-5-5
gemini_models:
  economy: gemini-4-hydrogen-low
  standard: gemini-4-neon-medium
  deep: gemini-4-neon-high
  frontier: gemini-4-carbon-high
allow_gemini_default_model: false
gemini_frontier_policy: escalation-or-exceptional
capability_routing: enabled
capability_preflight: live
gemini_mcp_policy: required-only
web_comp_policy: auto
gemini_capabilities:
  - blender
  - godot
  - playwright
claude_capabilities: []
hybrid_review_policy: opposite-provider
context_max_bytes: 12288
budget:
  max_cycles: 3
  max_worker_dispatches: 10
  max_gemini_dispatches: 12
  max_review_dispatches: 14
  max_model_escalations: 3
  max_pr_repair_cycles: 3
risk_policy:
  auth: high
  permissions: high
  billing: high
  destructive_migration: critical
  persistence: high
  concurrency: high
  public_api: medium
human_gate:
  - destructive_migration
  - privilege_change
  - breaking_external_contract
  - production_config
gemini_bin: agy
ponytail: preferred
test_commands: []
check_commands: []
arch_commands: []
ui_commands: []
verification_catalog: []
---
