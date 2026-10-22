"""LLM generation of strategy programs: prompts, extraction, auditing, saving."""

from capstrat.gen.audit import (
    VALID_MAX_REPAIR_FRAC,
    AuditReport,
    HiddenConstant,
    audit_program,
    contract_feedback,
    find_hidden_constants,
    find_unused_params,
)
from capstrat.gen.generate import (
    DEFAULT_MAX_ATTEMPTS,
    CheckResult,
    GenResult,
    check_program,
    extract_code,
    generate_many,
    generate_program,
    slugify,
)
from capstrat.gen.prompts import PROMPT_VERSION, build_prompt, default_example_path
from capstrat.gen.revise import REVISE_PROMPT_VERSION, build_revise_prompt, revise_program, revise_sample_index

__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "PROMPT_VERSION",
    "REVISE_PROMPT_VERSION",
    "VALID_MAX_REPAIR_FRAC",
    "AuditReport",
    "CheckResult",
    "GenResult",
    "HiddenConstant",
    "audit_program",
    "build_prompt",
    "build_revise_prompt",
    "check_program",
    "contract_feedback",
    "default_example_path",
    "extract_code",
    "find_hidden_constants",
    "find_unused_params",
    "generate_many",
    "generate_program",
    "revise_program",
    "revise_sample_index",
    "slugify",
]
