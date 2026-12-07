"""Resume generator prompts."""

from app.prompts.resume_generator.v1 import (
    SYSTEM_RESUME_GENERATOR,
    SYSTEM_RESUME_REPAIR,
    build_resume_generator_prompts,
    build_resume_repair_prompts,
)

__all__ = [
    "SYSTEM_RESUME_GENERATOR",
    "SYSTEM_RESUME_REPAIR",
    "build_resume_generator_prompts",
    "build_resume_repair_prompts",
]
