"""Task generators for every area in RL_TASK_CATALOGUE.md, RL_FINETUNING_GUIDE.md, and AI Tutor live services."""

from qwen_rl.generator.jobs.ai_tutor_live import generate_ai_tutor_live_tasks
from qwen_rl.generator.jobs.all_domains import DOMAIN_SCENARIOS, generate_all_domains_tasks
from qwen_rl.generator.jobs.core_skills import generate_core_skill_tasks
from qwen_rl.generator.jobs.derivations import generate_derivation_tasks
from qwen_rl.generator.jobs.explanation import EXPLANATION_QUALITIES, generate_explanation_tasks
from qwen_rl.generator.jobs.joined import generate_joined_tasks
from qwen_rl.generator.jobs.narration import generate_narration_tasks
from qwen_rl.generator.jobs.studio_editing import generate_studio_editing_tasks
from qwen_rl.generator.jobs.studio_planning import generate_studio_planning_tasks
from qwen_rl.generator.jobs.teaching_chat import generate_teaching_chat_tasks, generate_whiteboard_tasks
from qwen_rl.generator.jobs.visuals_films import (
    WIDGET_SHAPES,
    generate_film_tasks,
    generate_visual_film_tasks,
    generate_widget_tasks,
)

__all__ = [
    "DOMAIN_SCENARIOS",
    "EXPLANATION_QUALITIES",
    "WIDGET_SHAPES",
    "generate_ai_tutor_live_tasks",
    "generate_all_domains_tasks",
    "generate_core_skill_tasks",
    "generate_derivation_tasks",
    "generate_explanation_tasks",
    "generate_film_tasks",
    "generate_joined_tasks",
    "generate_narration_tasks",
    "generate_studio_editing_tasks",
    "generate_studio_planning_tasks",
    "generate_teaching_chat_tasks",
    "generate_visual_film_tasks",
    "generate_whiteboard_tasks",
    "generate_widget_tasks",
]
