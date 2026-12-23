"""Typed YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class ModelConfig:
    id: str = "mlx-community/Qwen4-35B-A3B-4bit"
    reasoning_effort: str = "high"        # off | low | high | xhigh (the model's own chat-template setting)
    thinking_budget_tokens: int = 6000    # after this many thinking tokens the harness closes </think>
    max_new_tokens: int = 8000
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20                       # the model's own generation_config


@dataclass
class LoRAConfig:
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    freeze_ngram_table: bool = True
    freeze_router: bool = True
    upper_layers_only: Optional[int] = None
    target_keys: list[str] = field(default_factory=lambda: [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    ])


@dataclass
class RLConfig:
    rollouts_per_task: int = 4
    tasks_per_round: int = 12
    updates_per_round: int = 1
    clip_eps: float = 0.2
    guidance_lambda: float = 0.0
    guidance_top_k: int = 20
    guidance_include_thinking: bool = True
    use_process_rewards: bool = False
    piece_size: int = 1024
    grad_checkpointing: bool = True
    learning_rate: float = 1e-5
    warmup_rounds: int = 5
    grad_clip_norm: float = 1.0
    max_rounds: int = 60


@dataclass
class RewardsConfig:
    efficiency_cap: float = 0.1
    process_cap: float = 0.05
    student_model_id: Optional[str] = None
    judge_model_id: Optional[str] = None
    judge_calibration_path: Optional[str] = None   # written by `qwen-rl calibrate-judge`; must say passed
    judge_calibrated: bool = False                 # set by the CLI after reading that file
    family_weights: dict[str, dict[str, float]] = field(default_factory=lambda: {
        "core_skills": {"code": 1.0, "student": 0.0, "judge": 0.0},
        "surgical_edit": {"code": 0.9, "student": 0.0, "judge": 0.1},
        "chapter_check": {"code": 0.9, "student": 0.0, "judge": 0.1},
        "toc": {"code": 0.6, "student": 0.0, "judge": 0.4},
        "analysis_plan": {"code": 0.6, "student": 0.0, "judge": 0.4},
        "derivation": {"code": 0.6, "student": 0.25, "judge": 0.15},
        "explanation": {"code": 0.3, "student": 0.4, "judge": 0.3},
        "all_domains": {"code": 0.3, "student": 0.4, "judge": 0.3},
        "ai_tutor_live": {"code": 0.8, "student": 0.0, "judge": 0.2},
        "rewrite": {"code": 0.3, "student": 0.4, "judge": 0.3},
        "teaching_chat": {"code": 0.3, "student": 0.4, "judge": 0.3},
        "narration": {"code": 0.5, "student": 0.2, "judge": 0.3},
        "widget": {"code": 0.6, "student": 0.0, "judge": 0.4},
        "film_plan": {"code": 0.6, "student": 0.0, "judge": 0.4},
        "film_code": {"code": 0.6, "student": 0.0, "judge": 0.4},
        "joined": {"code": 0.6, "student": 0.2, "judge": 0.2},
    })


@dataclass
class DataConfig:
    tasks_path: str = "tasks/pilot_open_v1_scored.jsonl"
    baseline_answers_path: Optional[str] = "results/stage1_baseline_rollouts.jsonl"
    allowed_families: list[str] = field(default_factory=lambda: [
        "explanation", "narration", "widget", "film_plan", "film_code", "teaching_chat", "core_skills", "rewrite", "surgical_edit", "analysis_plan", "derivation", "toc", "chapter_check"
    ])
    # None: train on the whole file, choosing jobs by their running pass rate (train/pool.py). No baseline sweep is needed.
    pass_rate_band: Optional[tuple[float, float]] = (0.2, 0.8)


@dataclass
class OpsConfig:
    checkpoint_dir: str = "checkpoints/run"
    results_dir: str = "results/run"
    save_every_round: bool = True
    eval_every_rounds: int = 5
    sample_inspect_count: int = 5
    max_metal_gb: float = 68.0
    max_swap_growth_mb: float = 1024.0
    max_kl_from_base: float = 0.50
    min_answer_diversity: float = 0.15
    tts_health_url: Optional[str] = None   # optional: a service on the same Mac to check before a round
    tts_launchd_label: Optional[str] = None
    training_window: Optional[str] = None


@dataclass
class TrainConfig:
    name: str = "pilot_a_gspo"
    variant: str = "A"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    rewards: RewardsConfig = field(default_factory=RewardsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    ops: OpsConfig = field(default_factory=OpsConfig)

    def validate(self) -> None:
        if self.rl.rollouts_per_task < 2:
            raise ValueError("rollouts_per_task (K) must be >= 2 for group advantage")
        if self.model.reasoning_effort not in ("off", "low", "high", "xhigh"):
            raise ValueError("model.reasoning_effort must be off, low, high or xhigh")
        if self.model.temperature != 1.0:
            raise ValueError("model.temperature must be 1.0: the learning ratio uses the untempered probabilities")
        if self.model.reasoning_effort != "off" and self.model.thinking_budget_tokens >= self.model.max_new_tokens:
            raise ValueError("thinking_budget_tokens must be below max_new_tokens, or there is no room for the answer")
        if self.lora.dropout:
            raise ValueError("lora.dropout must be 0: dropout would make the learned answer differ from the written one")
        if self.rl.clip_eps <= 0 or self.rl.clip_eps >= 1.0:
            raise ValueError("clip_eps must be in (0, 1)")
        if self.rl.guidance_lambda < 0 or self.rl.guidance_lambda > 0.5:
            raise ValueError("guidance_lambda should be in [0, 0.5] to avoid instability")
        if self.rl.piece_size < 16:
            raise ValueError("piece_size must be >= 16")
        if self.rewards.judge_model_id and not (self.rewards.judge_calibrated or self.rewards.judge_calibration_path):
            raise ValueError("Open judge cannot be enabled in training before mentor calibration (>=80% agreement)")
        if self.ops.max_metal_gb > 74.0:
            raise ValueError("max_metal_gb must stay safely below the ~77.8 GiB default Metal cap on M3 Ultra 96 GB")
        if self.rewards.process_cap > 0.05 + 1e-9:
            raise ValueError("process_cap must stay <= 0.05 so process rewards never outweigh correctness")
        if self.rewards.efficiency_cap > 0.1 + 1e-9:
            raise ValueError("efficiency_cap must stay <= 0.1 so brevity never overrides explanation quality")


def _merge(dc_cls, data: Optional[dict[str, Any]]):
    if not data:
        return dc_cls()
    unknown = set(data) - set(dc_cls.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown settings for {dc_cls.__name__}: {sorted(unknown)}")
    filtered = dict(data)
    if dc_cls is DataConfig and filtered.get("pass_rate_band"):
        filtered["pass_rate_band"] = tuple(filtered["pass_rate_band"])
    return dc_cls(**filtered)


def load_train_config(path: str | Path) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = TrainConfig(
        name=raw.get("name", "run"),
        variant=raw.get("variant", "A"),
        seed=int(raw.get("seed", 42)),
        model=_merge(ModelConfig, raw.get("model")),
        lora=_merge(LoRAConfig, raw.get("lora")),
        rl=_merge(RLConfig, raw.get("rl")),
        rewards=_merge(RewardsConfig, raw.get("rewards")),
        data=_merge(DataConfig, raw.get("data")),
        ops=_merge(OpsConfig, raw.get("ops")),
    )
    cfg.validate()
    return cfg
