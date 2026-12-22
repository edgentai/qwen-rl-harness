"""Runs the training backend on mlx-lm's real `qwen4_moe` code (tiny, random weights).

The mocked tests cannot see a wrong layer name, a Metal kernel without a gradient or a cache that
is changed by accident. These can. They need Apple Silicon and mlx-lm with Qwen4 support
(see setup_studio.sh) and are skipped elsewhere.
"""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp", reason="mlx-lm without Qwen4 support")
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from qwen_rl.config import TrainConfig  # noqa: E402
from qwen_rl.train import mlx_backend as B  # noqa: E402
from qwen_rl.train.gspo import RolloutRecord  # noqa: E402

CLOSE = 500


def tiny_qwen4(seed: int = 0):
    mx.random.seed(seed)
    args = qwen4_exp.ModelArgs(
        model_type="qwen4_moe",
        text_config=dict(
            hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            vocab_size=512, rms_norm_eps=1e-6, full_attention_interval=4, num_experts=8, num_experts_per_tok=2,
            moe_intermediate_size=64, shared_expert_intermediate_size=64, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
            hc_count=4, hc_lowrank=64, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32,
            indexer_budget=8, indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=101,
            ple_embed_dim=128, ple_layer_ids=[2], eos_token_id=1, output_gate_type="sigmoid",
            rope_parameters={"rope_theta": 1e7, "partial_rotary_factor": 0.25},
        ),
    )
    model = qwen4_exp.Model(args)
    nn.quantize(model, 32, 4, class_predicate=lambda p, m: hasattr(m, "to_quantized") and not p.endswith("mlp.gate"))
    model.eval()
    mx.eval(model.parameters())
    return model


class Tok:
    eos_token_ids = {1}

    def apply_chat_template(self, messages, **kw):
        self.kwargs = kw
        return [3, 4] + [10 + ord(c) % 400 for c in messages[0]["content"]] + [5]

    def encode(self, text, **_):
        return [CLOSE, 501] if text.startswith("</think>") else [10 + ord(c) % 400 for c in text]

    def decode(self, ids, **_):
        return " ".join(str(i) for i in ids)


@pytest.fixture
def backend(monkeypatch):
    import mlx_lm

    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (tiny_qwen4(), Tok()))
    cfg = TrainConfig()
    cfg.lora.rank, cfg.rl.piece_size = 4, 64
    cfg.model.thinking_budget_tokens, cfg.model.max_new_tokens = 6, 20
    b = B.MLXQLoRABackend(cfg)
    b.info = b.load()
    return b


def rec(b, prompt, resp, reward, own=None):
    return RolloutRecord(
        task_id="t", family="f", job="j", prompt_ids=prompt, response_ids=resp,
        assistant_mask=own or [1] * len(resp), old_logprobs=b._no_grad_sequence_logprobs(prompt, resp, 64).tolist(),
        failed_turn_mask=[0] * len(resp), reward=reward, gate=1,
    )


def lora(b):
    return {k: np.array(v) for k, v in tree_flatten(b.model.trainable_parameters())}


def grads(b, *, piece, ckpt, prompt, resp):
    """Gradients that train_round hands to the optimizer."""
    got = {}

    class Spy:
        state = {}
        learning_rate = 0.0

        def update(self, model, g):
            got.update({k: np.array(v) for k, v in tree_flatten(g)})

    old, b.optimizer = b.optimizer, Spy()
    b.cfg.rl.piece_size, b.cfg.rl.grad_checkpointing, b.cfg.rl.grad_clip_norm = piece, ckpt, 1e9
    out = b.train_round([[rec(b, prompt, resp, 1.0), rec(b, prompt, resp[::-1], 0.0)]], lr=1e-3)
    b.optimizer = old
    assert out["updated"], out
    return got


PROMPT, RESP = list(range(20, 45)), [(7 * i) % 300 + 20 for i in range(40)]


def test_every_target_key_reaches_real_layers(backend):
    per_key = backend.info["lora_modules_per_key"]
    assert per_key["self_attn.q_proj"] == 2 and per_key["linear_attn.in_proj_qkv"] == 6
    assert per_key["mlp.shared_expert.up_proj"] == 8
    assert backend.info["lora_modules_trainable"] == sum(per_key.values())
    assert backend.info["patched_ngram_modules"] == ["model.layers.1.ple"]


def test_a_wrong_target_key_is_refused(backend):
    with pytest.raises(ValueError, match="in_proj_qkvz"):
        B.check_lora_targets(backend.model, ["linear_attn.in_proj_qkvz"])


def test_checkpointing_does_not_change_the_gradient(backend):
    b = backend
    # lora_b starts at zero, which would hide lora_a's gradient
    b.model.update(nn.utils.tree_map(lambda x: x + 0.01, b.model.trainable_parameters()))
    before = lora(b)
    plain = grads(b, piece=64, ckpt=False, prompt=PROMPT, resp=RESP)
    ck = grads(b, piece=64, ckpt=True, prompt=PROMPT, resp=RESP)
    assert plain.keys() == ck.keys() and len(plain) == len(before)
    for k in plain:
        np.testing.assert_allclose(ck[k], plain[k], rtol=1e-3, atol=1e-5, err_msg=k)
    assert all(np.abs(v).max() > 0 for v in ck.values()), "a LoRA layer receives no gradient"
    after = lora(b)
    assert all(np.array_equal(before[k], after[k]) for k in before)
    assert not b.model.training


def test_learning_in_pieces_points_the_same_way(backend):
    b = backend
    b.model.update(nn.utils.tree_map(lambda x: x + 0.01, b.model.trainable_parameters()))
    full = grads(b, piece=64, ckpt=True, prompt=PROMPT, resp=RESP)
    cut = grads(b, piece=16, ckpt=True, prompt=PROMPT, resp=RESP)
    a, c = (np.concatenate([g[k].ravel() for k in sorted(full)]) for g in (full, cut))
    # Not identical: a piece does not send gradients into the pieces before it.
    assert float(a @ c / (np.linalg.norm(a) * np.linalg.norm(c))) > 0.8


def test_logprobs_do_not_depend_on_piece_size(backend):
    a = backend._no_grad_sequence_logprobs(PROMPT, RESP, 64)
    c = backend._no_grad_sequence_logprobs(PROMPT, RESP, 7)
    np.testing.assert_allclose(a, c, atol=2e-2)


def test_group_generation_records_the_logprobs_the_learner_sees(backend):
    b = backend
    outs = b.generate_group("hello there", 3)
    assert len({tuple(o["response_ids"]) for o in outs}) > 1
    for o in outs:
        assert o["prompt_ids"][:2] == [3, 4], "the prompt must go through the chat template"
        again = b._no_grad_sequence_logprobs(o["prompt_ids"], o["response_ids"], 64)
        np.testing.assert_allclose(o["old_logprobs"], again, atol=5e-2)
    assert b.tokenizer.kwargs["reasoning_effort"] == "high"


def test_thinking_budget_closes_the_thought_and_is_not_trained_on(backend):
    for o in backend.generate_group("budget", 2):
        ids, own = o["response_ids"], o["model_wrote"]
        if o["thinking_cut"]:
            i = own.index(0)
            assert ids[i:i + 2] == [CLOSE, 501] and i == 6 and own[i:i + 2] == [0, 0]
        assert o["thinking_tokens"] <= 7
        assert len(ids) == len(own) == len(o["old_logprobs"]) <= 20


def test_training_moves_probability_to_the_rewarded_answer(backend):
    b = backend
    good, bad = RESP, RESP[::-1]
    def gap():
        return float(b._no_grad_sequence_logprobs(PROMPT, good, 64).mean() - b._no_grad_sequence_logprobs(PROMPT, bad, 64).mean())
    start = gap()
    for _ in range(6):
        out = b.train_round([[rec(b, PROMPT, good, 1.0), rec(b, PROMPT, bad, 0.0)]], lr=3e-3)
    assert gap() > start + 0.1
    assert out["policy_shift_after_update"] > 0


def test_guidance_moves_the_student_toward_the_guided_answer(backend):
    b = backend
    b.cfg.rl.guidance_lambda = 0.5
    bad = rec(b, PROMPT, RESP, 0.0)
    bad.guidance_note, bad.teacher_prefix_ids, bad.failed_turn_mask = "do it", PROMPT + [300, 301, 302], [1] * len(RESP)
    tg = []
    for _ in range(8):
        # both answers fail, so guidance is the only signal
        bad.old_logprobs = b._no_grad_sequence_logprobs(PROMPT, RESP, 64).tolist()
        out = b.train_round([[bad, rec(b, PROMPT, RESP[::-1], 0.0)]], lr=3e-3)
        tg.append(out["tg_loss"])
    assert out["tg_tokens"] == len(RESP) and tg[-1] < tg[0] * 0.8


def test_the_router_and_the_base_stay_frozen(backend):
    names = [k for k, _ in tree_flatten(backend.model.trainable_parameters())]
    assert names and all(k.endswith(("lora_a", "lora_b")) for k in names)
    assert not any(k.rsplit(".", 1)[0].endswith("mlp.gate") or "ngram" in k for k in names)


def test_the_whole_loop_with_a_judge_and_a_resume(backend, tmp_path):
    """Real model code, real cache, the model leaves memory for the judge and comes back, then a second run resumes."""
    from qwen_rl.rewards.judge import OpenPairwiseJudge
    from qwen_rl.train.loop import RLTrainingLoop

    b, cfg = backend, backend.cfg
    cfg.rl.rollouts_per_task, cfg.rl.tasks_per_round, cfg.rl.max_rounds, cfg.rl.guidance_lambda = 3, 2, 2, 0.05
    cfg.ops.checkpoint_dir, cfg.ops.results_dir = str(tmp_path / "c"), str(tmp_path / "r")
    cfg.ops.min_answer_diversity, cfg.ops.max_swap_growth_mb, cfg.rewards.judge_calibrated = 0.0, 1e9, True
    b._stop_ids = lambda: set(range(1, 60))  # the tiny model never learned to stop
    src = {"title": "t", "author": "a", "url": "u", "licence": "MIT", "version": "1", "book_id": "b"}
    tasks = [{"id": f"t{i}", "family": "explanation", "job": "A6_closing", "prompt": f"say {i}", "hidden": {"lo": 0, "hi": 99}, "source": src} for i in range(3)]
    calls = []

    def verdict(prompt):
        assert b.model is None, "the trained model must be out of memory while the judge runs"
        calls.append(1)
        return '{"winner": "%s"}' % "AB"[len(calls) // 2 % 2]

    judge = OpenPairwiseJudge("mistral-small", verdict, calibrated=True)
    kw = dict(judge_scorer=judge, baseline_answers={t["id"]: "base" for t in tasks})
    out = RLTrainingLoop(cfg, b, tasks, tasks[:1], **kw).run()
    assert out["state"]["round"] == 2 and calls
    out = RLTrainingLoop(cfg, b, tasks, tasks[:1], **kw).run(resume=True, max_rounds_override=3)
    assert out["state"]["round"] == 3
    assert (tmp_path / "c" / "round_0003" / "optimizer.safetensors").exists()

    from qwen_rl.train.loop import RLTrainingLoop as Loop
    with pytest.raises(ValueError, match="calibrated judge"):
        Loop(cfg, b, tasks).run()


def test_adapter_and_optimizer_survive_a_reload_and_load_in_mlx_lm(backend, tmp_path):
    from mlx_lm.tuner.utils import load_adapters

    b = backend
    b.train_round([[rec(b, PROMPT, RESP, 1.0), rec(b, PROMPT, RESP[::-1], 0.0)]], lr=3e-3)
    b.save_adapter(tmp_path)
    want, step = b._no_grad_sequence_logprobs(PROMPT, RESP, 64), int(b.optimizer.state["step"])
    served = load_adapters(tiny_qwen4(), str(tmp_path))
    served.eval()

    b.load(adapter_path=tmp_path)
    np.testing.assert_allclose(b._no_grad_sequence_logprobs(PROMPT, RESP, 64), want, atol=1e-3)
    assert int(b.optimizer.state["step"]) == step
    b.model = served
    np.testing.assert_allclose(b._no_grad_sequence_logprobs(PROMPT, RESP, 64), want, atol=1e-3)
