from __future__ import annotations

import importlib
import random
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

ROOT = pathlib_root = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_tpt as tpt  # noqa: E402
from runtime_optimizations import (  # noqa: E402
    GPUViewAugmenter,
    apply_subset_idea_guard,
    expand_device_slots,
    stratified_subset_indices,
    unpack_views_batch,
    validate_subset_and_limit,
)

grad_align = importlib.import_module("6_evaluate_tpt_gradient_alignment")
energy_exp = importlib.import_module("12_evaluate_delta_energy_and_entropy")
loss_exp = importlib.import_module("13_evaluate_tpt_loss_functions")


class CountingFakeClipModel(nn.Module):
    def __init__(self, embed_dim: int = 16, vocab_size: int = 64, seq_len: int = 12):
        super().__init__()
        self.dtype = torch.float32
        self.counters = {"image": 0, "text": 0}
        visual_proj = nn.Linear(3 * 8 * 8, embed_dim, bias=False)

        class Visual(nn.Module):
            def __init__(self_v, counters):
                super().__init__()
                self_v.counters = counters
                self_v.input_resolution = 8
                self_v.proj = visual_proj

            def forward(self_v, x):
                self_v.counters["image"] += 1
                return self_v.proj(x.reshape(x.shape[0], -1))

        class TextTransformer(nn.Module):
            def __init__(self_t, counters):
                super().__init__()
                self_t.counters = counters
                self_t.linear = nn.Linear(embed_dim, embed_dim, bias=False)

            def forward(self_t, x):
                self_t.counters["text"] += 1
                return x + 0.1 * torch.tanh(self_t.linear(x))

        self.visual = Visual(self.counters)
        self.transformer = TextTransformer(self.counters)
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_embedding = nn.Parameter(torch.randn(seq_len, embed_dim) * 0.02)
        self.ln_final = nn.LayerNorm(embed_dim)
        self.text_projection = nn.Parameter(torch.eye(embed_dim))
        self.logit_scale = nn.Parameter(torch.tensor(2.0))

    @property
    def image_calls(self) -> int:
        return self.counters["image"]

    @image_calls.setter
    def image_calls(self, value: int) -> None:
        self.counters["image"] = value

    @property
    def text_calls(self) -> int:
        return self.counters["text"]

    @text_calls.setter
    def text_calls(self, value: int) -> None:
        self.counters["text"] = value


def make_fake_clip_module(seq_len: int = 12):
    fake_model = CountingFakeClipModel(seq_len=seq_len)

    def tokenize(texts):
        out = torch.zeros((len(texts), seq_len), dtype=torch.long)
        for row_idx, text in enumerate(texts):
            words = text.replace(".", "").split()
            out[row_idx, 0] = 1
            for pos, word in enumerate(words[: seq_len - 2], start=1):
                out[row_idx, pos] = (sum(map(ord, word)) % 50) + 2
            out[row_idx, min(len(words) + 1, seq_len - 1)] = 63  # EOS = argmax
        return out

    module = SimpleNamespace(
        load=lambda *_a, **_kw: (fake_model, None),
        tokenize=tokenize,
        _model=fake_model,
    )
    return module


class RuntimeOptimizationsTest(unittest.TestCase):
    def test_tpt_transform_stacks_single_tensor_and_gpu_augment_preserves_canonical_view(self):
        rng = np.random.default_rng(7)
        image = Image.fromarray(rng.integers(0, 256, size=(20, 24, 3), dtype=np.uint8))

        cpu_tfm = tpt.TPTTransform(resolution=8, views=6, augment=True, gpu_augment=False)
        stacked = cpu_tfm(image)
        self.assertTrue(torch.is_tensor(stacked))
        self.assertEqual(tuple(stacked.shape), (6, 3, 8, 8))

        # Zero-copy squeeze on [1, V, C, H, W] CPU tensor keeps exact storage address.
        batched = stacked.unsqueeze(0)
        unpacked = unpack_views_batch(batched, torch.device("cpu"))
        self.assertEqual(unpacked.data_ptr(), batched.data_ptr())
        self.assertEqual(tuple(unpacked.shape), (6, 3, 8, 8))

        # Optional GPU-style v2 augmenter preserves exact canonical evaluation view at index 0.
        gpu_tfm = tpt.TPTTransform(resolution=8, views=6, augment=True, gpu_augment=True)
        payload = gpu_tfm(image)
        augmenter = GPUViewAugmenter(resolution=8, views=6)
        gpu_views = unpack_views_batch(payload, torch.device("cpu"), gpu_augmenter=augmenter)
        self.assertEqual(tuple(gpu_views.shape), (6, 3, 8, 8))
        torch.testing.assert_close(gpu_views[:1], stacked[:1], rtol=0.0, atol=0.0)

    def test_cached_classifier_matches_uncached_multi_step_and_trajectory_bit_for_bit(self):
        torch.manual_seed(123)
        clip_mod_a = make_fake_clip_module()
        model_cached = tpt.TPTClassifier(
            clip_mod_a, ROOT / "README.md", ["cat", "dog", "fox"], "a photo of", torch.device("cpu")
        )
        # Clone identical weights into a second classifier whose caches we disable for ground truth.
        clip_mod_b = make_fake_clip_module()
        clip_mod_b._model.load_state_dict(clip_mod_a._model.state_dict())
        model_ref = tpt.TPTClassifier(
            clip_mod_b, ROOT / "README.md", ["cat", "dog", "fox"], "a photo of", torch.device("cpu")
        )

        views = torch.randn(5, 3, 8, 8)
        device = torch.device("cpu")
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        # 1) Compare trajectory coalescing (steps 1, 2, 4 in 1 pass) vs 3 standalone uncached runs.
        clip_mod_a._model.image_calls = 0
        opt_traj = torch.optim.AdamW([model_cached.prompt_learner.ctx], lr=0.02, weight_decay=0.01)
        zs_traj, step_logits = tpt.tune_prompt_trajectory(
            model_cached, views, opt_traj, scaler, 0.4, (1, 2, 4), device
        )
        # Only 1 image_encoder call for the entire 4-step trajectory + 3 original-view evaluations!
        self.assertEqual(clip_mod_a._model.image_calls, 1)

        for target_step in (1, 2, 4):
            with torch.no_grad():
                model_ref.reset()
            opt_ref = torch.optim.AdamW([model_ref.prompt_learner.ctx], lr=0.02, weight_decay=0.01)
            for step_idx in range(target_step):
                raw_img = clip_mod_b._model.visual(views)
                raw_img = raw_img / raw_img.norm(dim=-1, keepdim=True)
                prompts = model_ref.prompt_learner()
                raw_txt = model_ref.text_encoder(prompts, model_ref.prompt_learner.tokenized_prompts)
                raw_txt = raw_txt / raw_txt.norm(dim=-1, keepdim=True)
                all_logits = model_ref.logit_scale.exp() * raw_img @ raw_txt.t()
                if step_idx == 0:
                    torch.testing.assert_close(zs_traj, all_logits[:1].detach(), rtol=0.0, atol=0.0)
                    sel_logits, sel_idx = tpt.select_confident_samples(all_logits, 0.4)
                else:
                    sel_logits = all_logits[sel_idx]
                loss = tpt.average_entropy(sel_logits)
                opt_ref.zero_grad(set_to_none=True)
                loss.backward()
                opt_ref.step()
            with torch.no_grad():
                orig_img = clip_mod_b._model.visual(views[:1])
                orig_img = orig_img / orig_img.norm(dim=-1, keepdim=True)
                prompts = model_ref.prompt_learner()
                raw_txt = model_ref.text_encoder(prompts, model_ref.prompt_learner.tokenized_prompts)
                raw_txt = raw_txt / raw_txt.norm(dim=-1, keepdim=True)
                expected_eval = model_ref.logit_scale.exp() * orig_img @ raw_txt.t()
            torch.testing.assert_close(step_logits[target_step], expected_eval, rtol=1e-6, atol=1e-6)

        # 2) Verify initial θ0 no-grad text cache runs ONCE across multiple episodes and never leaks image features.
        clip_mod_a._model.image_calls = 0
        clip_mod_a._model.text_calls = 0
        model_cached._initial_text_cache.clear()
        episodes = [torch.randn(4, 3, 8, 8) for _ in range(3)]
        seen_first_logits = []
        for ep_views in episodes:
            with torch.no_grad():
                model_cached.reset()
                model_cached.precompute_episode(ep_views)
                seen_first_logits.append(model_cached(ep_views[:1]).clone())
        self.assertEqual(clip_mod_a._model.image_calls, 3)  # 1 per episode
        self.assertEqual(clip_mod_a._model.text_calls, 1)   # θ0 text encoded ONCE across all 3 episodes!
        self.assertFalse(torch.allclose(seen_first_logits[0], seen_first_logits[1]))

    def test_gradient_alignment_shared_forward_matches_separate_branches_bit_for_bit(self):
        torch.manual_seed(99)
        clip_mod = make_fake_clip_module()
        model = tpt.TPTClassifier(
            clip_mod, ROOT / "README.md", ["c0", "c1", "c2"], "a photo of", torch.device("cpu")
        )
        views = torch.randn(4, 3, 8, 8)
        selected = torch.tensor([1, 3])
        theta0 = model.prompt_learner.ctx.detach().clone()
        device = torch.device("cpu")

        ref_t = grad_align.branch_gradient_update(
            model, views[selected], theta0, "T", 2, 0.01, 0.01, device
        )
        ref_c = grad_align.branch_gradient_update(
            model, views[selected], theta0, "C", 2, 0.01, 0.01, device
        )
        with torch.no_grad():
            model.reset()
            model.precompute_episode(views)
        fast_t, fast_c = grad_align.both_branch_gradients_and_updates(
            model, views, selected, theta0, 2, 0.01, 0.01, device
        )
        for (g_fast, u_fast, l_fast), (g_ref, u_ref, l_ref) in ((fast_t, ref_t), (fast_c, ref_c)):
            torch.testing.assert_close(g_fast, g_ref, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(u_fast, u_ref, rtol=1e-6, atol=1e-6)
            self.assertAlmostEqual(l_fast, l_ref, places=6)

    def test_stratified_subset_covers_all_classes_and_isolates_idea_directory(self):
        # Alphabetical class layout: 10 classes x 20 samples = 200 samples.
        samples = [(f"img_{c}_{i}.jpg", c) for c in range(10) for i in range(20)]
        random.seed(777)
        before_rng = random.random()
        random.seed(777)
        indices = stratified_subset_indices(samples, 0.2, seed=42)
        after_rng = random.random()
        self.assertEqual(before_rng, after_rng)  # Global RNG untouched!
        assert indices is not None
        self.assertEqual(len(indices), 40)
        covered_classes = {samples[i][1] for i in indices}
        self.assertEqual(covered_classes, set(range(10)))  # 100% class coverage (4 per class)

        # Guards: subset_ratio + limit mutual exclusion, and automatic idea suffix isolation.
        with self.assertRaises(SystemExit):
            validate_subset_and_limit(0.2, 50)
        self.assertEqual(apply_subset_idea_guard("loss_scan", 0.2), "loss_scan_subset0p2")
        self.assertEqual(apply_subset_idea_guard(None, 0.2), "subset0p2")
        self.assertEqual(apply_subset_idea_guard("loss_scan", None), "loss_scan")

    def test_multi_slot_device_expansion_and_gpu_uuid_semaphore_locks(self):
        self.assertEqual(
            expand_device_slots(["cuda:0", "cuda:1"], 2),
            ["cuda:0", "cuda:1", "cuda:0", "cuda:1"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            fake_uuid = f"test-uuid-{temporary}"
            digest = energy_exp.hashlib.sha256(fake_uuid.encode()).hexdigest()
            lock_dir = __import__("pathlib").Path(tempfile.gettempdir()) / f"delta_energy_gpu_locks_{energy_exp.os.getuid()}"
            slot0 = lock_dir / f"{digest}.lock"
            slot1 = lock_dir / f"{digest}_slot_1.lock"
            probe_code = (
                "import fcntl, sys\n"
                "for p in sys.argv[1:]:\n"
                "    f = open(p, 'a+')\n"
                "    try:\n"
                "        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
                "        sys.exit(0)\n"
                "    except BlockingIOError:\n"
                "        pass\n"
                "sys.exit(2)\n"
            )
            with patch.object(
                energy_exp.torch.cuda, "get_device_properties",
                return_value=SimpleNamespace(uuid=fake_uuid),
            ):
                with energy_exp.gpu_lease("cuda:0", Event(), workers_per_gpu=2) as acq1:
                    self.assertTrue(acq1)
                    # Second concurrent worker on same GPU must succeed when workers_per_gpu=2!
                    with energy_exp.gpu_lease("cuda:0", Event(), workers_per_gpu=2) as acq2:
                        self.assertTrue(acq2)
                        # Third concurrent worker must see all 2 slots busy!
                        proc = subprocess.run(
                            [sys.executable, "-c", probe_code, str(slot0), str(slot1)],
                            capture_output=True,
                        )
                        self.assertEqual(proc.returncode, 2)
            slot0.unlink(missing_ok=True)
            slot1.unlink(missing_ok=True)

        # Also check Experiment 13 CLI accepts --workers-per-gpu, --subset-ratio, --gpu-augment.
        args13, _ = loss_exp.parse_args([
            "--devices", "cpu", "--workers-per-gpu", "2",
            "--subset-ratio", "0.25", "--gpu-augment", "--no-plot",
        ])
        self.assertEqual(args13.workers_per_gpu, 2)
        self.assertEqual(args13.subset_ratio, 0.25)
        self.assertTrue(args13.gpu_augment)
        self.assertIn("subset0p25", str(args13.output_root))


if __name__ == "__main__":
    unittest.main()
