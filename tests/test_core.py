import unittest

import torch

from tilapia_align import Projector, TilapiaAlign
from tilapia_align.pretrain import pretrain
from tilapia_align.regions import box_masks, pool_region, score_region
from tilapia_align.training import evaluate, fit, metrics, objective, training_weights


def features(n=4):
    batch = {key: torch.randn(n, 1024) for key in ("full", "crop", "pooled")}
    batch.update(
        parts=torch.randn(n, 7, 2048),
        mask=torch.ones(n, 7, dtype=torch.bool),
        grid=torch.randn(n, 16, 1024),
        valid=torch.ones(n, 16, dtype=torch.bool),
    )
    return batch


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)

    def test_missing_text_and_padding(self):
        model = TilapiaAlign().eval()
        batch = features()
        batch["mask"][0] = False
        batch["valid"][:, -2:] = False
        out = model(batch)
        self.assertTrue(torch.equal(out.logits[0], out.visual_logits[0]))
        self.assertFalse(out.gates[0].any())
        self.assertFalse(out.attention[:, :, -2:].any())
        torch.testing.assert_close(out.attention.sum(-1), batch["mask"].float())
        batch["grid"][:, -2:] = 500
        batch["roi"] = torch.randn(4, 2, 1024)
        torch.testing.assert_close(out.logits, model(batch).logits)

    def test_region_geometry(self):
        box = [0.125, 0, 0.375, 0.25]
        area, negatives = box_masks(4, 4, box)
        self.assertEqual(area.tolist(), [0.5, 0.5] + [0.0] * 14)
        self.assertEqual(int(negatives.sum()), 14)
        patches = torch.arange(16).float().unsqueeze(1)
        self.assertAlmostEqual(pool_region(patches, area).item(), 0.5)
        self.assertEqual(score_region(torch.ones(16) / 16, 4, 4, box), (1 / 16, True))
        _, nearby = box_masks(8, 8, [0, 0, 0.125, 0.125])
        self.assertTrue(nearby[3])
        self.assertFalse(nearby[4])

    def test_sparse_loss(self):
        model = TilapiaAlign()
        batch = features()
        batch["align"] = torch.zeros(4, 2, dtype=torch.bool)
        batch["negative"] = torch.zeros(4, 2, 16, dtype=torch.bool)
        batch["roi"] = torch.zeros(4, 2, 1024)
        self.assertEqual(model(batch).region_loss.item(), 0.0)
        batch["align"][0, 0] = True
        batch["negative"][0, 0, 1] = True
        batch["roi"][0, 0] = batch["grid"][0, 1]
        out = model(batch)
        self.assertAlmostEqual(out.region_loss.item(), 0.1, places=5)
        objective(out, torch.arange(4), torch.ones(4)).backward()
        for layer in [model.mapper.net[0], model.fusion.gate[0], model.vision[0], model.head]:
            self.assertGreater(float(layer.weight.grad.norm()), 0)

    def test_group_metrics(self):
        labels = torch.tensor([0, 0, 1])
        groups = ["a", "a", "b"]
        weights = training_weights(labels, groups)
        torch.testing.assert_close(weights, torch.tensor([0.75, 0.75, 1.5]))
        scores = metrics(labels, torch.tensor([0, 1, 1]), groups, 2)
        self.assertAlmostEqual(scores["accuracy"], 2 / 3)
        self.assertAlmostEqual(scores["group_f1"], (2 / 3 + 0.8) / 2)

    def test_training_api(self):
        general = {"language": torch.randn(4, 2048), "visual": torch.randn(4, 1024)}
        fish = {
            "language": torch.randn(4, 2048),
            "visual": torch.randn(4, 1024),
            "regions": torch.randn(4, 2, 1024),
            "parts": torch.randn(4, 7, 2048),
        }
        mapper = Projector()
        pretrain(mapper, general, fish, epochs=1)
        torch.testing.assert_close(mapper.language_center, general["language"].mean(0))
        model = TilapiaAlign()
        model.mapper.load_state_dict(mapper.state_dict())
        train = (features(), torch.arange(4), list("abcd"))
        val = (features(), torch.arange(4), list("efgh"))
        with self.assertRaises(ValueError):
            fit(model, train, train, seed=1)
        best = fit(model, train, val, seed=1, epochs=2)
        self.assertEqual(best["group_f1"], evaluate(model, val)["group_f1"])
