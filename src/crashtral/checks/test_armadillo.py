"""Executable checks of §3.2–3.3, Appendices A–B, and Tables 5 and 6. No real test split."""

import random
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from crashtral.schema import Mesh, Sample, PARAM_DIM
from crashtral.armadillo.config import load
from crashtral.armadillo.geometry import dual, connector_map
from crashtral.armadillo.adapter import prepare, features, deformable_route
from crashtral.armadillo.fields import Norm, body, valid_shells, augment, regular_frames
from crashtral.armadillo.model import Armadillo
from crashtral.armadillo.attention import rotary
from crashtral.armadillo.decoder import rotate, motion
from crashtral.armadillo.connectors import connector_inputs
from crashtral.armadillo.objective import losses, fitted, unique_pairs
from crashtral.armadillo.optim import groups, make_optim, multiplier
from crashtral.armadillo.trial import check_release, validate, step_batch

torch.set_num_threads(1)


def synthetic(config):
    """Appendix A.2 and Fig. 19. Two separated sheets, two rigid links and one rigid tool."""
    points, faces, parts, node_parts = [], [], [], []
    for label, height, count in [(1, 0.0, 4), (3, 1.0, 2), (2, 3.0, 2)]:
        offset = len(points)
        for row in range(count):
            for column in range(count):
                points.append([float(column), float(row), height])
                node_parts.append(label)
        for row in range(count - 1):
            for column in range(count - 1):
                first = offset + row * count + column
                faces.append([first, first + 1, first + 1 + count, first + count])
                parts.append(label)
    positions = torch.tensor(points)
    labels = torch.tensor(parts)
    members = torch.tensor([[0, 16], [5, 19]])
    material = torch.where(labels == 2, 3, 1)
    mesh = Mesh(
        positions,
        torch.tensor(faces),
        labels,
        torch.ones(len(faces)),
        torch.tensor(node_parts),
        material,
        members,
        torch.tensor(node_parts)[members],
        "synthetic",
    )
    targets = dict(
        displacement=torch.zeros_like(positions),
        von_mises=torch.zeros(len(faces)),
        plastic_strain=torch.zeros(len(faces)),
    )
    sample = Sample(mesh, torch.zeros(PARAM_DIM), torch.tensor(0.5), targets)
    norm = Norm(
        torch.zeros(3, 3), torch.ones(3), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]), config
    )
    return sample, norm, prepare(mesh, config)


class Verification(unittest.TestCase):
    """§3.2–3.3. Small shapes allow testing even the CPU backward path."""

    def setUp(self):
        """Table 5. Deliberately change all major dimensions through the resolved settings."""
        torch.manual_seed(7)
        self.config = dict(
            load(),
            width=48,
            heads=3,
            head_width=16,
            depth=3,
            exchange_after=1,
            part_depth=2,
            part_ff=64,
            ff=80,
            patch_size=3,
            element_width=17,
            connector_width=48,
            connector_heads=3,
        )
        self.sample, self.stats, self.route = synthetic(self.config)
        self.mesh = self.sample.mesh
        self.model = Armadillo(self.config)

    def test_01_presets(self):
        """Table 5. Published columns and rounded totals, computed entirely on meta."""
        with torch.device("meta"):
            for name, width, layers, heads, channels, separate, millions in [
                ("paper-S", 256, 12, 4, 128, False, 29),
                ("paper-M", 1024, 11, 16, 256, True, 358),
                ("lite-5M", 160, 5, 5, 56, False, 5),
                ("lite-29M", 352, 10, 11, 64, False, 29),
            ]:
                config = load(name)
                model = Armadillo(config)
                self.assertEqual(
                    tuple(
                        config[k] for k in ("width", "depth", "heads", "element_width", "separate_solid")
                    ),
                    (width, layers, heads, channels, separate),
                )
                total = sum(p.numel() for p in model.parameters())
                trunk = sum(p.numel() for p in model.backbone.trunk.parameters())
                self.assertEqual(round(total / 1e6), millions)
                if name.startswith("paper"):
                    self.assertEqual(
                        [
                            config[k]
                            for k in (
                                "head_width",
                                "part_depth",
                                "patch_size",
                                "exchange_after",
                                "checkpointing",
                            )
                        ],
                        [64, 5, 128, 6, False],
                    )
                    self.assertAlmostEqual(trunk / 1e6, config["reported_trunk_m"], delta=0.15)
                print(name, total, trunk)

    def test_02_geodesic(self):
        """Algorithm 1. Contiguity, K, deterministic ordering and midpoint cost."""
        graph = dual(self.mesh.coords.numpy(), self.mesh.shells.numpy(), self.mesh.part_id.numpy())
        self.assertAlmostEqual(graph[0, 1], 1.0)
        owner = self.route["element_patch"]
        for patch in owner.unique():
            ids = torch.where(owner == patch)[0].numpy()
            self.assertLessEqual(len(ids), 3)
            self.assertEqual(connected_components(graph[ids][:, ids], directed=False)[0], 1)
            self.assertEqual(self.mesh.part_id[ids].unique().numel(), 1)
        self.assertEqual(len(self.route["slots"].unique()), len(owner))
        torch.testing.assert_close(prepare(self.mesh, self.config)["slots"], self.route["slots"])
        with self.assertRaises(ValueError):
            prepare(self.mesh, dict(self.config, patch_token_limit=1))

    def test_03_features(self):
        """§3.2. Four different finite corner distances, ordered projection and same-part LIIF."""
        feature, _, _, _ = features(self.mesh, self.route, self.config)
        torch.testing.assert_close(feature[:, 3:16:4] * 100, self.route["barrier"][self.mesh.shells])
        self.assertAlmostEqual(float(self.route["barrier"][0]), 3.0)
        self.assertAlmostEqual(float(self.route["barrier"][3]), 13**0.5, places=5)
        neighbor = self.route["neighbors"]
        self.assertEqual(neighbor.size(1), 4)
        mask = self.route["weights"] > 0
        parts = self.route["patch_part"][neighbor]
        self.assertTrue((parts == parts[:, :1])[mask].all())
        torch.testing.assert_close(self.route["weights"].sum(1), torch.ones(len(feature)))
        tokenizer = self.model.backbone.tokenizer
        slots = torch.zeros(len(self.route["patch_part"]) * 3, 17)
        slots[self.route["slots"]] = tokenizer.embed(feature)
        torch.testing.assert_close(tokenizer(feature, self.route), tokenizer.project(slots.view(-1, 51)))

    def test_04_normalization(self):
        """Appendix A.1. Time-varying statistics, asinh, inverse, and invalid clock."""
        self.stats.mu[1] = torch.tensor([1.0, -2.0, 3.0])
        self.stats.s[1] = 3
        targets = self.sample.targets
        targets["plastic_strain"][0] = 0.001
        encoded = self.stats.normalize(targets, self.sample.time)
        self.assertAlmostEqual(float(encoded["plastic_strain"][0]), np.arcsinh(1), 6)
        torch.testing.assert_close(encoded["displacement"][0], -self.stats.mu[1] / 3)
        torch.testing.assert_close(self.stats.physical(encoded, self.sample.time), targets)
        self.assertEqual(
            regular_frames(torch.tensor([0.0, 0.5, 1.0, 1.11]), self.config).tolist(),
            [False, True, True, False],
        )
        with self.assertRaises(ValueError):
            self.stats.at(torch.tensor(0.14))

    def test_05_five_terms(self):
        """Eqs. (7)–(9). One corner error, two diagonals, inactive and rigid outliers."""
        active = torch.zeros(len(self.mesh.shells))
        active[0] = active[-1] = 1
        self.sample.targets["active"] = active
        prediction = {key: torch.zeros_like(value) for key, value in self.sample.targets.items()}
        prediction["residual"] = torch.ones_like(self.mesh.coords)
        prediction["displacement"][0, 0] = 1.0
        prediction["displacement"][-1] = 1e5
        prediction["von_mises"].fill_(1e6)
        prediction["plastic_strain"].fill_(1e6)
        prediction["von_mises"][0] = 2.0
        prediction["plastic_strain"][0] = 3.0
        self.assertEqual(len(unique_pairs(self.mesh.shells[:2])), 11)
        value, terms = losses(self.sample, prediction, self.stats, self.route)
        expected = dict(displacement=1 / 60, residual=1.0, edge=0.5, von_mises=4.0, plastic_strain=9.0)
        for key, result in expected.items():
            self.assertAlmostEqual(float(terms[key]), result, 6)
        self.assertAlmostEqual(float(value), 1 / 60 + 1 + 15 + 0.036 * 4 + 0.054 * 9, 5)
        active.zero_()
        _, empty = losses(self.sample, prediction, self.stats, self.route)
        self.assertTrue(
            all(float(empty[field]) == 0 for field in ("edge", "von_mises", "plastic_strain"))
        )

    def test_06_kabsch(self):
        """Eq. (8). Known rotation with translation fits exactly, stretch leaves a residual."""
        coords = self.mesh.coords
        target = (
            coords[:, [1, 0, 2]] * torch.tensor([1.0, -1.0, 1.0])
            + torch.tensor([1.0, 2.0, -4.0])
            - coords
        )
        torch.testing.assert_close(fitted(coords, target, self.route), target, rtol=0, atol=1e-6)
        self.assertGreater(float((fitted(coords, coords, self.route) - coords).norm()), 0.1)

    def test_07_rotation(self):
        """Eq. (3). Independent heads, bounded unit response, identity and constant smoothing."""
        self.assertIsNot(self.model.decoder.part_motion, self.model.decoder.patch_motion)
        radii = torch.tensor([10.0, 1000.0])
        arms = torch.tensor([[10.0, 0.0, 0.0], [1000.0, 0.0, 0.0]])
        logits = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        result = rotate(arms, logits, torch.tensor(0.1), radii, 1.0)
        torch.testing.assert_close(result[:, 1], torch.tensor([0.1, 0.1]), atol=1e-5, rtol=1e-4)
        route = self.route
        count = len(route["patch_part"])
        part = torch.zeros(len(route["part_centers"]), 6)
        patch = torch.zeros(count, 6)
        patch[:, 0] = 1.0
        rigid, quad = motion(
            self.mesh.coords, route, part, patch, torch.zeros(count, 30), torch.tensor(1.0), 1.0
        )
        torch.testing.assert_close(rigid[:, 0], torch.ones(len(rigid)))
        self.assertEqual(torch.count_nonzero(quad), 0)
        same = route["patch_part"][:, None] == route["patch_part"]
        self.assertFalse(route["smooth"][~same].any())

    def test_08_rope(self):
        """§3.2. Simultaneous translation preserves attention logits across all three axes."""
        query, key = torch.randn(2, 3, 5, 32)
        coords = torch.randn(5, 3)
        products = []
        for location in (coords, coords + torch.tensor([3.0, -1.0, 5.0])):
            products.append(
                rotary(query, location, [8, 2048]) @ rotary(key, location, [8, 2048]).transpose(-1, -2)
            )
        torch.testing.assert_close(*products, atol=1e-5, rtol=1e-5)

    def test_09_connectors(self):
        """Tables 1–2 and Fig. 19. Supplied vs missing weld fields, member presence and global zero init."""
        host = features(self.mesh, self.route, self.config)[-1]
        properties = torch.full((2, 22), float("nan"))
        properties[0, 8] = 5.0
        details = dict(properties=properties, kinds=torch.tensor([1, 0]))
        inputs = connector_inputs(self.mesh, self.route, host, self.config, details)
        member, attached, descriptor = inputs[:3]
        self.assertEqual(member.shape, (2, 2, 20))
        self.assertEqual(descriptor.shape, (2, 44))
        self.assertAlmostEqual(float(descriptor[0, 8]), 0.5)
        self.assertEqual(descriptor[:, 30].tolist(), [1.0, 0.0])
        attached[0, 1] = False
        condition = torch.zeros(48)
        connector = self.model.backbone.connector
        original = connector(inputs, condition)[0]
        member[0, 1] = 1e6
        torch.testing.assert_close(connector(inputs, condition)[0], original)
        for exchange in self.model.backbone.exchanges:
            self.assertFalse(exchange.global_read.output.weight.any())
            self.assertFalse(exchange.global_write.output.weight.any())

    def test_10_nearest(self):
        """Fig. 19c. A long connector is read near its endpoint, outside 30 mm there is no update."""
        centers = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]])
        members = np.arange(6).reshape(3, 2)
        positions = np.array([[x, 0.0, 0.0] for x in (1, 100, 2, 4, 6, 7)])
        _, nearest, present = connector_map(
            centers, positions, members, np.arange(6), np.zeros(6, int), 1, self.config
        )
        self.assertEqual(nearest[0].tolist(), [0, 1])
        self.assertFalse(present[1].any())
        elements = torch.randn(2, 17)
        route = dict(present=torch.tensor(present), nearest=torch.tensor(nearest))
        read = self.model.decoder.nearby(elements, torch.randn(3, 48), route)
        torch.testing.assert_close(elements[1], read[1])
        self.assertFalse(torch.equal(elements[0], read[0]))

    def test_11_incidence(self):
        """§3.2. Incident element mean plus a node's own feature projection."""
        node = features(self.mesh, self.route, self.config)[1]
        elements = torch.randn(len(self.mesh.shells), 17)
        decoded = self.model.decoder.node_features(elements, self.mesh.shells, node)
        torch.testing.assert_close(
            decoded[1], elements[:2].mean(0) + self.model.decoder.node_input(node)[1]
        )

    def test_12_augmentation(self):
        """Table 6. Seeded mirror and yaw act on both geometry and vector labels."""
        self.sample.targets["displacement"][1] = torch.tensor([1.0, 2.0, 3.0])
        augmented, rotation = augment(self.sample, random.Random(4), "E03", self.config)
        self.assertLess(torch.linalg.det(rotation), 0.0)
        self.assertGreater(abs(rotation[0, 1]), 0.0)
        self.assertLess(abs(rotation[0, 1]), 0.035)
        torch.testing.assert_close(augmented.mesh.coords @ rotation, self.mesh.coords)
        torch.testing.assert_close(
            augmented.targets["displacement"] @ rotation, self.sample.targets["displacement"]
        )
        self.assertEqual(augmented.mesh.shells[0].tolist(), [0, 4, 5, 1])

    def test_13_optimizer(self):
        """Table 6. Optimizer disjointness, real Muon+AdamW step, WSD endpoints and ablation switch."""
        partitions = groups(self.model)
        self.assertEqual(sum(map(len, partitions)), len(set(self.model.parameters())))
        self.assertTrue(all(len(group) > 0 for group in partitions))
        optimizers = make_optim(self.model, self.config)
        self.assertEqual(len(optimizers), 2)
        for step, value in ((1, 0.01), (30, 1.0), (800, 1.0), (1600, 0.1)):
            self.assertAlmostEqual(multiplier(step, 1600, self.config), value)
        previous = self.model.backbone.trunk[0].attention.query.weight.detach().clone()
        report = step_batch(
            self.model,
            optimizers,
            [(self.sample, self.route, None)],
            self.stats,
            self.config["loss"],
            1,
            1600,
        )
        self.assertTrue(np.isfinite(report["preclip_norm"]))
        self.assertFalse(torch.equal(previous, self.model.backbone.trunk[0].attention.query.weight))
        self.config["optimizer"]["matrix"] = "adamw"
        self.assertEqual(len(make_optim(self.model, self.config)), 1)

    def test_14_transfer(self):
        """Transfer experiment. Strict restore of only the backbone and retention of the fresh heads."""
        other = Armadillo(self.config)
        original = {k: v.clone() for k, v in other.decoder.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backbone.pt"
            self.model.save_transfer(path)
            other.load_backbone(path, freeze=True)
        torch.testing.assert_close(other.backbone.state_dict(), self.model.backbone.state_dict())
        torch.testing.assert_close(other.decoder.state_dict(), original)
        self.assertFalse(any(p.requires_grad for p in other.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in other.decoder.parameters()))

    def test_15_mask_and_gradients(self):
        """Eq. (3), Eq. (7), Appendix B. Rigid removal and gradients through every readout."""
        compact = deformable_route(self.mesh, self.route, self.config)
        self.assertEqual(len(compact["part_centers"]), 2)
        self.assertEqual(body(self.mesh, self.config).sum(), 20)
        self.assertEqual(valid_shells(self.mesh, None, self.config).sum(), 10)
        result = self.model(self.sample, self.stats, self.route)
        self.assertEqual(result["displacement"].shape, (24, 3))
        self.assertEqual(result["von_mises"].shape, (11,))
        torch.testing.assert_close(
            result["displacement"], result["rigid"] + result["u_quad"] + 0.1 * result["h"]
        )
        value, _ = losses(self.sample, result, self.stats, self.route)
        value.backward()
        for layer in [
            self.model.decoder.node_input,
            self.model.decoder.unpack,
            self.model.decoder.part_motion,
            self.model.decoder.patch_motion,
            self.model.backbone.feedback[0],
            self.model.decoder.nearby.output,
            self.model.backbone.exchanges[1].local_read.output,
        ]:
            self.assertTrue(layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0)

    def test_16_hold(self):
        """Table 6 diagnostic guard. Reject independent cases for fitting or selection."""

        class Independent:
            """Appendix D. No data are accessed."""

            split = "test"

        with self.assertRaises(ValueError):
            Norm.fit(Independent(), self.config)
        with self.assertRaises(ValueError):
            validate({}, Independent(), self.stats, None)
        with self.assertRaises(RuntimeError):
            check_release({"hold": True})

    def test_17_mixed(self):
        """§3.1 and Table 5. Tri/quad shells, tet/hex solids and padded incidence."""
        from crashtral.armadillo.mixed import MixedMesh

        mesh = self.mesh
        config = dict(self.config, separate_solid=True)
        cells = [
            [0, 1, 5],
            [0, 5, 4],
            [16, 17, 19, 18],
            [0, 1, 4, 16],
            [1, 4, 5, 16],
            [0, 1, 5, 4, 16, 17, 19, 18],
            [20, 21, 23, 22],
        ]
        padded = torch.tensor([row + [-1] * (8 - len(row)) for row in cells])
        solid = torch.tensor([False, False, False, True, True, True, False])
        mixed = MixedMesh(
            **{
                **vars(mesh),
                "part_id": torch.tensor([1, 1, 3, 5, 5, 6, 2]),
                "shells": padded,
                "solid": solid,
                "material_id": torch.tensor([1, 1, 1, 1, 1, 1, 3]),
                "thickness": torch.ones(7),
            }
        )
        route = prepare(mixed, config)
        self.assertEqual(route["element_patch"][3], route["element_patch"][4])
        self.assertTrue((route["edge_pairs"] >= 0).all())
        self.assertEqual(len(route["edge_pairs"]), 28)
        self.assertEqual(valid_shells(mixed, None, config).sum(), 3)
        self.assertEqual(body(mixed, config).sum(), 8)
        element = features(mixed, route, config)[0]
        self.assertEqual(element[0, 12:32].abs().sum(), 0.0)
        self.assertTrue(element[0, :4].abs().sum() > 0)
        sample = replace(
            self.sample,
            mesh=mixed,
            targets=dict(
                displacement=torch.zeros_like(mixed.coords),
                von_mises=torch.zeros(7),
                plastic_strain=torch.zeros(7),
            ),
        )
        sample.targets["von_mises"][solid] = float("nan")
        augmented, rotation = augment(sample, random.Random(4), "E04", config)
        self.assertTrue(torch.equal(augmented.mesh.shells < 0, padded < 0))
        model = Armadillo(config)
        result = model(augmented, self.stats, route, rotation)
        self.assertEqual(result["von_mises"][solid].abs().sum(), 0.0)
        loss, _ = losses(augmented, result, self.stats, route, rotation)
        loss.backward()
        for layer in [
            model.backbone.tokenizer.project,
            model.backbone.solid_tokenizer.project,
            model.decoder.solid_unpack,
        ]:
            self.assertTrue(layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
