"""Regression checks for binary mask (0/255) loading, metrics, and split validation."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from data import (
    BACKGROUND_VALUE,
    BinaryMaskSource,
    IGNORE_INDEX,
    NUM_CLASSES,
    PARTICLE_VALUE,
    ParticleDataset,
)
from preview.metrics import accumulate_confmat, prediction_to_binary_mask, summarize
from train.split_utils import make_split as make_id_split
from train.train import CLASSES, CLASS_VALUES, make_split


class BinaryMaskTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images_dir = self.root / "images"
        self.masks_dir = self.root / "binary_masks"
        self.images_dir.mkdir()
        self.masks_dir.mkdir()
        for i in range(4):
            Image.new("RGB", (8, 6), (i * 20, 40, 60)).save(self.images_dir / f"img_{i:02d}.jpg")
        # Only create masks for the first 3 images; img_03 should be skipped.
        for i in range(3):
            mask = np.zeros((6, 8), dtype=np.uint8)
            mask[1:4, 2:6] = PARTICLE_VALUE
            Image.fromarray(mask, mode="L").save(self.masks_dir / f"img_{i:02d}.png")
        # Non-mask metadata file should be ignored cleanly.
        (self.masks_dir / "manifest.json").write_text("[]")

    def test_loading_mapping_letterbox_and_augment(self):
        source = BinaryMaskSource(self.images_dir, self.masks_dir)
        self.assertEqual(source.image_ids, ["img_00", "img_01", "img_02"])
        self.assertEqual(source.skipped, 1)

        raw = source.binary_mask("img_00")
        self.assertEqual(set(np.unique(raw).tolist()), {BACKGROUND_VALUE, PARTICLE_VALUE})

        sem = source.semantic_mask("img_00")
        self.assertEqual(set(np.unique(sem).tolist()), {0, 1})
        self.assertEqual(sem[0, 0], 0)
        self.assertEqual(sem[2, 3], 1)

        ds = ParticleDataset(source, size=16, augment=True)
        self.assertEqual(len(ds), 27)
        for i in range(9):
            x, y, _ = ds[i]
            self.assertEqual(tuple(x.shape), (3, 16, 16))
            self.assertEqual(tuple(y.shape), (16, 16))
            uniq = set(torch.unique(y).tolist())
            self.assertTrue(uniq.issubset({0, 1, IGNORE_INDEX}))
            # Non-square 8x6 input into 16x16 must keep 0, 1, and ignore padding 255 distinct.
            self.assertEqual(uniq, {0, 1, IGNORE_INDEX})

    def test_rejects_non_binary_mask_and_missing_image(self):
        bad_mask = np.zeros((6, 8), dtype=np.uint8)
        bad_mask[0, 0] = 128
        Image.fromarray(bad_mask, mode="L").save(self.masks_dir / "img_00.png")
        source = BinaryMaskSource(self.images_dir, self.masks_dir)
        with self.assertRaisesRegex(ValueError, "invalid pixel values"):
            source.binary_mask("img_00")

        orphan = np.zeros((6, 8), dtype=np.uint8)
        Image.fromarray(orphan, mode="L").save(self.masks_dir / "orphan.png")
        with self.assertRaisesRegex(FileNotFoundError, "Missing image"):
            BinaryMaskSource(self.images_dir, self.masks_dir)

    def test_split_and_fingerprint_change_detection(self):
        source = BinaryMaskSource(self.images_dir, self.masks_dir)
        train_ids, val_ids = make_split(source, self.root, 42, val_percent=20)
        self.assertFalse(set(train_ids) & set(val_ids))
        self.assertEqual(make_split(source, self.root, 99), (train_ids, val_ids))

        # Editing a binary mask invalidates the saved split fingerprint.
        edited = np.zeros((6, 8), dtype=np.uint8)
        edited[0:3, 0:4] = PARTICLE_VALUE
        Image.fromarray(edited, mode="L").save(self.masks_dir / "img_00.png")
        with self.assertRaisesRegex(ValueError, "Split does not match"):
            make_split(BinaryMaskSource(self.images_dir, self.masks_dir), self.root, 42, val_percent=20)

    def test_confusion_matrix_and_binary_output(self):
        self.assertEqual(NUM_CLASSES, 2)
        self.assertEqual(CLASSES, ["Background", "Particle"])
        self.assertEqual(CLASS_VALUES, [0, 255])

        cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
        # 2x2 pixels: (0,0)=bg correct, (0,1)=particle correct, (1,0)=FP, (1,1)=ignore
        logits = torch.tensor([[[
            [5.0, -5.0],
            [-5.0, 5.0],
        ], [
            [-5.0, 5.0],
            [5.0, -5.0],
        ]]])
        target = torch.tensor([[
            [0, 1],
            [0, IGNORE_INDEX],
        ]])
        accumulate_confmat(cm, logits, target)
        scores = summarize(cm)
        self.assertEqual(scores["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertEqual(scores["class_values"], {"Background": 0, "Particle": 255})
        self.assertAlmostEqual(scores["iou"]["Background"], 0.5)
        self.assertAlmostEqual(scores["iou"]["Particle"], 0.5)
        self.assertAlmostEqual(scores["particle_iou"], 0.5)
        self.assertAlmostEqual(scores["particle_pa"], 1.0)
        self.assertAlmostEqual(scores["miou"], 0.5)
        self.assertAlmostEqual(scores["mpa"], 0.75)

        pred = logits.argmax(1)[0].numpy()
        binary = prediction_to_binary_mask(pred)
        np.testing.assert_array_equal(binary, np.array([[0, 255], [255, 0]], dtype=np.uint8))

    def test_generic_split_supports_string_ids_and_fingerprint(self):
        ids = [f"image-{i:03d}" for i in range(10)]
        train_ids, val_ids = make_id_split(
            ids,
            self.root,
            seed=42,
            val_percent=20,
            source_fingerprint="dataset-v1",
        )
        self.assertEqual((len(train_ids), len(val_ids)), (8, 2))
        saved = json.loads((self.root / "split.json").read_text())
        self.assertEqual(saved["source_fingerprint"], "dataset-v1")
        self.assertEqual(
            make_id_split(
                ids,
                self.root,
                seed=999,
                val_percent=None,
                source_fingerprint="dataset-v1",
            ),
            (train_ids, val_ids),
        )


if __name__ == "__main__":
    unittest.main()
