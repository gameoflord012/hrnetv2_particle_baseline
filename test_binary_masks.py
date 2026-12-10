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
    augment_variant,
    random_rotate_scale,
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
            # Variant 0 (unaugmented 8x6 into 16x16) must keep 0, 1, and ignore padding 255 distinct.
            if i == 0:
                self.assertEqual(uniq, {0, 1, IGNORE_INDEX})

    def test_random_augmentation_preserves_valid_labels_and_scale(self):
        img = Image.new("RGB", (40, 30), (100, 120, 140))
        mask_arr = np.zeros((30, 40), dtype=np.uint8)
        mask_arr[5:25, 10:30] = 1
        mask = Image.fromarray(mask_arr, mode="L")

        # Variant 0 is identity.
        img0, mask0 = augment_variant(img, mask, 0)
        self.assertIs(img0, img)
        self.assertIs(mask0, mask)

        # Arbitrary-angle rotation fills exposed corners with IGNORE_INDEX (255) and keeps labels valid.
        rot_img, rot_mask = random_rotate_scale(img, mask, angle_range=(25.0, 35.0), scale_range=(1.0, 1.0))
        self.assertEqual(rot_img.size, (40, 30))
        self.assertEqual(rot_mask.size, (40, 30))
        rot_vals = set(np.unique(np.asarray(rot_mask)).tolist())
        self.assertIn(IGNORE_INDEX, rot_vals)
        self.assertTrue(rot_vals.issubset({0, 1, IGNORE_INDEX}))

        # Zoom-out + rotation keeps dimensions and valid labels with IGNORE_INDEX border.
        zo_img, zo_mask = random_rotate_scale(img, mask, angle_range=(-15.0, 15.0), scale_range=(0.85, 0.90))
        self.assertEqual(zo_img.size, (40, 30))
        self.assertEqual(zo_mask.size, (40, 30))
        zo_vals = set(np.unique(np.asarray(zo_mask)).tolist())
        self.assertIn(IGNORE_INDEX, zo_vals)
        self.assertTrue(zo_vals.issubset({0, 1, IGNORE_INDEX}))

        # Zoom-in without rotation stays inside valid image region with no stray labels.
        zi_img, zi_mask = random_rotate_scale(img, mask, angle_range=(0.0, 0.0), scale_range=(1.10, 1.15))
        self.assertEqual(zi_img.size, (40, 30))
        self.assertEqual(zi_mask.size, (40, 30))
        self.assertTrue(set(np.unique(np.asarray(zi_mask)).tolist()).issubset({0, 1}))

        # Translation (shift) preserves dimensions and marks exposed edges with IGNORE_INDEX.
        sh_img, sh_mask = random_rotate_scale(
            img, mask, angle_range=(0.0, 0.0), scale_range=(1.0, 1.0), shift_limit=0.2
        )
        self.assertEqual(sh_img.size, (40, 30))
        self.assertEqual(sh_mask.size, (40, 30))
        self.assertTrue(set(np.unique(np.asarray(sh_mask)).tolist()).issubset({0, 1, IGNORE_INDEX}))

        # Repeated random augmentations stay valid.
        for _ in range(20):
            aug_img, aug_mask = augment_variant(img, mask, 1)
            self.assertEqual(aug_img.size, aug_mask.size)
            vals = set(np.unique(np.asarray(aug_mask)).tolist())
            self.assertTrue(vals.issubset({0, 1, IGNORE_INDEX}))

        # Deterministic fixed9 mode produces repeatable valid outputs for all 0..8 variants.
        for n in range(9):
            a_img, a_mask = augment_variant(img, mask, n, aug_mode="fixed9")
            b_img, b_mask = augment_variant(img, mask, n, aug_mode="fixed9")
            self.assertEqual(a_img.size, a_mask.size)
            np.testing.assert_array_equal(np.asarray(a_img), np.asarray(b_img))
            np.testing.assert_array_equal(np.asarray(a_mask), np.asarray(b_mask))
            self.assertTrue(set(np.unique(np.asarray(a_mask)).tolist()).issubset({0, 1}))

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
