import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from dataset.fss_refinement_dataset import FSSRefinementDataset

from util.confusion_matrix import save_validation_confusion_matrix
from util.full_resolution_evaluation import evaluate_full_resolution


class SegmentEchoModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_shapes = []

    def forward(self, image, segment):
        self.input_shapes.append(tuple(image.shape[-2:]))
        return {"pred_224": ((segment + 1) / 2) * 0.8}


class FullResolutionEvaluationTests(unittest.TestCase):
    def _create_validation_data(self, root):
        ground_truth_root = root / "ground_truth"
        segment_root = root / "segments"
        image_size = (240, 232)
        image_array = np.full((image_size[1], image_size[0], 3), 120, dtype=np.uint8)
        samples = []

        for class_index, class_name in enumerate(("Brush", "Burr", "Cast")):
            gt_folder = ground_truth_root / class_name
            segment_folder = segment_root / class_name
            gt_folder.mkdir(parents=True)
            segment_folder.mkdir(parents=True)
            image_path = gt_folder / "000000000001.jpg"
            segment_path = segment_folder / "000000000001.png"
            target_path = gt_folder / "000000000001.png"
            Image.fromarray(image_array).save(image_path)

            mask = np.zeros(image_array.shape[:2], dtype=np.uint8)
            top = class_index * 30 + 10
            mask[top:top + 15, 20:35] = 255
            Image.fromarray(mask).save(segment_path)
            Image.fromarray(mask).save(target_path)
            samples.append(
                (image_path, segment_path, target_path, class_name, image_path.stem)
            )

        return ground_truth_root, segment_root, samples

    def test_validation_inputs_full_image_without_cropping(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            ground_truth_root, segment_root, samples = self._create_validation_data(root)
            dataset = FSSRefinementDataset(
                ground_truth_root,
                segment_root,
                augment=True,
                preserve_resolution=True,
            )
            model = SegmentEchoModel()
            metrics = evaluate_full_resolution(
                model,
                samples,
                torch.device("cpu"),
                augmentation=dataset.augment_full_resolution,
            )

        self.assertEqual(model.input_shapes, [(232, 240)] * 3)
        self.assertEqual(metrics["intersection"], 3 * 15 * 15)
        self.assertEqual(metrics["union"], 3 * 15 * 15)
        self.assertEqual(metrics["confusion_matrix"][0, 0], 240 * 232 - 3 * 15 * 15)
        for class_index in range(1, 4):
            self.assertEqual(metrics["confusion_matrix"][class_index, class_index], 15 * 15)

    def test_validation_dataset_keeps_original_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            ground_truth_root, segment_root, _ = self._create_validation_data(root)
            dataset = FSSRefinementDataset(
                ground_truth_root,
                segment_root,
                augment=True,
                preserve_resolution=True,
            )
            image, _, _ = dataset[0]

        self.assertEqual(tuple(image.shape[-2:]), (232, 240))

    def test_full_resolution_augmentation_keeps_masks_aligned_and_native_size(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            ground_truth_root, segment_root, samples = self._create_validation_data(root)
            dataset = FSSRefinementDataset(
                ground_truth_root,
                segment_root,
                augment=True,
                preserve_resolution=True,
            )
            image_path, segment_path, target_path, class_name, _ = samples[0]
            with Image.open(image_path) as source:
                image = np.asarray(source.convert("RGB"))
            with Image.open(segment_path) as source:
                mask = np.asarray(source.convert("L")) > 0
            with Image.open(target_path) as source:
                target = np.asarray(source.convert("L")) > 0

            augmented_image, segments, targets = dataset.augment_full_resolution(
                image,
                {class_name: mask},
                {class_name: target},
            )

        self.assertEqual(augmented_image.shape, image.shape)
        self.assertEqual(segments[class_name].shape, mask.shape)
        np.testing.assert_array_equal(segments[class_name], targets[class_name])

    def test_confusion_report_records_full_resolution_validation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            matrix = np.diag([100, 20, 30, 40])
            save_validation_confusion_matrix(
                matrix,
                output_dir,
                best_iteration=500,
                best_iou=0.8,
                validation_image_ids=["000000000001"],
                validation_class_image_pairs=3,
            )
            report = json.loads((output_dir / "confusion_matrix.json").read_text())

        self.assertEqual(report["output_resolution"], "original image resolution")
        self.assertEqual(
            report["inference_method"],
            "single full-resolution input per image and class",
        )
        self.assertEqual(report["best_validation_iou_full_resolution"], 0.8)
        self.assertEqual(report["counts"], matrix.tolist())


if __name__ == "__main__":
    unittest.main()
