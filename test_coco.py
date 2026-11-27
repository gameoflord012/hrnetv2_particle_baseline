"""Regression checks for COCO decoding, label mapping and split validation."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from data import CocoSource, ParticleDataset
from split_utils import make_split as make_id_split
from train import make_split


class CocoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for i in range(4):
            Image.new('RGB', (8, 8)).save(self.root / f'{i}.png')
        self.record = {
            'images': [{'id': i, 'file_name': f'export/{i}.png', 'width': 8, 'height': 8}
                       for i in range(4)],
            'categories': [{'id': 7, 'name': 'Cast'}, {'id': 21, 'name': 'Burr'},
                           {'id': 30, 'name': 'Chip'}],
            'annotations': [self.ann(i + 1, i, 7, [[0, 0, 4, 0, 4, 4, 0, 4]])
                            for i in range(3)],
        }

    @staticmethod
    def ann(aid, image_id, category, segmentation):
        return dict(id=aid, image_id=image_id, category_id=category,
                    segmentation=segmentation, iscrowd=0)

    def source(self, background=True):
        path = self.root / 'instances_default.json'
        path.write_text(json.dumps(self.record))
        return CocoSource(path, self.root, background)

    def test_polygons_mapping_overlap_and_ignore(self):
        poly = [[2, 2, 6, 2, 6, 6, 2, 6]]
        self.record['annotations'] += [self.ann(10, 0, 21, poly),
                                       self.ann(11, 0, 7, [[0, 0, 4, 0, 4, 4, 0, 4]])]
        source = self.source()
        target = source.semantic_mask(0)
        self.assertEqual(target[0, 0], 3)  # Cast maps by name, not COCO ID.
        self.assertEqual(target[5, 5], 2)
        self.assertEqual(target[3, 3], 255)  # A later same-class instance cannot erase conflict.
        self.assertEqual(target[7, 7], 0)
        self.record['annotations'].reverse()
        np.testing.assert_array_equal(target, self.source().semantic_mask(0))
        self.assertEqual(self.source(False).semantic_mask(0)[7, 7], 255)
        self.assertEqual(source.image_ids, [0, 1, 2])  # Unannotated image excluded.
        ds = ParticleDataset(source, size=16, augment=True)
        self.assertEqual(len(ds), 27)
        for i in range(9):
            x, y, _ = ds[i]
            self.assertEqual(tuple(x.shape), (3, 16, 16))
            self.assertEqual(tuple(y.shape), (16, 16))

    def test_compressed_and_uncompressed_rle(self):
        binary = np.zeros((8, 8), dtype=np.uint8)
        binary[1:5, 2:6] = 1
        encoded = mask_utils.encode(np.asfortranarray(binary))
        encoded['counts'] = encoded['counts'].decode('ascii')
        counts, previous, length = [], 0, 0
        for value in binary.flatten(order='F'):
            if value != previous:
                counts.append(length)
                length, previous = 0, value
            length += 1
        counts.append(length)
        for segmentation in (encoded, {'size': [8, 8], 'counts': counts}):
            self.record['annotations'][0]['segmentation'] = segmentation
            np.testing.assert_array_equal(self.source().semantic_mask(0), binary * 3)

    def test_invalid_input_and_stale_split(self):
        source = self.source()
        train, val = make_split(source, self.root, 42, val_percent=20)
        self.assertFalse(set(train) & set(val))
        self.assertEqual(make_split(source, self.root, 99), (train, val))
        self.record['annotations'][0]['segmentation'] = [[1, 1, 4, 1, 4, 4, 1, 4]]
        with self.assertRaisesRegex(ValueError, 'Split does not match'):
            make_split(self.source(), self.root, 42, val_percent=20)
        self.record['annotations'][0]['category_id'] = 30
        with self.assertRaisesRegex(ValueError, 'Unsupported category'):
            self.source()
        self.record['annotations'][0]['category_id'] = 7
        self.record['annotations'][0]['segmentation'] = []
        with self.assertRaisesRegex(ValueError, 'no segmentation'):
            self.source()

    def test_percentage_split_and_historical_export(self):
        source = SimpleNamespace(image_ids=list(range(64)), fingerprint='test')
        train, val = make_split(source, self.root, 42, val_percent=20)
        self.assertEqual((len(train), len(val)), (51, 13))
        self.assertFalse(set(train) & set(val))
        with self.assertRaisesRegex(ValueError, 'different validation percentage'):
            make_split(source, self.root, 42, val_percent=30)
        self.assertEqual(make_split(source, self.root, 42, val_percent=None), (train, val))
        # Existing 56/8 runs remain exportable, but cannot silently become 80/20.
        old = dict(train=list(range(56)), val=list(range(56, 64)),
                   seed=42, annotation_sha256='test')
        (self.root / 'split.json').write_text(json.dumps(old))
        self.assertEqual(make_split(source, self.root, 42, val_percent=None),
                         (old['train'], old['val']))
        with self.assertRaisesRegex(ValueError, 'different validation percentage'):
            make_split(source, self.root, 42, val_percent=20)

    def test_generic_split_supports_string_ids_and_fingerprint(self):
        ids = [f'image-{i:03d}' for i in range(10)]
        train, val = make_id_split(
            ids,
            self.root,
            seed=42,
            val_percent=20,
            source_fingerprint='dataset-v1',
        )
        self.assertEqual((len(train), len(val)), (8, 2))
        saved = json.loads((self.root / 'split.json').read_text())
        self.assertEqual(saved['source_fingerprint'], 'dataset-v1')
        self.assertEqual(
            make_id_split(
                ids,
                self.root,
                seed=999,
                val_percent=None,
                source_fingerprint='dataset-v1',
            ),
            (train, val),
        )


if __name__ == '__main__':
    unittest.main()
