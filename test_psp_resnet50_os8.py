"""Unit tests for PSPResNet50OS8Seg, SobelGradientLoss, and CascadePSPLoss."""
import unittest

import torch

from models import build_model, list_models
from models.psp_resnet50_os8 import SobelGradientLoss, masked_l1_l2_loss


class PSPResNet50OS8Tests(unittest.TestCase):
    def test_registered_and_multiscale_shapes(self):
        self.assertIn("psp_resnet50_os8", list_models())
        model = build_model("psp_resnet50_os8", n_classes=2, imagenet_pretrained=False)
        model.freeze_encoder(True)
        total, trainable = model.count_parameters()
        self.assertGreater(total, trainable)
        self.assertGreater(trainable, 0)
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))

        # Batch size 2: exercises BatchNorm2d on all 4 PSP branches including k=1.
        model.train()
        model.encoder.eval()
        x = torch.randn(2, 3, 64, 64)
        y = torch.randint(0, 2, (2, 64, 64), dtype=torch.long)
        y[:, :6, :] = 255  # Simulate letterbox ignore padding.
        out_os8, out_os4, out_os1 = model(x)
        self.assertEqual(tuple(out_os8.shape), (2, 2, 8, 8))
        self.assertEqual(tuple(out_os4.shape), (2, 2, 16, 16))
        self.assertEqual(tuple(out_os1.shape), (2, 2, 64, 64))

        pred = model.predict((out_os8, out_os4, out_os1))
        self.assertEqual(tuple(pred.shape), (2, 64, 64))
        self.assertTrue(set(torch.unique(pred).tolist()).issubset({0, 1}))

        loss = model.compute_loss((out_os8, out_os4, out_os1), y, ignore_index=255)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters() if p.requires_grad))

    def test_batch_size_one_smoke_guard(self):
        model = build_model("psp_resnet50_os8", n_classes=2, imagenet_pretrained=False)
        model.train()
        x = torch.randn(1, 3, 64, 64)
        y = torch.randint(0, 2, (1, 64, 64), dtype=torch.long)
        outputs = model(x)
        loss = model.compute_loss(outputs, y, ignore_index=255)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_sobel_gradient_loss_flat_and_ignore_border(self):
        grad_loss = SobelGradientLoss(alpha=5.0, ignore_index=255)
        # Flat target & prediction: gradient = 0 everywhere, must not produce NaN.
        logits = torch.zeros(1, 2, 16, 16, requires_grad=True)
        target = torch.zeros(1, 16, 16, dtype=torch.long)
        target[:, :4, :] = 255  # Top 4 rows ignored.
        loss = grad_loss(logits, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss.item()), 0.0, places=4)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

        # Masked L1+L2 ignores padded pixels.
        l12 = masked_l1_l2_loss(logits.detach(), target, ignore_index=255)
        self.assertTrue(torch.isfinite(l12))

    def test_otsu_classical_model_pattern(self):
        self.assertIn("otsu_classical", list_models())
        model = build_model("otsu_classical", n_classes=2, imagenet_pretrained=False)
        self.assertEqual(model.resolve_epochs(100), 1)
        self.assertEqual(model.count_parameters(), (0, 0))
        # Normalized image with exact black letterbox padding on top/bottom.
        from data import MEAN, STD
        rgb = torch.full((1, 3, 64, 64), 0.85)
        rgb[:, :, 24:40, 24:40] = 0.10  # Dark particle in center.
        rgb[:, :, :8, :] = 0.0          # Top black letterbox bar.
        rgb[:, :, 56:, :] = 0.0         # Bottom black letterbox bar.
        mean = torch.as_tensor(MEAN).view(1, 3, 1, 1)
        std = torch.as_tensor(STD).view(1, 3, 1, 1)
        x = (rgb - mean) / std
        outputs = model(x)
        pred = model.predict(outputs)
        self.assertEqual(tuple(pred.shape), (1, 64, 64))
        self.assertEqual(int(pred[0, 32, 32]), 1)
        self.assertEqual(int(pred[0, 12, 12]), 0)
        self.assertEqual(int(pred[0, 2, 2]), 0)

    def test_kmeans_classical_7step_pipeline(self):
        self.assertIn("kmeans_classical", list_models())
        model = build_model("kmeans_classical", n_classes=2, imagenet_pretrained=False)
        self.assertEqual(model.resolve_epochs(100), 1)
        self.assertEqual(model.count_parameters(), (0, 0))
        from data import MEAN, STD
        rgb = torch.full((1, 3, 64, 64), 0.85)
        rgb[:, :, 20:44, 20:44] = 0.10  # Dark particle in center.
        rgb[:, :, 28:36, 28:36] = 0.90  # Bright specular reflection hole inside particle.
        rgb[:, :, 12, 12] = 0.05        # Isolated 1px dark noise speck outside particle.
        rgb[:, :, :8, :] = 0.0          # Top black letterbox bar.
        rgb[:, :, 56:, :] = 0.0         # Bottom black letterbox bar.
        mean = torch.as_tensor(MEAN).view(1, 3, 1, 1)
        std = torch.as_tensor(STD).view(1, 3, 1, 1)
        x = (rgb - mean) / std
        outputs = model(x)
        pred = model.predict(outputs)
        self.assertEqual(tuple(pred.shape), (1, 64, 64))
        self.assertEqual(int(pred[0, 32, 32]), 1)  # Interior specular hole must be filled (step 7).
        self.assertEqual(int(pred[0, 12, 12]), 0)  # Isolated noise speck must be removed (steps 2 & 6).
        self.assertEqual(int(pred[0, 2, 2]), 0)    # Letterbox bar stays background.
        target = torch.zeros((1, 64, 64), dtype=torch.long)
        target[:, 20:44, 20:44] = 1
        target[:, :8, :] = 255
        target[:, 56:, :] = 255
        loss = model.compute_loss(outputs, target, ignore_index=255)
        self.assertTrue(torch.isfinite(loss))

    def test_hrnet_w32_ocr_and_smp_pspnet(self):
        self.assertIn("hrnet_w32_ocr", list_models())
        self.assertIn("pspnet", list_models())

        # HRNetV2-W32 + OCR: verify (main, aux) tuple, val loss, predict, and backward at b=1 & b=2.
        ocr = build_model("hrnet_w32_ocr", n_classes=2, imagenet_pretrained=False)
        ocr.train()
        x = torch.randn(2, 3, 64, 64)
        y = torch.randint(0, 2, (2, 64, 64), dtype=torch.long)
        y[:, :4, :] = 255
        main_out, aux_out = ocr(x)
        self.assertEqual(tuple(main_out.shape), (2, 2, 64, 64))
        self.assertEqual(tuple(aux_out.shape), (2, 2, 64, 64))
        pred = ocr.predict((main_out, aux_out))
        self.assertEqual(tuple(pred.shape), (2, 64, 64))
        loss = ocr.compute_loss((main_out, aux_out), y, ignore_index=255)
        val_loss = ocr.compute_val_loss((main_out, aux_out), y, ignore_index=255)
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(val_loss))
        loss.backward()

        # Standard PSPNet (smp): verify output shape, freeze_encoder hook, and backward.
        psp = build_model("pspnet", n_classes=2, imagenet_pretrained=False)
        psp.freeze_encoder(True)
        self.assertFalse(any(p.requires_grad for p in psp.encoder.parameters()))
        psp.freeze_encoder(False)
        psp.train()
        out = psp(x)
        self.assertEqual(tuple(out.shape), (2, 2, 64, 64))
        self.assertEqual(tuple(psp.predict(out).shape), (2, 64, 64))
        loss_psp = psp.compute_loss(out, y, ignore_index=255)
        self.assertTrue(torch.isfinite(loss_psp))
        loss_psp.backward()

        # Standard U-Net (ResNet-50) & DeepLabV3+ (ResNet-50) via smp.
        for key in ("unet_resnet50", "deeplabv3plus_resnet50"):
            self.assertIn(key, list_models())
            net = build_model(key, n_classes=2, imagenet_pretrained=False)
            net.freeze_encoder(True)
            self.assertFalse(any(p.requires_grad for p in net.encoder.parameters()))
            net.freeze_encoder(False)
            net.train()
            out_n = net(x)
            self.assertEqual(tuple(out_n.shape), (2, 2, 64, 64))
            self.assertEqual(tuple(net.predict(out_n).shape), (2, 64, 64))
            loss_n = net.compute_loss(out_n, y, ignore_index=255)
            self.assertTrue(torch.isfinite(loss_n))
            loss_n.backward()


if __name__ == "__main__":
    unittest.main()
