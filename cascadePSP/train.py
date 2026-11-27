import datetime
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

repository_root = str(Path(__file__).resolve().parents[1])
if repository_root not in sys.path:
    sys.path.append(repository_root)

from dataset.fss_refinement_dataset import FSSRefinementDataset
from models.psp.pspnet import PSPNet
from models.sobel_op import SobelComputer
from util.hyper_para import HyperParameters
from util.image_saver import vis_prediction
from util.early_stopping import IoUEarlyStopping
from util.confusion_matrix import save_validation_confusion_matrix
from util.logger import BoardLogger
from util.log_integrator import Integrator
from util.metrics_compute import compute_loss_and_metrics, iou_hooks_to_be_used
from util.model_saver import ModelSaver
from split_utils import make_split


def worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)


def freeze_early_backbone_layers(model):
    backbone = model.module.feats
    frozen_modules = (backbone.bn1, backbone.layer1, backbone.layer2)
    for module in frozen_modules:
        for parameter in module.parameters():
            parameter.requires_grad = False
    return frozen_modules


@torch.no_grad()
def validate(model, loader, para, logger, iteration):
    was_training = model.training
    model.eval()
    integrator = Integrator(logger)
    integrator.add_hook(iou_hooks_to_be_used)
    for im, seg, gt in loader:
        im, seg, gt = im.cuda(), seg.cuda(), gt.cuda()
        images = model(im, seg)
        images["seg"] = seg
        images["gt"] = gt
        integrator.add_dict(
            compute_loss_and_metrics(images, para, need_loss=False)
        )
    integrator.finalize("val", iteration)
    model.train(was_training)
    return integrator.values


def main():
    torch.backends.cudnn.benchmark = True

    para = HyperParameters()
    para.parse()

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if para["id"].lower() != "null":
        long_id = f"{para['id']}_{timestamp}"
    else:
        long_id = None

    run_root = os.path.join("..", "runs", "cascadePSP")
    logger = BoardLogger(long_id, run_root=run_root)
    logger.log_string("hyperpara", str(para))
    split_dir = Path(run_root) / (long_id or f"unlogged_{timestamp}")
    split_dir.mkdir(parents=True, exist_ok=True)

    device_count = torch.cuda.device_count()
    print("CUDA Device count: ", device_count)
    if device_count == 0:
        raise RuntimeError("CascadePSP training requires CUDA.")

    model = PSPNet(
        sizes=(1, 2, 3, 6),
        psp_size=2048,
        deep_features_size=1024,
        backend="resnet50",
        pretrained=False,
    )
    model = nn.DataParallel(
        model.cuda(),
        device_ids=list(range(min(2, device_count))),
    )

    if para["load"] is not None:
        print("Loading pretrained weights from:", para["load"])
        state_dict = torch.load(
            para["load"],
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state_dict)
    frozen_modules = freeze_early_backbone_layers(model)
    print(
        "Frozen backbone modules: feats.bn1, feats.layer1, feats.layer2; "
        "feats.conv1 remains trainable."
    )
    optimizer = optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=para["lr"],
        weight_decay=para["weight_decay"],
    )

    source_dataset = FSSRefinementDataset(
        para["ground_truth"],
        para["segment"],
    )
    image_ids = sorted({
        sample_id.split("/", 1)[1] for sample_id in source_dataset.sample_ids
    })
    train_image_ids, val_image_ids = make_split(
        image_ids,
        split_dir,
        para["seed"],
        para["split_percent"],
        source_fingerprint=source_dataset.fingerprint,
    )
    train_image_id_set = set(train_image_ids)
    val_image_id_set = set(val_image_ids)
    train_ids = [
        sample_id for sample_id in source_dataset.sample_ids
        if sample_id.split("/", 1)[1] in train_image_id_set
    ]
    val_ids = [
        sample_id for sample_id in source_dataset.sample_ids
        if sample_id.split("/", 1)[1] in val_image_id_set
    ]
    print(
        f"Random filename split: train={len(train_image_ids)} | "
        f"validation={len(val_image_ids)} images "
        f"({para['split_percent']}%, seed={para['seed']})"
    )
    train_dataset = FSSRefinementDataset(
        para["ground_truth"],
        para["segment"],
        sample_ids=train_ids,
        augment=True,
    )
    val_dataset = FSSRefinementDataset(
        para["ground_truth"],
        para["segment"],
        sample_ids=val_ids,
        augment=False,
    )
    print(f"Sample split: train={len(train_ids)} | validation={len(val_ids)}")
    print("Paired FSS samples: train={}, validation={}".format(
        len(train_dataset), len(val_dataset)
    ))
    print("Saved split:", split_dir / "split.json")
    print("Ground truth:", para["ground_truth"])
    print("Initial segment:", para["segment"])

    workers = para["workers"]
    train_loader = DataLoader(
        train_dataset,
        para["batch_size"],
        shuffle=True,
        num_workers=workers,
        worker_init_fn=worker_init_fn if workers else None,
        drop_last=True,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    if not len(train_loader):
        raise ValueError(
            "Training split has fewer samples than the batch size; "
            "reduce --batch_size or --split-percent"
        )

    sobel_compute = SobelComputer()
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        para["steps"],
        para["gamma"],
    )

    saver = ModelSaver(long_id, run_root=run_root)
    report_interval = 50
    save_im_interval = 800

    total_epoch = int(para["iterations"] / len(train_loader) + 0.5)
    print("Actual training epoch: ", total_epoch)
    print(
        "Early stopping: monitor validation iou/new_iou_224 every "
        f"{report_interval} iterations; patience={para['patience']} report windows, "
        f"min_delta={para['min_delta']}"
    )
    early_stopping = IoUEarlyStopping(para["patience"], para["min_delta"])

    train_integrator = Integrator(logger)
    train_integrator.add_hook(iou_hooks_to_be_used)
    total_iter = 0
    stop_training = False
    best_val_iou = -float("inf")
    best_val_iteration = None
    best_state_dict = None

    for _ in range(total_epoch):
        np.random.seed()
        model = model.train()
        for module in frozen_modules:
            module.eval()
        for im, seg, gt in train_loader:
            im, seg, gt = im.cuda(), seg.cuda(), gt.cuda()

            total_iter += 1
            if total_iter % 5000 == 0:
                saver.save_model(model, total_iter)

            images = model(im, seg)
            images["im"] = im
            images["seg"] = seg
            images["gt"] = gt

            sobel_compute.compute_edges(images)
            loss_and_metrics = compute_loss_and_metrics(images, para)
            train_integrator.add_dict(loss_and_metrics)

            optimizer.zero_grad()
            loss_and_metrics["total_loss"].backward()
            optimizer.step()

            if total_iter % report_interval == 0:
                logger.log_scalar("train/lr", scheduler.get_last_lr()[0], total_iter)
                train_integrator.finalize("train", total_iter)
                val_metrics = validate(
                    model,
                    val_loader,
                    para,
                    logger,
                    total_iter,
                )
                val_iou = val_metrics["iou/new_iou_224"]
                if val_iou > best_val_iou:
                    best_val_iou = val_iou
                    best_val_iteration = total_iter
                    if saver.no_log:
                        best_state_dict = {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        }
                    saver.save_model(model, "best")
                stop_training = early_stopping.update_from_metrics(
                    val_metrics,
                    logger,
                    total_iter,
                    metric_name="val",
                )
                train_integrator.reset_except_hooks()

            scheduler.step()

            if total_iter % save_im_interval == 0:
                predict_vis = vis_prediction(images)
                logger.log_cv2("train/predict", predict_vis, total_iter)

            if stop_training:
                break
        if stop_training:
            break

    saver.save_model(model, total_iter)
    save_validation_confusion_matrix(
        model,
        val_loader,
        val_dataset,
        split_dir,
        best_val_iteration,
        best_val_iou,
        checkpoint_path=None if saver.no_log else Path(saver.save_path) / "model_best",
        best_state_dict=best_state_dict,
    )


if __name__ == "__main__":
    main()
