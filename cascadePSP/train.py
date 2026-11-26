import datetime
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

from dataset.fss_refinement_dataset import FSSRefinementDataset
from models.psp.pspnet import PSPNet
from models.sobel_op import SobelComputer
from util.hyper_para import HyperParameters
from util.image_saver import vis_prediction
from util.early_stopping import TrainingIoUEarlyStopping
from util.logger import BoardLogger
from util.log_integrator import Integrator
from util.metrics_compute import compute_loss_and_metrics, iou_hooks_to_be_used
from util.model_saver import ModelSaver


def worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)


def main():
    torch.backends.cudnn.benchmark = True

    para = HyperParameters()
    para.parse()

    if para["id"].lower() != "null":
        long_id = "%s_%s" % (
            para["id"],
            datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        )
    else:
        long_id = None

    run_root = os.path.join("..", "runs", "cascadePSP")
    logger = BoardLogger(long_id, run_root=run_root)
    logger.log_string("hyperpara", str(para))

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
    optimizer = optim.Adam(
        model.parameters(),
        lr=para["lr"],
        weight_decay=para["weight_decay"],
    )

    train_dataset = FSSRefinementDataset(
        para["ground_truth"],
        para["segment"],
    )
    print("Paired COCO FSS training samples:", len(train_dataset))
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
        "Early stopping: monitor train iou/new_iou_224 every "
        f"{report_interval} iterations; patience={para['patience']} report windows, "
        f"min_delta={para['min_delta']}"
    )
    early_stopping = TrainingIoUEarlyStopping(para["patience"], para["min_delta"])

    train_integrator = Integrator(logger)
    train_integrator.add_hook(iou_hooks_to_be_used)
    total_iter = 0
    stop_training = False

    for _ in range(total_epoch):
        np.random.seed()
        model = model.train()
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
                stop_training = early_stopping.update_from_metrics(
                    train_integrator.values,
                    logger,
                    total_iter,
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


if __name__ == "__main__":
    main()
