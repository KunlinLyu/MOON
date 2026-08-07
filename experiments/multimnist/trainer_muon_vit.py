import logging
import os
import wandb
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import trange

from experiments.multimnist.data import MultiMNISTDataset
from experiments.multimnist.models_vit import MultiMNISTViT
from experiments.utils import (
    common_parser,
    extract_weight_method_parameters_from_args,
    get_device,
    set_logger,
    set_seed,
)
from methods.weight_methods import WeightMethods
from muon_adjusted_lr import SingleDeviceMuonWithAuxAdam

set_logger()


def calc_loss(x_pred, x_output, task_type):
    """
    MultiMNIST 两个任务都是 10 类分类，统一用 cross entropy。
    task_type 只是保持接口风格跟 nyuv2 一致，这里不区分。
    """
    return F.cross_entropy(x_pred, x_output)


def main(path, lr, bs, device):
    # ----
    # Nets
    # ----
    model = MultiMNISTViT()
    model = model.to(device)

    # dataset and dataloaders
    logging.info("Training on MultiMNIST (two-digit classification).")

    train_set = MultiMNISTDataset(root=path, split="train")
    test_set = MultiMNISTDataset(root=path, split="test")

    train_loader = torch.utils.data.DataLoader(
        dataset=train_set, batch_size=bs, shuffle=True
    )

    test_loader = torch.utils.data.DataLoader(
        dataset=test_set, batch_size=bs, shuffle=False
    )

    # weight method
    weight_methods_parameters = extract_weight_method_parameters_from_args(args)

    weight_method = WeightMethods(
        args.method,
        n_tasks=2,
        device=device,
        **weight_methods_parameters[args.method],
    )
    
    if args.method == "moon":
        # Muon 参数分组
        muon_params = []
        adam_params = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue

            if name.startswith("transformer_enc") and p.ndim >= 2:
                muon_params.append(p)
            else:
                adam_params.append(p)

        param_groups = [
            dict(params=muon_params, use_muon=True,
            lr=lr, weight_decay=0.001),
            dict(params=adam_params, use_muon=False,
            lr=lr, betas=(0.9, 0.95), weight_decay=0.001)
        ]

        optimizer = SingleDeviceMuonWithAuxAdam(param_groups)
        
    else:
        optimizer = torch.optim.Adam(
            [
                dict(params=model.parameters(), lr=lr),
                dict(params=weight_method.parameters(), lr=args.method_params_lr),
            ],
        )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=100, gamma=0.5
    )

    epochs = args.n_epochs
    epoch_iter = trange(epochs)
    train_batch = len(train_loader)
    test_batch = len(test_loader)

    # 8 个统计量：
    # 0: Train Left Loss
    # 1: Train Left Acc
    # 2: Train Right Loss
    # 3: Train Right Acc
    # 4: Test Left Loss
    # 5: Test Left Acc
    # 6: Test Right Loss
    # 7: Test Right Acc
    avg_cost = np.zeros([epochs, 8], dtype=np.float32)
    custom_step = -1
    deltas = np.zeros([epochs], dtype=np.float32)

    # 记录每个 batch 的多任务 loss（和 nyuv2 一致）
    loss_list = []

    # 用当前 shared 参数初始化 last_shared_parameters
    last_shared_parameters = [
        p.detach().clone() for p in model.shared_parameters()
    ]

    # 可训练参数全体
    params = [p for p in model.parameters() if p.requires_grad]

    for epoch in epoch_iter:
        cost = np.zeros(8, dtype=np.float32)

        for j, batch in enumerate(train_loader):
            custom_step += 1

            model.train()
            optimizer.zero_grad()

            train_data, train_left, train_right = batch
            train_data = train_data.to(device)
            train_left = train_left.long().to(device)
            train_right = train_right.long().to(device)

            # 模型需要支持 return_representation=True
            train_pred, features = model(
                train_data, return_representation=True
            )
            pred_left, pred_right = train_pred[0], train_pred[1]

            losses = torch.stack(
                (
                    calc_loss(pred_left, train_left, "left"),
                    calc_loss(pred_right, train_right, "right"),
                )
            )

            if args.method == "moon":

                grads0 = torch.autograd.grad(losses[0], params, retain_graph=True, create_graph=False, allow_unused=True)
                grads1 = torch.autograd.grad(losses[1], params, retain_graph=True, create_graph=False, allow_unused=True)

                delta = torch.zeros(2, device=device)

                for idx, p in enumerate(params):
                    if not p.requires_grad:
                        continue
                    V = optimizer.state[p].get("last_update", None)
                    if V is None:
                        continue

                    g0, g1 = grads0[idx], grads1[idx]
                    if g0 is not None:
                        delta[0] += (g0 * V).sum()
                    if g1 is not None:
                        delta[1] += (g1 * V).sum()

                weight_method.method.update(delta.detach())

            loss, extra_outputs = weight_method.backward(
                losses=losses,
                shared_parameters=list(model.shared_parameters()),
                task_specific_parameters=list(model.task_specific_parameters()),
                last_shared_parameters=last_shared_parameters,
                representation=features,
            )

            # 记录中间 loss
            loss_list.append(losses.detach().cpu())
            optimizer.step()

            # 更新 last_shared_parameters（给下一步的 FAMO 等方法用）
            last_shared_parameters = [
                p.detach().clone() for p in model.shared_parameters()
            ]

            # FAMO / MOON 在 step 之后再用新的 loss update 一次权重
            if args.method == "famo":
                with torch.no_grad():
                    train_pred_new = model(
                        train_data, return_representation=False
                    )
                    new_losses = torch.stack(
                        (
                            calc_loss(train_pred_new[0], train_left, "left"),
                            calc_loss(train_pred_new[1], train_right, "right"),
                        )
                    )
                    weight_method.method.update(new_losses.detach())

            # 计算 train acc
            train_pred_left_label = pred_left.argmax(1)
            train_pred_right_label = pred_right.argmax(1)
            acc_left = (
                (train_pred_left_label == train_left)
                .float()
                .mean()
                .item()
            )
            acc_right = (
                (train_pred_right_label == train_right)
                .float()
                .mean()
                .item()
            )

            cost[0] = losses[0].item()
            cost[1] = acc_left
            cost[2] = losses[1].item()
            cost[3] = acc_right
            avg_cost[epoch, :4] += cost[:4] / train_batch

            epoch_iter.set_description(
                f"[{epoch+1}  {j+1}/{train_batch}] "
                f"left loss: {losses[0].item():.6f}, "
                f"right loss: {losses[1].item():.6f}"
            )

        scheduler.step()

        # evaluating test data
        model.eval()
        with torch.no_grad():
            test_dataset = iter(test_loader)
            for k in range(test_batch):
                test_data, test_left, test_right = next(test_dataset)
                test_data = test_data.to(device)
                test_left = test_left.long().to(device)
                test_right = test_right.long().to(device)

                test_pred = model(test_data)
                test_left_logits, test_right_logits = (
                    test_pred[0],
                    test_pred[1],
                )

                test_losses = torch.stack(
                    (
                        calc_loss(test_left_logits, test_left, "left"),
                        calc_loss(test_right_logits, test_right, "right"),
                    )
                )

                test_pred_left_label = test_left_logits.argmax(1)
                test_pred_right_label = test_right_logits.argmax(1)
                test_acc_left = (
                    (test_pred_left_label == test_left)
                    .float()
                    .mean()
                    .item()
                )
                test_acc_right = (
                    (test_pred_right_label == test_right)
                    .float()
                    .mean()
                    .item()
                )

                cost[4] = test_losses[0].item()
                cost[5] = test_acc_left
                cost[6] = test_losses[1].item()
                cost[7] = test_acc_right
                avg_cost[epoch, 4:] += cost[4:] / test_batch

            # 这里用左右 test acc 的平均作为一个 summary 指标
            avg_test_acc = 0.5 * (avg_cost[epoch, 5] + avg_cost[epoch, 7])
            deltas[epoch] = avg_test_acc

            print(
                "LOSS FORMAT: "
                "TRAIN_LEFT_LOSS TRAIN_LEFT_ACC TRAIN_RIGHT_LOSS TRAIN_RIGHT_ACC | "
                "TEST_LEFT_LOSS TEST_LEFT_ACC TEST_RIGHT_LOSS TEST_RIGHT_ACC | MEAN_TEST_ACC"
            )
            print(
                f"Epoch: {epoch:04d} | "
                f"TRAIN: {avg_cost[epoch, 0]:.4f} {avg_cost[epoch, 1]:.4f} "
                f"{avg_cost[epoch, 2]:.4f} {avg_cost[epoch, 3]:.4f} || "
                f"TEST: {avg_cost[epoch, 4]:.4f} {avg_cost[epoch, 5]:.4f} "
                f"{avg_cost[epoch, 6]:.4f} {avg_cost[epoch, 7]:.4f} "
                f"| {avg_test_acc:.3f}"
            )

            if wandb.run is not None:
                wandb.log({"Train Left Loss": avg_cost[epoch, 0]}, step=epoch)
                wandb.log({"Train Left Acc": avg_cost[epoch, 1]}, step=epoch)
                wandb.log({"Train Right Loss": avg_cost[epoch, 2]}, step=epoch)
                wandb.log({"Train Right Acc": avg_cost[epoch, 3]}, step=epoch)
                wandb.log({"Test Left Loss": avg_cost[epoch, 4]}, step=epoch)
                wandb.log({"Test Left Acc": avg_cost[epoch, 5]}, step=epoch)
                wandb.log({"Test Right Loss": avg_cost[epoch, 6]}, step=epoch)
                wandb.log({"Test Right Acc": avg_cost[epoch, 7]}, step=epoch)
                wandb.log({"Test Mean Acc": avg_test_acc}, step=epoch)

            keys = [
                "Train Left Loss",
                "Train Left Acc",
                "Train Right Loss",
                "Train Right Acc",
                "Test Left Loss",
                "Test Left Acc",
                "Test Right Loss",
                "Test Right Acc",
            ]

            if args.method == "famo":
                name = f"{args.method}_gamma{args.gamma}_vit"
            elif args.method == "moon":
                name = f"{args.method}_lr{args.lr}_wlr{args.method_params_lr}_vit"
            else:
                name = f"{args.method}_vit"

            os.makedirs("./save", exist_ok=True)
            torch.save(
                {
                    "avg_test_acc": deltas,
                    "keys": keys,
                    "avg_cost": avg_cost,
                    "losses": loss_list,
                },
                f"./save/{name}.stats",
            )


if __name__ == "__main__":
    parser = ArgumentParser("MultiMNIST", parents=[common_parser])
    parser.set_defaults(
        data_path=os.path.join(os.getcwd(), "dataset"),
        lr=1e-3,
        n_epochs=100,
        batch_size=256,
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="Name of Weights & Biases Project.",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="Name of Weights & Biases Entity.",
    )
    args = parser.parse_args()

    # set seed
    set_seed(args.seed)

    if args.wandb_project is not None:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=args,
        )

    device = get_device(gpus=args.gpu)
    main(path=args.data_path, lr=args.lr, bs=args.batch_size, device=device)

    if wandb.run is not None:
        wandb.finish()
