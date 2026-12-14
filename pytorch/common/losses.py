import torch
import torch.nn as nn
import torch.nn.functional as F


class TotalLoss(nn.Module):

    def __init__(
        self,
        loss_param,
        num_samples_per_classes=None,
        cuda_id=None,
        balance_power=0.5,
    ):
        super().__init__()

        self.loss_param = loss_param
        self.balance_power = balance_power

        self.register_buffer("class_weights", None)

        if num_samples_per_classes is not None:

            counts = torch.as_tensor(
                num_samples_per_classes,
                dtype=torch.float32
            )

            # Вычисление обратной частоты классов
            weights = torch.zeros_like(counts)

            valid = counts > 0

            weights[valid] = counts[valid].pow(
                -balance_power
            )

            # Нормализация среднего веса
            mean_weight = (
                (counts * weights).sum()
                / counts.sum().clamp_min(1)
            )

            weights = weights / mean_weight.clamp_min(1e-8)

            self.class_weights = weights

            print("Class counts:", counts.tolist())
            print("Class weights:", weights.tolist())

    def get_sample_weights(self, class_ids):

        if self.class_weights is None:
            return None

        class_ids = class_ids.reshape(-1).long()

        weights = self.class_weights.to(
            device=class_ids.device
        )

        return weights[class_ids]

    @staticmethod
    def weighted_mean(elementwise_loss, sample_weights=None):

        # Средняя ошибка по двум координатам каждого объекта
        per_sample_loss = elementwise_loss.reshape(
            -1,
            elementwise_loss.shape[-1]
        ).mean(dim=1)

        if sample_weights is None:
            return per_sample_loss.mean()

        return (
            (per_sample_loss * sample_weights).sum()
            / sample_weights.sum().clamp_min(1e-8)
        )

    @staticmethod
    def ccc_loss(logits, targets, eps=1e-8):

        logits = logits.reshape(-1, logits.shape[-1])
        targets = targets.reshape(-1, targets.shape[-1])

        pred_mean = logits.mean(dim=0)
        target_mean = targets.mean(dim=0)

        pred_centered = logits - pred_mean
        target_centered = targets - target_mean

        covariance = (
            pred_centered * target_centered
        ).mean(dim=0)

        pred_var = pred_centered.square().mean(dim=0)
        target_var = target_centered.square().mean(dim=0)

        ccc = 2 * covariance / (
            pred_var + target_var
            + (pred_mean - target_mean).square()
            + eps
        )

        return (1 - ccc).mean()

    def forward(
        self,
        logits,
        targets,
        emb=None,
        emb_norm=None,
        step=None,
        summary_writer=None,
        class_ids=None,
        use_weights=True,
    ):

        logits = logits.reshape(-1, logits.shape[-1])
        targets = targets.reshape(-1, targets.shape[-1])

        loss = logits.new_zeros(())

        sample_weights = None

        if use_weights and class_ids is not None:
            sample_weights = self.get_sample_weights(
                class_ids
            )

            if sample_weights.numel() != logits.shape[0]:
                raise ValueError(
                    f"Number of class IDs ({sample_weights.numel()}) "
                    f"does not match predictions ({logits.shape[0]})"
                )

        if "MSE" in self.loss_param:

            mse = F.mse_loss(
                logits,
                targets,
                reduction="none"
            )

            loss += float(
                self.loss_param["MSE"]["w"]
            ) * self.weighted_mean(
                mse,
                sample_weights
            )

        if "MAE" in self.loss_param:

            mae = F.l1_loss(
                logits,
                targets,
                reduction="none"
            )

            loss += float(
                self.loss_param["MAE"]["w"]
            ) * self.weighted_mean(
                mae,
                sample_weights
            )

        if "HUBER" in self.loss_param:

            huber = F.huber_loss(
                logits,
                targets,
                reduction="none"
            )

            loss += float(
                self.loss_param["HUBER"]["w"]
            ) * self.weighted_mean(
                huber,
                sample_weights
            )

        if "CCC" in self.loss_param:

            loss += float(
                self.loss_param["CCC"]["w"]
            ) * self.ccc_loss(
                logits,
                targets
            )

        return loss