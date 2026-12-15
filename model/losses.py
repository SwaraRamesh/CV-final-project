import torch
import torch.nn as nn
import torch.nn.functional as F

# makes big values compact
def signed_log(x):
    return torch.sign(x) * torch.log1p(x.abs())

# loss for our model
class Loss(nn.Module):
    def __init__(self, visibility = 0.1, confidence = 0.2,epsilon = 1e-6, displacement = 0.1):
        super().__init__()

        # the weights
        self.visibility = visibility
        self.confidence = confidence
        self.displacement = displacement
        self.epsilon = epsilon

    def forward(self, predictions, batch):
        conf = predictions["confidence"]
        vis = predictions["visibility"]
        coords = predictions["coordinates"]

        target = batch["xyz_target"]
        visibility_target = batch["visibility"].float()

        # scale normalization
        pred_scale = coords.norm(dim = -1).mean(dim = 1, keepdim = True)
        pred_scale = pred_scale.clamp(min = self.epsilon)

        target_scale = target.norm(dim = -1).mean(dim = 1, keepdim = True)
        target_scale = target_scale.clamp(min = self.epsilon)

        pred_norm = coords / pred_scale.unsqueeze(-1)
        target_norm = target / target_scale.unsqueeze(-1)

        # query error, averaged
        error = signed_log(pred_norm) - signed_log(target_norm)
        error = error.abs().mean(dim = -1)

        loss_3d = (conf * error).mean()
        loss_conf = -torch.log(conf).mean()

        # for visibility at target time
        loss_vis = F.binary_cross_entropy_with_logits(vis, visibility_target)

        # displacement
        if "xyz_source" in batch:
            displacement = predictions["displacement"]
            displacement_tgt = target - batch["xyz_source"]

            displacement_norm = displacement / pred_scale.unsqueeze(-1)
            displacement_tgt_norm = displacement_tgt / target_scale.unsqueeze(-1)

            loss_disp = F.l1_loss(
                signed_log(displacement_norm),
                signed_log(displacement_tgt_norm)
            )
        else:
            loss_disp = coords.new_zeros(())

        total = loss_3d + self.confidence * loss_conf
        total = total + self.visibility * loss_vis
        total = total + self.displacement * loss_disp

        #names
        parts = {
            "total": total.detach(),
            "l3d": loss_3d.detach(),
            "conf": loss_conf.detach(),
            "vis": loss_vis.detach(),
            "disp": loss_disp.detach(),
            "err": error.mean().detach(),
            "conf_mean": conf.mean().detach()
        }

        return total, parts


if __name__ == "__main__":
    size = 2
    queries = 64

    target = torch.randn(size, queries, 3) + torch.tensor([0., 0., 3.])

    batch = {
        "xyz_target": target,
        "visibility": (torch.rand(size, queries) > 0.3).float()
    }

    criterion = Loss()

    def make(pred, c = 1.0):
        return {
            "coordinates": pred,
            "confidence": torch.full((size, queries), c),
            "visibility": torch.zeros(size, queries)
        }

    _, perfect = criterion(make(target.clone()), batch)

    noise = 0.5 * torch.randn_like(target)

    _, noisy = criterion(make(target + noise), batch)
    _, scaled = criterion(make(target * 7.0), batch)

    assert perfect["err"] < 1e-5, perfect["err"]
    assert noisy["err"] > perfect["err"] + 1e-3
    assert scaled["err"] < 1e-5, "scaling should not raise error"

    pred = make(target.clone() + 0.1)
    pred["coordinates"].requires_grad_(True)

    loss, parts = criterion(pred, batch)
    loss.backward()

    assert pred["coordinates"].grad is not None

    for key, value in noisy.items():
        print(key, round(value.item(), 4))

    print("loss tests passed")