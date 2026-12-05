"""CPU / gloo check of the data-parallel pieces of lehami/dinowm_train.py (no thread0, no data). Launched by
selftest.py as ``python -m torch.distributed.run --standalone --nproc_per_node N ddp_check.py <outdir>`` with
ACCELERATE_USE_CPU=true; also runnable with one process (the reference).

Per process: a tiny model (frozen "encoder", trainable "predictor", ZeroProprioEncoder), the global batch 4 split
over the processes, BudgetedLoader(total_steps=3) with a checkpoint at step 2 written by the main process between two
barriers, as in dinowm_train.py. Writes <outdir>/rank<k>.json (losses per step, steps, final parameter sum)."""
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from accelerate import Accelerator  # noqa: E402

from lehami.dinowm_vision import BudgetedLoader, ZeroProprioEncoder  # noqa: E402


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(6, 6)
        self.enc.requires_grad_(False)          # frozen, like DINOv2 (accelerate leaves it out of DDP on GPU)
        self.pro = ZeroProprioEncoder(3, 2)
        self.pred = nn.Linear(6 + 2, 4)

    def forward(self, x, p):
        return self.pred(torch.cat([self.enc(x), self.pro(p[:, None])[:, 0]], -1))


def main():
    out = Path(sys.argv[1])
    acc = Accelerator()
    n, global_batch = acc.num_processes, 4
    torch.manual_seed(0)
    model = Tiny()
    x, p, y = torch.randn(16, 6), torch.randn(16, 3), torch.randn(16, 4)
    ds = torch.utils.data.TensorDataset(x, p, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=global_batch // n, shuffle=False)
    opt = torch.optim.SGD([q for q in model.parameters() if q.requires_grad], lr=0.1)
    # like thread0: the frozen module is not DDP-wrapped on GPU; here it is part of one module, so DDP sees pred + pro
    model, opt, loader = acc.prepare(model, opt, loader)
    losses, saved = [], []

    def on_step(step):
        if step == 2:
            acc.wait_for_everyone()
            if acc.is_main_process:
                torch.save(acc.unwrap_model(model).state_dict(), out / "model_step2.pth")
            acc.wait_for_everyone()
            saved.append(step)

    wrapped = BudgetedLoader(loader, None, 3, on_step)
    for _ in range(2):  # 2 epochs of 4 steps; the budget stops at 3 optimizer steps
        for xb, pb, yb in wrapped:
            loss = ((model(xb, pb) - yb) ** 2).mean()
            acc.backward(loss)
            opt.step()
            opt.zero_grad()
            losses.append(float(acc.gather_for_metrics(loss.detach().reshape(1)).mean()))
    total = float(sum(q.sum() for q in acc.unwrap_model(model).parameters()))
    (out / f"rank{acc.process_index}.json").write_text(json.dumps(
        {"num_processes": n, "steps": wrapped.steps_done, "losses": losses, "param_sum": total, "saved": saved}))
    acc.wait_for_everyone()


if __name__ == "__main__":
    main()
