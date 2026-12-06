import re
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

log_path = Path("logs/piper_real_v2_bs8_10000.log")
output = Path("results/piper_real_v2")

output.mkdir(parents=True, exist_ok=True)

pattern = re.compile(
    r"Step\s+(\d+):\s*"
    r"grad_norm=([\d.eE+-]+),\s*"
    r"loss=([\d.eE+-]+),\s*"
    r"param_norm=([\d.eE+-]+)"
)

records = {}

for match in pattern.finditer(log_path.read_text()):
    step, grad, loss, param = match.groups()

    records[int(step)] = (
        float(grad),
        float(loss),
        float(param),
    )

if not records:
    raise RuntimeError("No training records found")

steps = np.array(sorted(records))

grads = np.array([records[s][0] for s in steps])
losses = np.array([records[s][1] for s in steps])
params = np.array([records[s][2] for s in steps])

with open(output / "training_metrics.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["step", "loss", "grad_norm", "param_norm"])

    for s, l, g, p in zip(steps, losses, grads, params):
        writer.writerow([s, l, g, p])

for values, title, ylabel, filename in [
    (losses, "Pi0.5 LoRA Training Loss",
     "Training Loss", "training_loss"),
    (grads, "Gradient Norm",
     "Gradient Norm", "gradient_norm"),
    (params, "Parameter Norm",
     "Parameter Norm", "parameter_norm"),
]:
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        steps, values,
        alpha=0.65,
        linewidth=1,
        label="Raw"
    )

    if len(values) >= 10:
        smoothed = np.convolve(
            values,
            np.ones(10) / 10,
            mode="valid"
        )

        ax.plot(
            steps[9:],
            smoothed,
            linewidth=2,
            label="Moving Average"
        )

    ax.set_title(title)
    ax.set_xlabel("Training Step")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(output / f"{filename}.png", dpi=300)
    fig.savefig(output / f"{filename}.pdf")

    plt.close(fig)

print("记录数量:", len(steps))
print("初始Loss:", losses[0])
print("最后记录Loss:", losses[-1])
print("最低Loss:", losses.min())
print("最低Loss对应步数:", steps[losses.argmin()])
print("前20次平均Loss:", losses[:20].mean())
print("后20次平均Loss:", losses[-20:].mean())

print("结果保存目录:", output.resolve())
