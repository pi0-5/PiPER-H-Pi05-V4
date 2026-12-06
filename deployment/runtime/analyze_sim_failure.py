import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

cfg = json.loads(
    (ROOT / "configs/piper_h_hardware.json").read_text()
)

hardware = np.radians(
    np.asarray(cfg["hardware_joint_limits_deg"])
)

sdk = np.asarray(
    cfg["sdk_joint_limits_rad"]
)

lower = np.maximum(hardware[:, 0], sdk[:, 0])
upper = np.minimum(hardware[:, 1], sdk[:, 1])

base = ROOT / "results/sim_closed_loop"

selected = {}

for folder in sorted(base.iterdir()):

    summary_path = folder / "summary.json"

    if not summary_path.exists():
        continue

    summary = json.loads(summary_path.read_text())

    selected[summary["task"]] = (
        folder, summary
    )

images = []
results = []

for task, (folder, summary) in selected.items():

    print(f"\n========== {task.upper()} ==========")

    print("Experiment:", folder.name)
    print("Status:", summary["status"])
    print("Error:", summary["error"])

    predictions = sorted(
        folder.glob("prediction_*.npz")
    )

    for path in predictions:

        with np.load(path, allow_pickle=False) as data:

            state = data["state"]
            actions = data["actions"]

        q = actions[:, :6]

        below = q < lower
        above = q > upper

        invalid = below | above

        print("\nPrediction:", path.name)

        print(
            "Current joints:",
            np.round(np.degrees(state[:6]), 3)
        )

        print(
            "Violations per joint:",
            invalid.sum(axis=0)
        )

        print(
            "First 3 steps violations:",
            int(invalid[:3].sum())
        )

        print(
            "Gripper min/max (mm):",
            np.round(
                [actions[:, 6].min()*1000,
                 actions[:, 6].max()*1000],
                4
            )
        )

        details = []

        for j in range(6):

            indices = np.flatnonzero(
                invalid[:, j]
            )

            if len(indices) == 0:
                continue

            print(f"\nJ{j+1} exceeded limits")

            print(
                "Allowed:",
                np.round(
                    np.degrees([
                        lower[j],
                        upper[j]
                    ]), 3
                )
            )

            print(
                "Predicted range:",
                np.round(
                    np.degrees([
                        q[:, j].min(),
                        q[:, j].max()
                    ]), 3
                )
            )

            print(
                "Invalid steps:",
                (indices + 1).tolist()
            )

            details.append({
                "joint": j + 1,
                "invalid_steps": (
                    indices + 1
                ).tolist(),
                "minimum_deg": float(
                    np.degrees(q[:, j].min())
                ),
                "maximum_deg": float(
                    np.degrees(q[:, j].max())
                )
            })

        results.append({
            "task": task,
            "prediction": path.name,
            "position_violations": int(
                invalid.sum()
            ),
            "first_three_violations": int(
                invalid[:3].sum()
            ),
            "details": details
        })

    for path in sorted(folder.glob("frame_*.png")):

        images.append((
            task + " " + path.stem,
            Image.open(path).convert("RGB")
        ))

output = ROOT / "results/sim_failure_analysis"

output.mkdir(parents=True, exist_ok=True)

if images:

    width, height = 320, 240
    columns = 4
    rows = (len(images) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * width, rows * (height + 30)),
        "#202020"
    )

    draw = ImageDraw.Draw(sheet)

    for i, (label, image) in enumerate(images):

        x = (i % columns) * width
        y = (i // columns) * (height + 30)

        sheet.paste(
            image.resize((width, height)),
            (x, y)
        )

        draw.text(
            (x + 8, y + height + 8),
            label,
            fill="white"
        )

    sheet.save(output / "visual_sequence.png")

(output / "failure_report.json").write_text(
    json.dumps(results, indent=2)
)

print("\n========== ANALYSIS COMPLETE ==========")

print("Saved:", output)
print("No model inference performed")
print("No robot motion performed")
