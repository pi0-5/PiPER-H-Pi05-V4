import json
from pathlib import Path
from datetime import datetime


class ExperimentLogger:

    def __init__(self, root):

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        self.folder = Path(root) / stamp

        self.folder.mkdir(
            parents=True,
            exist_ok=False
        )

        self.events = self.folder / "events.jsonl"

        self.count = 0

    def log(self, event, **data):

        record = {
            "index": self.count,
            "time": datetime.now().isoformat(),
            "event": event,
            **data
        }

        with self.events.open(
            "a", encoding="utf-8"
        ) as f:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

        self.count += 1

    def save_summary(self, summary):

        path = self.folder / "summary.json"

        path.write_text(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
                allow_nan=False
            ),
            encoding="utf-8"
        )

        return path
