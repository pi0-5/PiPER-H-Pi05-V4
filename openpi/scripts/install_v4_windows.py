import argparse
import ast
from pathlib import Path
import shutil

BLOCK = '''
# PIPER_V4_COMPLETE_WINDOWS
class PiperV4CompleteWindows:
    """Keep complete action chunks without deleting any stored frames."""

    def __init__(self, dataset, horizon, action_keys):
        self.dataset = dataset
        self.horizon = int(horizon)
        self.action_keys = tuple(action_keys)
        if self.horizon < 1 or not self.action_keys:
            raise ValueError("Invalid V4 action window configuration")
        bounds = dataset.episode_data_index
        starts = np.asarray(bounds["from"], dtype=np.int64)
        ends = np.asarray(bounds["to"], dtype=np.int64)
        if starts.ndim != 1 or starts.shape != ends.shape or not len(starts):
            raise ValueError("Invalid episode boundaries")
        if starts[0] != 0 or ends[-1] != len(dataset) or np.any(ends <= starts) or np.any(starts[1:] != ends[:-1]):
            raise ValueError("Noncontiguous episode boundaries; refusing V4 training")
        self.indices = np.concatenate([
            np.arange(a, max(a, b - self.horizon + 1), dtype=np.int64)
            for a, b in zip(starts, ends)
        ])
        if not len(self.indices):
            raise ValueError("No complete V4 action windows")
        logging.info("V4 complete windows: %d/%d; excluded %d starts", len(self.indices), len(dataset), len(dataset)-len(self.indices))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample = self.dataset[int(self.indices[index])]
        for key in self.action_keys:
            mask_key = key + "_is_pad"
            if mask_key not in sample:
                raise RuntimeError("V4 cannot verify padding mask: " + mask_key)
            mask = np.asarray(sample[mask_key])
            if mask.shape != (self.horizon,) or np.any(mask):
                raise RuntimeError("V4 action window has invalid padding: " + key)
            action = np.asarray(sample[key])
            if action.shape != (self.horizon, 7) or not np.isfinite(action).all():
                raise RuntimeError("V4 invalid action shape or values: " + key)
        return sample


'''
HOOK = '''    if repo_id in ("zhiku/piper_real_red_blue_v4", "zhiku/piper_real_red_blue_val_v4"):
        dataset = PiperV4CompleteWindows(dataset, action_horizon, data_config.action_sequence_keys)

'''

def patch(source):
    if '# PIPER_V4_COMPLETE_WINDOWS' in source:
        if HOOK not in source or BLOCK not in source:
            raise RuntimeError('Existing V4 patch differs; inspect manually')
        return source
    marker = 'def create_torch_dataset('
    hook_marker = '    if data_config.prompt_from_task:\n        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])'
    if source.count(marker) != 1 or source.count(hook_marker) != 1:
        raise RuntimeError('Unexpected loader source; no changes made')
    result = source.replace(marker, BLOCK + marker, 1).replace(hook_marker, HOOK + hook_marker, 1)
    ast.parse(result)
    return result

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--apply', action='store_true')
    args = p.parse_args()
    file = args.project / 'src/openpi/training/data_loader.py'
    source = file.read_text()
    result = patch(source)
    if result == source:
        print('V4 window patch already installed')
    elif not args.apply:
        print('Patch compatible; dry run only')
    else:
        backup = file.with_suffix('.py.before_v4_windows.bak')
        if backup.exists():
            raise RuntimeError('Backup already exists; refusing overwrite')
        shutil.copy2(file, backup)
        temp = file.with_suffix('.py.v4tmp')
        temp.write_text(result)
        temp.replace(file)
        print('V4 window patch installed; backup:', backup)
    print('NO TRAINING STARTED')
