from lib.test.utils import TrackerParams
import os
from lib.test.evaluation.environment import env_settings
from lib.config.seqtrack.config import cfg, update_config_from_file

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    raise ImportError("Please install huggingface_hub: pip install huggingface_hub")


def parameters(yaml_name: str, start_epoch=1, end_epoch=10):
    params = TrackerParams()
    env = env_settings()
    prj_dir = env.prj_dir

    # Load YAML config
    yaml_file = os.path.join(prj_dir, f'experiments/seqtrack/{yaml_name}.yaml')
    update_config_from_file(yaml_file)
    params.cfg = cfg
    print("Loaded config:", cfg)

    # Assign parameters
    params.yaml_name = yaml_name
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Hugging Face repo setup
    repo_id = getattr(cfg.TRAIN, 'HF_REPO', None)
    if repo_id is None:
        raise ValueError("TRAIN.HF_REPO must be specified in the YAML config file.")

    token = getattr(cfg.TRAIN, 'HF_TOKEN', None)

    # Download all checkpoints in the given range
    checkpoints = []
    print(f"Downloading checkpoints {start_epoch} → {end_epoch} from {repo_id} ...")

    for epoch in range(start_epoch, end_epoch + 1):
        filename = f"train/seqtrack/{yaml_name}/SEQTRACK_ep{epoch:04d}.pth.tar"
        print(f"  ↓ Downloading {filename}")
        checkpoint_local = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
        checkpoints.append(checkpoint_local)
        print(f"    ✔ Saved to: {checkpoint_local}")

    # Last checkpoint used by default
    params.checkpoint = checkpoints[-1]
    params.all_checkpoints = checkpoints
    params.save_all_boxes = False

    print(f"\n✅ Downloaded {len(checkpoints)} checkpoints successfully!")
    return params
from lib.test.utils import TrackerParams
import os
from lib.test.evaluation.environment import env_settings
from lib.config.seqtrack.config import cfg, update_config_from_file

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    raise ImportError("Please install huggingface_hub: pip install huggingface_hub")


def parameters(yaml_name: str, start_epoch=1, end_epoch=10):
    params = TrackerParams()
    env = env_settings()
    prj_dir = env.prj_dir

    # Load YAML config
    yaml_file = os.path.join(prj_dir, f'experiments/seqtrack/{yaml_name}.yaml')
    update_config_from_file(yaml_file)
    params.cfg = cfg
    print("Loaded config:", cfg)

    # Assign parameters
    params.yaml_name = yaml_name
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Hugging Face repo setup
    repo_id = getattr(cfg.TRAIN, 'HF_REPO', None)
    if repo_id is None:
        raise ValueError("TRAIN.HF_REPO must be specified in the YAML config file.")

    token = getattr(cfg.TRAIN, 'HF_TOKEN', None)

    # Download all checkpoints in the given range
    checkpoints = []
    print(f"Downloading checkpoints {start_epoch} → {end_epoch} from {repo_id} ...")

    for epoch in range(start_epoch, end_epoch + 1):
        filename = f"train/seqtrack/{yaml_name}/SEQTRACK_ep{epoch:04d}.pth.tar"
        print(f"  ↓ Downloading {filename}")
        checkpoint_local = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
        checkpoints.append(checkpoint_local)
        print(f"    ✔ Saved to: {checkpoint_local}")

    # Last checkpoint used by default
    params.checkpoint = checkpoints[-1]
    params.all_checkpoints = checkpoints
    params.save_all_boxes = False

    print(f"\n✅ Downloaded {len(checkpoints)} checkpoints successfully!")
    return params
