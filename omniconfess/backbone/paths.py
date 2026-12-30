import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = os.path.join(REPO_ROOT, 'OmniHalluBench')

MODEL_ROOT = os.environ.get('MMHALU_MODEL_ROOT')


def resolve_model(hf_id):
    """Prefer a local checkpoint under MMHALU_MODEL_ROOT, then use the Hub ID."""
    if not MODEL_ROOT:
        return hf_id
    name = hf_id.split('/')[-1]
    candidates = [
        hf_id,
        name,
        name.lower().replace('-', '_').replace('.', '_'),
        name.lower().replace('-', '_'),
    ]
    for c in candidates:
        p = os.path.join(MODEL_ROOT, c)
        if os.path.isdir(p):
            return p
    return hf_id


def repo_path(*parts):
    return os.path.join(REPO_ROOT, *parts)
