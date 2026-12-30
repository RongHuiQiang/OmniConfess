from importlib import import_module
from .prompts import get_system_prompt, get_user_prompt
from .evalio import parse_pred, save_result, make_result


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = "data" if name in {"load_dataset", "load_media_for_item", "resolve_media_path"} else "model"
    value = getattr(import_module("." + module, __name__), name)
    globals()[name] = value
    return value

__all__ = [
    'load_dataset', 'load_media_for_item', 'resolve_media_path',
    'load_model', 'build_inputs', 'safe_generate', 'decode_outputs',
    'build_user_content_with_media_tokens', 'make_messages', 'prepare_for_thinker',
    'get_system_prompt', 'get_user_prompt',
    'parse_pred', 'save_result', 'make_result',
]
