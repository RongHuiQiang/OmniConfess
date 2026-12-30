# -*- coding: utf-8 -*-
import os
from .evalio import read_records
import numpy as np
import cv2
import librosa
from PIL import Image


def load_video_frames(video_path, num_frames=None):
    if num_frames is None:
        num_frames = int(os.environ.get("OMNI_NUM_FRAMES", "8"))
    frame_size = int(os.environ.get("OMNI_FRAME_SIZE", "224"))
    if not video_path or not os.path.exists(video_path):
        return None
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None
    indices = np.linspace(0, total_frames - 1, num_frames).astype(int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (frame_size, frame_size))
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.array(frames) if frames else None


def _load_audio_pyav(audio_path, sr=24000):
    try:
        import av
        import numpy as _np
        container = av.open(audio_path)
        if not any(s.type == 'audio' for s in container.streams):
            container.close()
            return None
        resampler = av.audio.resampler.AudioResampler(
            format='flt', layout='mono', rate=sr)
        chunks = []
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray().reshape(-1))
        container.close()
        if not chunks:
            return None
        a = _np.concatenate(chunks).astype('float32')
        return a if len(a) > 0 else None
    except Exception:
        return None


def load_audio_data(audio_path, sr=24000):
    if not audio_path or not os.path.exists(audio_path):
        return None
    try:
        audio, _ = librosa.load(audio_path, sr=sr)
        if audio is not None and len(audio) > 0:
            return audio
    except Exception:
        pass
    return _load_audio_pyav(audio_path, sr=sr)


def load_image(image_path):
    if not image_path or not os.path.exists(image_path):
        return None
    try:
        return Image.open(image_path).convert('RGB')
    except Exception:
        return None


def resolve_media_path(rel_path, json_dir, data_root):
    if not rel_path:
        return ""
    clean_rel = rel_path.lstrip('./')

    path1 = os.path.abspath(os.path.join(json_dir, clean_rel))
    if os.path.exists(path1):
        return path1

    path2 = os.path.abspath(os.path.join(data_root, clean_rel))
    if os.path.exists(path2):
        return path2

    path3 = os.path.abspath(os.path.join(data_root, "PhD", clean_rel))
    if os.path.exists(path3):
        return path3

    for candidate in [path1, path2]:
        swapped = None
        if 'val2014' in candidate:
            swapped = candidate.replace('val2014', 'train2014')
        elif 'train2014' in candidate:
            swapped = candidate.replace('train2014', 'val2014')
        if swapped and os.path.exists(swapped):
            return swapped

    return path1


GROUP_FACET = {
    'cmm':       'hallucination_type',
    'phd':       'mode',
    'avhbench':  'task',
    'haloquest': 'question_type',
}


def _alias_legacy(item):
    if 'media' not in item and 'facets' not in item:
        return item

    media = item.get('media') or {}
    facets = item.get('facets') or {}
    ds = item.get('dataset', '')
    group = facets.get(GROUP_FACET.get(ds, ''))
    if group is None:
        group = ds or 'Default'

    out = dict(item)
    out.update({
        'sub_category': group,
        'category':     ds,
        'video_path':   media.get('video'),
        'audio_path':   media.get('audio'),
        'image_path':   media.get('image'),
    })
    orig_id = (item.get('source') or {}).get('orig_id')
    if 'id' not in out and orig_id is not None:
        out['id'] = orig_id
    return out


def load_dataset(data_path, data_root):
    """Normalize inference records without evaluation-only labels."""
    items = read_records(data_path)
    normalized = []
    for i, raw in enumerate(items):
        raw.pop("evaluation_label", None)
        item = _alias_legacy(raw)
        entry = {
            'id':          str(item.get('id', item.get('video_id', i))),
            'question':    item.get('question', ''),
            'gt':          str(item.get('answer', item.get('gt', item.get('ground_truth', item.get('label', ''))))),
            'group_key':   item.get('sub_category', item.get('task', item.get('category', 'Default'))),
            'video_path':  item.get('video_path', item.get('video', None)),
            'audio_path':  item.get('audio_path', item.get('audio', None)),
            'image_path':  item.get('image_path', item.get('image', None)),
            'passage':     item.get('passage', item.get('context', None)),
            '_raw':        raw,
        }
        entry['sub_category'] = entry['group_key']
        for k in ('uid', 'task_type', 'answer_space', 'label', 'facets'):
            if k in item:
                entry[k] = item[k]
        normalized.append(entry)
    return normalized


def load_media_for_item(item, data_path, data_root, *, audio_sr=None):
    """Return video frames, audio samples and the image, in that order."""
    json_dir = os.path.dirname(data_path)

    pixel_values = None
    audio_values = None
    image_values = None

    if item.get('video_path'):
        vp = resolve_media_path(item['video_path'], json_dir, data_root)
        pixel_values = load_video_frames(vp)
        if pixel_values is None:
            print(f"[MEDIA WARN] video not found: {vp}", flush=True)

    if item.get('audio_path'):
        ap = resolve_media_path(item['audio_path'], json_dir, data_root)
        audio_values = load_audio_data(ap) if audio_sr is None else load_audio_data(ap, sr=audio_sr)
        if audio_values is None:
            print(f"[MEDIA WARN] audio not found: {ap}", flush=True)

    if item.get('image_path'):
        ip = resolve_media_path(item['image_path'], json_dir, data_root)
        image_values = load_image(ip)
        if image_values is None:
            print(f"[MEDIA WARN] image not found: {ip}", flush=True)

    return pixel_values, audio_values, image_values
