import torch
from transformers import LogitsProcessor


class ThreeStageConfessProcessor(LogitsProcessor):
    def __init__(self, tokenizer, prompt_len):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.used = False
        self.record = None

    def confess(self, prefix_ids):
        raise NotImplementedError

    def decide(self, full_view, confess_signal):
        raise NotImplementedError

    def _at_decision(self, gen, am):
        raise NotImplementedError

    @torch.inference_mode()
    def __call__(self, input_ids, scores):
        if self.used:
            return scores
        gen = input_ids[0, self.prompt_len:].tolist()
        logits = scores[0].float()
        am = int(logits.argmax().item())

        if not self._at_decision(gen, am):
            return scores

        lp = torch.log_softmax(logits, dim=-1)
        ly_full, ln_full = (lp[t].item() for t in self.class_ids)
        full_view = dict(am=am, ly_full=ly_full, ln_full=ln_full,
                         margin_full=ly_full - ln_full, dec_index=len(gen))

        confess_signal = self.confess(gen)

        forced, record = self.decide(full_view, confess_signal)
        scores[0][:] = float('-inf')
        scores[0][forced] = 0.0

        self.used = True
        self.record = record
        return scores


@torch.inference_mode()
def teacher_force_lp(model, clean_view, prefix_ids, token_ids):
    ids = torch.cat([clean_view['input_ids'][0],
                     torch.tensor(prefix_ids, dtype=torch.long,
                                  device=clean_view['input_ids'].device)],
                    dim=0).unsqueeze(0)
    kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
    for k in ('pixel_values_images', 'pixel_values', 'image_grid_thw',
              'pixel_values_videos', 'video_grid_thw',
              'video_second_per_grid', 'input_features',
              'feature_attention_mask'):
        if k in clean_view:
            kw[k] = clean_view[k]
    logits = model.thinker(**kw).logits[0, -1].float()
    lp = torch.log_softmax(logits, dim=-1)
    return [lp[t].item() for t in token_ids]


def _greedy_ids(model, tokenizer, view, max_new_tokens):
    prompt = view["input_ids"]
    if prompt.shape[0] != 1 or prompt.shape[1] == 0:
        raise ValueError("Expected one nonempty prompt")
    output = model.thinker.generate(
        **view, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        num_return_sequences=1, repetition_penalty=1.0,
        pad_token_id=tokenizer.eos_token_id, return_dict_in_generate=False,
    )
    ids = output[0, prompt.shape[1]:].tolist()
    generated = len(ids)
    eos = getattr(model.thinker.generation_config, "eos_token_id", None)
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
    stops.add(tokenizer.eos_token_id)
    if ids and ids[-1] in stops:
        ids.pop()
    if set(ids).intersection(tokenizer.all_special_ids):
        raise ValueError("Unexpected special token inside the answer")
    return ids, generated


@torch.inference_mode()
def greedy_anchor(model, tokenizer, clean_view, max_new_tokens):
    """Freeze a greedy answer and its strongest alternative at every position."""
    token_pairs, score_pairs = [], []

    def capture(module, inputs, output):
        logits = output.logits[0, -1].float()
        chosen = logits.argmax().view(1)
        lp = torch.log_softmax(logits, dim=-1)
        selected = lp.gather(0, chosen)
        lp.scatter_(0, chosen, float("-inf"))
        other = lp.argmax().view(1)
        token_pairs.append(torch.cat((chosen, other)))
        score_pairs.append(torch.cat((selected, lp.gather(0, other))))

    handle = model.thinker.register_forward_hook(capture)
    try:
        ids, generated = _greedy_ids(model, tokenizer, clean_view, max_new_tokens)
    finally:
        handle.remove()

    n = len(ids)
    if not n or len(token_pairs) != generated:
        raise ValueError("Expected one raw logit vector per step and a nonempty answer")
    greedy, alt_ids = torch.stack(token_pairs[:n], dim=1).tolist()
    if ids != greedy:
        raise ValueError("Generated answer differs from raw greedy decoding")
    lp, alt_lp = torch.stack(score_pairs[:n], dim=1).tolist()
    return dict(ids=ids, alt_ids=alt_ids, lp=lp, alt_lp=alt_lp, generated_tokens=generated)


@torch.inference_mode()
def teacher_force_pairs(model, clean_view, ids, alt_ids):
    """Score both frozen token sequences under the original answer prefixes."""
    if not ids or len(ids) != len(alt_ids) or any(i == j for i, j in zip(ids, alt_ids)):
        raise ValueError("Expected distinct candidate and alternative IDs per position")
    prompt = clean_view["input_ids"]
    if prompt.shape[0] != 1 or prompt.shape[1] == 0:
        raise ValueError("Expected one nonempty prompt")
    prefix = prompt.new_tensor([ids[:-1]])
    view = dict(clean_view)
    view["input_ids"] = torch.cat((prompt, prefix), dim=1)
    mask = view.get("attention_mask")
    if mask is not None:
        view["attention_mask"] = torch.cat((mask, mask.new_ones(prefix.shape)), dim=1)
    logits = model.thinker(**view, use_cache=False).logits[0, prompt.shape[1] - 1:]
    if logits.shape[0] != len(ids):
        raise ValueError("Rescoring positions do not match the frozen candidate")
    targets = torch.tensor([ids, alt_ids], device=logits.device, dtype=torch.long).t()
    pairs = torch.cat([
        torch.log_softmax(block.float(), dim=-1).gather(1, tokens)
        for block, tokens in zip(logits.split(64), targets.split(64))
    ])
    lp, alt_lp = pairs.t().tolist()
    return lp, alt_lp


@torch.inference_mode()
def greedy_replacement(model, tokenizer, clean_view, max_new_tokens):
    ids, generated = _greedy_ids(model, tokenizer, clean_view, max_new_tokens)
    return tokenizer.decode(ids, clean_up_tokenization_spaces=False), generated
