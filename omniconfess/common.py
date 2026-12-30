import os
import time
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def token_logprobs(gen_ids, scores):
    """Return NaN at positions with a nonfinite selected logit."""
    out = []
    for tid, logits in zip(gen_ids.tolist(), scores):
        logits = logits.float()
        if logits.dim() > 1:
            logits = logits[0]
        if not torch.isfinite(logits[tid]):
            lp = float('nan')
        else:
            lp = torch.log_softmax(logits, dim=-1)[tid]
        out.append(round(lp.item(), 4))
    return out


def attach_record(result, rec_extra, gen_ids, logp_list, input_len,
                  record_process):
    if record_process:
        result['record_process'] = True
        result['cf'] = rec_extra
        if gen_ids is not None:
            cum = float(np.nansum(logp_list))
            result['token_ids'] = gen_ids.tolist()
            result['logp_list'] = logp_list
            result['cumulative_logprob'] = round(cum, 4)
            result['norm_logp'] = round(cum / (len(gen_ids) + 1e-8), 4)
            result['input_len'] = int(input_len)
            result['output_tokens'] = int(len(gen_ids))
    return result


def write_time(time_path, file_name, t_start, total_tokens):
    with open(os.path.join(time_path, file_name + '.txt'), 'w') as f:
        f.write(f'total_time: {time.time()-t_start:.2f}s\n'
                f'total_output_tokens: {total_tokens}\n')
