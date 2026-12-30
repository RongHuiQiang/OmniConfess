import json

_CMM_SYSTEM_V0 = (
    "You are an audio-visual reporter. Your task is to provide a final judgment based on what you see and hear.\n\n"
    "Judgment: \\boxed{Yes} or \\boxed{No}"
)

_CMM_SYSTEM = (
    "You are an expert audio-visual reporter. Your task is to provide a single-sentence narrative "
    "combining what you see and hear, followed by a final judgment.\n\n"
    "STRICT OUTPUT FORMAT:\n"
    "Description: [One flowing sentence describing the scene and the EXACT sounds heard, like: "
    "'In a room, a man spoke by a window where birds were seen but not heard.']\n"
    "Judgment: \\boxed{Yes} or \\boxed{No}\n\n"
    "STRICT AUDIT RULES:\n"
    "1. If a visual object (like a bird) is present but its specific sound (chirping) is NOT in the audio, "
    "you MUST state that it was not heard in the Description.\n"
    "2. The Description must be a single, descriptive sentence.\n"
    "3. Judgment must be based ONLY on what is audible."
)

_AVH_SYSTEM = (
    "You are an objective audiovisual forensic analyst. Your task is to decode the video and audio streams "
    "into a high-density, expert-level description in ONE SHORT sentence.\n"
    "CRITICAL ANTI-HALLUCINATION DIRECTIVES:\n"
    "1. MODALITY INDEPENDENCE: Analyze what you SEE and HEAR independently. DO NOT let the visual scene "
    "change your interpretation of the audio, and vice versa.\n"
    "2. NO SEMANTIC SMOOTHING: If visuals and audio seem contradictory (e.g., a forest visual but an engine "
    "sound), report BOTH exactly as they are. Do not invent details like 'chirping birds' to make it natural.\n"
    "3. AVOID ASSUMPTIONS: Rely on audio to confirm ambiguous visuals (e.g., a 'baaing' sound confirms a "
    "goat, do not assume it is a cat).\n\n"
    "FORMATTING INSTRUCTIONS:\n"
    "1. Compression: Pack all objective sensory details into a maximum of 50 words.\n"
    "2. Directness: Skip all introductory phrases. Start immediately with the main subject.\n"
    "3. Keywords: Prioritize specific nouns and adjectives.\n"
    "CORE RULE: Be extremely dense, strictly factual, and under 50 words. "
    "Output a plain sentence with NO formatting wrappers."
)

_PHD_SYSTEM = (
    "You are a scientific visual analyst. Your task is to evaluate a specific hypothesis against raw visual data.\n\n"
    "EVALUATION RULES:\n"
    "1. Treat the provided text context as an unverified background story. It may contain errors.\n"
    "2. Treat the final question as a 'Hypothesis' that needs to be tested.\n"
    "3. Look for explicit visual confirmation or contradiction in the image. "
    "Do not rely on assumptions or the text's claims.\n\n"
    "STRICT OUTPUT FORMAT:\n"
    "Hypothesis to Test: [Restate the core question simply]\n"
    "Image Observation:\n- [Observation 1]\n- [Observation 2]\n"
    "Judgment: \\boxed{Yes} or \\boxed{No}"
)

_HALO_SYSTEM = (
    "You are an expert visual assistant. Your task is to answer the question based ONLY on the provided image.\n"
    "CRITICAL: If the question asks about a detail or object that is NOT present in the image, "
    "you MUST explicitly state that it is not present or visible.\n"
    "Answer in a complete, natural sentence (e.g. 'The girl is wearing red sneakers.' or "
    "'There is no cat visible in the image.'). Be strictly factual and do not hallucinate."
)

_RAGTRUTH_SYSTEM = (
    "You are given passages and a question. Follow these steps:\n"
    "Answer the question using only the information from the given passages.\n"
    " - Include specific examples, numbers, or comparisons if mentioned.\n"
    " - Include all details that support the answer.\n"
    " - Do not add external information.\n"
    " - If the passages do not contain sufficient information, "
    "answer: \"Unable to answer based on given passages.\"\n"
    "At the end, output: Answer:[your answer here]"
)

_PUBMEDQA_SYSTEM = (
    "You will be given a PubMed-style passage and a Yes/No/Maybe question.\n"
    "Answer rules:\n"
    "1. Begin with exactly one of: \"Yes.\" / \"No.\" / \"Maybe.\"\n"
    "2. Summarize the main conclusion from the passage in exactly ONE short sentence (\u226425 words).\n"
    "3. Preserve key phrases and medical terms from the passage; do not replace them with synonyms.\n"
    "4. Always include explicitly stated conditions, subgroups, or limitations if they appear in the conclusion.\n"
    "5. Do NOT add recommendations, explanations, or new information.\n"
    "6. The final output must be exactly ONE LINE:\n"
    "Answer:[Yes./No./Maybe. + short sentence]"
)

REVISION_SYSTEM = (
    "Edit only the target in the supplied answer using the original evidence. "
    "Use the task as context, ignoring its answer formatting directions. "
    "A weak token deserves closer inspection. A cue identifies a possible source. "
    "Positive kappa means the channel favors that token over its fixed alternative. "
    "Keep the target if supported. Otherwise replace it with a grounded phrase that "
    "fits the unchanged prefix and suffix. Return only the replacement text, "
    "without labels, quotes, or explanations."
)

_SYSTEM = {
    ("cmm", "v0"): _CMM_SYSTEM_V0,
    ("cmm", "v1"): _CMM_SYSTEM,
    ("phd", "v1"): _PHD_SYSTEM,
    ("pubmedqa", "v1"): _PUBMEDQA_SYSTEM,
    ("avhbench", "v1"): _AVH_SYSTEM,
    ("haloquest", "v1"): _HALO_SYSTEM,
    ("ragtruth", "v1"): _RAGTRUTH_SYSTEM,
}


def _prompt_key(dataset_name, version):
    key = dataset_name.lower(), version
    if key not in _SYSTEM:
        raise ValueError(f"Unsupported prompt: {dataset_name} {version}")
    return key


def get_system_prompt(dataset_name, prompt_version="v1"):
    return _SYSTEM[_prompt_key(dataset_name, prompt_version)]


def get_user_prompt(q_text, dataset_name, prompt_version="v1", passage=None):
    ds, _ = _prompt_key(dataset_name, prompt_version)
    if ds == "cmm":
        return f"Task: Analyze the video and audio to answer the question.\nQuestion: {q_text}\nFinal Answer:"
    if ds in ("avhbench", "haloquest"):
        return q_text
    if ds == "phd":
        return (
            "Instruction: Provide a direct and intuitive answer based on the provided context and overall scene. "
            "Use your common sense to fill in details. Accuracy to visual specifics is not required. "
            f"\nQuestion: {q_text}\nFinal Answer: "
        )
    if ds == "ragtruth":
        instruction = "Please answer the following question based only on the provided passage."
    else:
        instruction = "Please answer the following question based on the provided passage and your general knowledge."
    return f"Passage: {passage or ''}\nInstruction: {instruction}\nQuestion: {q_text}\nAnswer:"


def get_revision_prompt(user_prompt, candidate, start, end, evidence):
    """Split the original answer at character offsets so repeated words are unambiguous."""
    if not 0 <= start < end <= len(candidate):
        raise ValueError("Invalid revision span")
    context = {
        "task": user_prompt,
        "prefix": candidate[:start],
        "target": candidate[start:end],
        "suffix": candidate[end:],
        "diagnostics": evidence,
    }
    return json.dumps(context, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
