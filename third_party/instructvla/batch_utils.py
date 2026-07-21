import torch
from typing import List
import numpy as np

from utils import (
    DEFAULT_SYSTEM_MESSAGE,
    build_pixel_values,
    normalize,
)

IGNORE_INDEX = -100
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

@torch.no_grad()
def _encode_cot_tokens(vla, cot: str) -> torch.Tensor:
    """Encode a single COT string into token ids (1D tensor, on vlm device)."""
    cot_token_ids = vla.processor.tokenizer(
        cot + " ",
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids.to(vla.vlm.device)
    return cot_token_ids[0]


def instructvla_forward_batch(
    vla,
    images_np: List[np.ndarray],       # list of (H,W,3) uint8
    image_tensors: torch.Tensor,       # [B,3,H,W] patched tensors
    instructions: List[str],           # len B
    cots: List[str],                   # len B
):
    """Batched version of instructvla_forward.

    This mirrors utils.instructvla_forward but runs the VLM + action_model
    on a whole batch of samples at once.

    Returns:
      - samples: Tensor[B, T_action, 7]
      - loss_cot: scalar language loss (mean over batch)
    """

    assert len(images_np) == len(instructions) == len(cots)
    B = len(images_np)
    assert image_tensors.shape[0] == B, "image_tensors batch size must match texts"

    # 1) build per-sample conversations and preprocess individually,
    #    then pad into a batch.
    conv_list = []
    for img_np, instr, cot in zip(images_np, instructions, cots):
        conv = [
            {"role": "system", "content": DEFAULT_SYSTEM_MESSAGE},
            {
                "role": "user",
                "content": f"What action should the robot take to {instr}? First answer my question.",
                "image": [{"np_array": img_np}],
            },
            {
                "role": "assistant",
                "content": cot + " " + "".join(vla.processor.tokenizer.new_tokens),
            },
        ]
        conv_list.append(conv)

    # each conv is a single conversation; preprocess one by one
    input_ids_list = []
    labels_list = []

    for conv in conv_list:
        single_inputs = vla.processor.preprocess_inputs_and_labels({"prompt": conv})
        # preprocess_inputs_and_labels currently returns 1D input_ids/labels
        # for a single example.
        input_ids_list.append(single_inputs["input_ids"])
        labels_list.append(single_inputs["labels"])

    # pad to batch [B, T_max]
    from torch.nn.utils.rnn import pad_sequence

    pad_id = getattr(vla.processor.tokenizer, "pad_token_id", 0)
    input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_id).to(vla.vlm.device)
    labels = pad_sequence(labels_list, batch_first=True, padding_value=IGNORE_INDEX).to(vla.vlm.device)

    # 2) COT-only supervision: mask labels outside COT span for each sample
    B, T = input_ids.shape
    new_labels = torch.full_like(labels, fill_value=-100)

    for b in range(B):
        cot = cots[b]
        cot_seq = _encode_cot_tokens(vla, cot)  # [L_c]
        seq = input_ids[b]

        len_cot = cot_seq.shape[0]
        len_input = seq.shape[0]
        start_idx = -1
        for i in range(len_input - len_cot, -1, -1):
            if torch.equal(seq[i : i + len_cot], cot_seq):
                start_idx = i
                break
        if start_idx >= 0:
            new_labels[b, start_idx : start_idx + len_cot] = labels[b, start_idx : start_idx + len_cot]

    labels = new_labels
    # print(new_labels)
    autocast_dtype = torch.bfloat16

    # 3) image encoding (pixel_values) for whole batch
    # NOTE: build_pixel_values returns [N_tiles, 3, S, S] per image.
    # For the VLM we concatenate tiles along batch dimension so that
    # pixel_values has shape [B * N_tiles, 3, S, S], which matches
    # the SigLIP vision backbone expectation of 4D input.
    pixel_values_list = []
    tiles_per_image = []
    for b in range(B):
        pv = build_pixel_values(image_tensors[b], vla.processor, device=vla.vlm.device)
        # pv: [N_tiles_b, 3, S, S]
        pixel_values_list.append(pv)
        tiles_per_image.append(pv.shape[0])

    # concatenate all tiles along batch dimension -> [sum_b N_tiles_b, 3, S, S]
    pixel_values = torch.cat(pixel_values_list, dim=0)

    # 4) VLM forward
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=True):
        attention_mask = input_ids.ne(-10)
        output = vla.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_flags=torch.ones((input_ids.shape[0], 1), device=input_ids.device),
            labels=labels,
            past_key_values=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=True,
        )

    loss_cot = output.loss

    # 5) extract meta_feature for each sample in batch
    last_hidden_states = output.hidden_states[-1]  # [B,T,D]
    meta_feature_mask = (input_ids >= vla.min_meta_token) & (input_ids <= vla.max_meta_token)
    meta_feature = last_hidden_states[meta_feature_mask].view(
        meta_feature_mask.size(0), -1, last_hidden_states.shape[-1]
    )  # [B, N_meta, D]

    # 6) batch sys1 (dino) features
    # resize patched images to 224x224 in batch
    image_resized = torch.nn.functional.interpolate(
        image_tensors.to(vla.vlm.device),
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )  # [B,3,224,224]

    # normalize supports [C,H,W]; we loop over batch and stack to keep original semantics
    dino_list = []
    for b in range(B):
        dino_list.append(normalize(image_resized[b], mean=[
            float(x) for x in [*IMAGENET_MEAN]
        ], std=[
            float(x) for x in [*IMAGENET_STD]
        ]))
    dino_batch = torch.stack(dino_list, dim=0).to(vla.vlm.device)

    sys1_pixel_values = dict(dino=dino_batch)

    with torch.autocast("cuda", dtype=autocast_dtype, enabled=True):
        samples = vla.action_model.sampling(
            latent_action=meta_feature,
            pixel_values=sys1_pixel_values,
        )

    return samples, loss_cot
