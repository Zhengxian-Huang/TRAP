import torch
import torch.nn.functional as F
from torchvision.transforms.functional import resize as tv_resize, crop as tv_crop
from torchvision.transforms import InterpolationMode
from transformers.modeling_outputs import CausalLMOutputWithPast
import torchvision
from PIL import Image
import numpy as np
from vla.eagle_utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SIGLIP_MEAN,
    SIGLIP_STD,
)

DEFAULT_SYSTEM_MESSAGE = "You are a helpful assistant."


def dynamic_preprocess_torch(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    """
    image: torch.Tensor, shape [C, H, W], range [0,1] or [0,255]
    returns: list of torch.Tensor, each [C, image_size, image_size]
    """
    C, orig_height, orig_width = image.shape
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio_v2_torch(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image (torchvision expects [C, H, W])
    # print(type(image))
    resized_img = tv_resize(image, [target_height, target_width], interpolation=InterpolationMode.BICUBIC, antialias=True)
    # print("Resized image size:", [target_height, target_width])

    processed_images = []
    grid_w = target_width // image_size
    grid_h = target_height // image_size
    for i in range(blocks):
        x = (i % grid_w) * image_size
        y = (i // grid_w) * image_size
        split_img = tv_crop(resized_img, y, x, image_size, image_size)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = tv_resize(image, [image_size, image_size], interpolation=InterpolationMode.BICUBIC, antialias=True)
        processed_images.append(thumbnail_img)
    return processed_images



def find_closest_aspect_ratio_v2_torch(aspect_ratio, target_ratios, width, height, image_size):
    """
    torch version, all computation with torch/tensor for autograd
    """
    best_factor = torch.tensor(float('-inf'))
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        area_ratio = (ratio[0] * ratio[1] * image_size * image_size) / area
        area_factor = min(area_ratio, 0.6)
        ratio_factor = min(target_aspect_ratio / aspect_ratio, aspect_ratio / target_aspect_ratio)
        factor_based_on_area_n_ratio = area_factor * ratio_factor
        if factor_based_on_area_n_ratio > best_factor:
            best_factor = factor_based_on_area_n_ratio
            best_ratio = ratio
    return best_ratio

def normalize(images, mean, std):
    # images: torch.Tensor [C,H,W]
    # mean/std: 序列或 tensor，长度为 3
    if isinstance(mean, (list, tuple)):
        mean = torch.tensor(mean, device=images.device, dtype=images.dtype).view(-1, 1, 1)
    else:
        mean = mean.to(device=images.device, dtype=images.dtype).view(-1, 1, 1)

    if isinstance(std, (list, tuple)):
        std = torch.tensor(std, device=images.device, dtype=images.dtype).view(-1, 1, 1)
    else:
        std = std.to(device=images.device, dtype=images.dtype).view(-1, 1, 1)

    # 保持 [C,H,W]
    images = (images - mean) / std
    return images


def build_pixel_values(image, processor, device=None):
    """
    依据 hijack_instructvla.py 与本文件中的动态预处理实现来构造 pixel_values。

    参数：
    - image: PIL.Image 或 torch.Tensor[C,H,W] (0-1 或 0-255)
    - processor: instructvla 的 processor，对齐以下字段：
        - config.dynamic_image_size: 是否动态切图
        - config.use_thumbnail: 动态切图时是否追加缩略图
        - image_size: 每个 tile 的目标边长
        - max_input_tiles: 最多 tiles 数
        - per_tile_len: 每个 tile 占用的 token 数
        - context_len: 文本 token 上下文上限（用于裁剪 tiles 数目）
        - norm_type: "imagenet" 或 其他(按 SigLIP 处理)
    - device: torch.device，可选

    返回：
    - pixel_values: torch.Tensor[T, 3, image_size, image_size]，bfloat16
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(image, Image.Image):
        im = torchvision.transforms.ToTensor()(image).to(device)
    else:
        im = image.to(device)

    # 保证范围在 [0,1]
    if im.dtype.is_floating_point:
        if im.max() > 1.5:
            im = im / 255.0
    else:
        im = im.float() / 255.0

    tiles = []
    dynamic_flag = getattr(processor.config, "dynamic_image_size", False)
    image_size = getattr(processor, "image_size", 448)
    max_tiles = getattr(processor, "max_input_tiles", 6)
    use_thumbnail = getattr(processor.config, "use_thumbnail", False)

    if dynamic_flag:
        max_input_tiles_limited_by_context = max_tiles
        per_tile_len = getattr(processor, "per_tile_len", 1024)
        context_len = getattr(processor, "context_len", 8192)
        while True:
            tiles = dynamic_preprocess_torch(
                im,
                image_size=image_size,
                max_num=min(max_tiles, max_input_tiles_limited_by_context),
                use_thumbnail=use_thumbnail,
            )
            if len(tiles) * per_tile_len < context_len:
                break
            max_input_tiles_limited_by_context -= 2
            if max_input_tiles_limited_by_context < 1:
                break
    else:
        resized = tv_resize(
            im,
            [image_size, image_size],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        tiles = [resized]

    # 与 build_transform 对齐：显式 resize + Normalize
    final_tiles = []
    for t in tiles:
        t_resized = tv_resize(
            t,
            [image_size, image_size],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        final_tiles.append(t_resized)

    if getattr(processor, "norm_type", "imagenet") == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    else:
        mean = torch.tensor(SIGLIP_MEAN, device=device).view(3, 1, 1)
        std = torch.tensor(SIGLIP_STD, device=device).view(3, 1, 1)

    final_tiles = [((t - mean) / std) for t in final_tiles]
    pixel_values = torch.stack(final_tiles, dim=0).to(dtype=torch.bfloat16)
    return pixel_values


def instructvla_forward(
    vla,
    image,
    image_tensor,
    instruction,
    cot,
):
    # 1) 构造包含系统+用户+assistant(COT)的对话
    prompt = [
        {"role": "system", "content": DEFAULT_SYSTEM_MESSAGE},
        {
            "role": "user",
            "content": f"What action should the robot take to {instruction}? First answer my question.",
            "image": [{'np_array': np.asarray(image)}],
        },
        {
            "role": "assistant",
            "content": cot + " " + "".join(vla.processor.tokenizer.new_tokens),
        },
    ]
    # print('cot', cot)
    # 2) 让 processor 生成 input_ids 和 labels（其中 labels 默认会对 prompt 之外部分做监督）
    inputs = vla.processor.preprocess_inputs_and_labels({"prompt": prompt})
    # inputs["input_ids"] / inputs["labels"] 形状: [T]
    input_ids = inputs["input_ids"].to(vla.vlm.device).unsqueeze(0)  # [1, T]
    # print(input_ids)
    # print(vla.processor.tokenizer.decode([40, 686, 3735, 705, 279, 6303, 12188, 16486, 13, 256]))
    labels = inputs["labels"].to(vla.vlm.device).unsqueeze(0)        # [1, T]

    # 3) 仅对 COT 段做监督：
    #    简单做法：找出最后一条 assistant 的 token 区间，其他 token 的 label 置为 -100
    #    由于 preprocess_inputs_and_labels 已经按顺序拼好了，我们可以这样：
    #    - 首先将所有 label 置为 -100
    #    - 再把最后 len(cot_tokens) 个 label 恢复成原 labels

    # 为了得到 COT 对应的 token 数量，单独对 cot 编码（不加特殊符号）
    cot_token_ids = vla.processor.tokenizer(
        cot + " ",
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids.to(vla.vlm.device)
    # print(cot_token_ids)
    cot_seq = cot_token_ids[0]
    input_seq = input_ids[0]
    
    len_cot = cot_seq.shape[0]
    len_input = input_seq.shape[0]
    
    start_idx = -1
    # 从后往前匹配找 cot 的位置
    for i in range(len_input - len_cot, -1, -1):
        if torch.equal(input_seq[i : i + len_cot], cot_seq):
            start_idx = i
            break

    new_labels = torch.full_like(labels, fill_value=-100)
    if start_idx >= 0:
        new_labels[:, start_idx : start_idx + len_cot] = labels[:, start_idx : start_idx + len_cot]
    # print("new_labels", new_labels)
    labels = new_labels

    autocast_dtype = torch.bfloat16

    # 4) 图像编码
    pixel_values = build_pixel_values(image_tensor, vla.processor, device=vla.vlm.device)

    # 5) 前向 & loss 计算
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=True):
        attention_mask = input_ids.ne(-10)
        output: CausalLMOutputWithPast = vla.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_flags=torch.ones((input_ids.shape[0], 1)).to(device=input_ids.device),
            labels=labels,
            past_key_values=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=True,
        )

    loss = output.loss

    # 6) 提取 "cognition" 特征(保持你原来的逻辑)
    # print(output.hidden_states[-1])
    last_hidden_states = output.hidden_states[-1]
    meta_feature_mask = (input_ids >= vla.min_meta_token) & (input_ids <= vla.max_meta_token)
    meta_feature = last_hidden_states[torch.where(meta_feature_mask == 1)].view(
        meta_feature_mask.size(0), -1, last_hidden_states.shape[-1]
    )
    # print(meta_feature)
    # 7) 调用 action model
    image_tensor = tv_resize(image_tensor, [224, 224], interpolation=InterpolationMode.BICUBIC, antialias=True)
    sys1_pixel_values = dict(
        dino=normalize(image_tensor, IMAGENET_MEAN, IMAGENET_STD)
        .unsqueeze(0)
        .to(vla.vlm.device)
    )

    with torch.autocast("cuda", dtype=autocast_dtype, enabled=True):
        samples = vla.action_model.sampling(
            latent_action=meta_feature,
            pixel_values=sys1_pixel_values,
        )

    # 返回动作样本和针对 COT 的语言 loss
    return samples, loss

# 可微性验证代码
if __name__ == "__main__":
    import torch
    torch.manual_seed(0)
    # 构造一个假图片 [3, 512, 512]，需要float并requires_grad
    img = torch.randn(3, 512, 512, requires_grad=True)
    out_imgs = dynamic_preprocess_torch(img, min_num=1, max_num=4, image_size=256, use_thumbnail=True)
    # 取所有输出patch的均值做loss
    loss = sum([x.mean() for x in out_imgs])
    loss.backward()
    print("梯度是否存在：", img.grad is not None)
    print("梯度均值：", img.grad.mean().item())