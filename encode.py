"""Use the Python environment of your ComfyUI installation."""
from pathlib import Path
import sys
if len(sys.argv)!=3:
    raise SystemExit("Expected arguments: COMFYUI_DIRECTORY NEW_RUN_DIRECTORY")
comfy_root=Path(sys.argv[1]).resolve()
if not (comfy_root/'nodes.py').is_file():
    raise SystemExit("ComfyUI nodes.py not found")
sys.path.insert(0,str(comfy_root))
root=Path(sys.argv[2]).resolve()
import gc,time
import comfy.options
comfy.options.enable_args_parsing()
sys.argv=[sys.argv[0],'--disable-dynamic-vram','--disable-mmap','--use-pytorch-cross-attention','--disable-all-custom-nodes']
import torch, numpy as np
import nodes, comfy.model_management as mm, comfy.utils, comfy.sd
from PIL import Image
torch.set_grad_enabled(False)
torch.set_num_threads(4)
print('CUDA',torch.cuda.get_device_name(0))
comfy.utils.PROGRESS_BAR_ENABLED=False
root.mkdir(parents=True,exist_ok=False)
prompt="一幅精美的半写实动漫插画，单人，上半身近景肖像。成年龙族女子小岚站在山间咖啡馆的露台，一双淡紫色的龙角，银白色长卷发，发梢雾蓝，紫罗兰色眼睛，微笑着看向镜头。她穿着有精细淡紫刺绣的白色高领长袖外套，胸前有一颗蓝宝石，双手捧着一只红色陶瓷杯。背后有半透明淡紫龙翼。背景是清晨的青山与云雾，柔和的金色侧光，细腻的发丝，明暗分明，精致的五官。"
neg="text, watermark, logo, collage, split screen, multiple people, blurry, low quality"
print('loading encoder')
clip=nodes.CLIPLoader().load_clip('qwen3.5_9b_w4a8_gptq.safetensors','moss_image','default')[0]
print('encoding')
with torch.inference_mode():
 pos,negative=[nodes.CLIPTextEncode().encode(clip,t)[0] for t in [prompt,neg]]
 print(pos[0][0].shape, pos[0][1].keys(), torch.isfinite(pos[0][0]).all())
 torch.save((pos,negative),root/'cond.pt')
print('done')

