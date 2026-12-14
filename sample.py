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
import faulthandler
faulthandler.enable()
pos,negative=torch.load(root/'cond.pt',map_location='cpu',weights_only=True)
print('loading model')
model=nodes.UNETLoader().load_unet('moss_25d_anime_int8.safetensors','default')[0]
block=model.model.diffusion_model.layers[22]
print('layer',list(block.proj),type(block.proj['o'].weight))
def skip(args,wrap):
 return {'img':args['img']}
def corrupt(seed):
 rng=np.random.default_rng(seed)
 for key,proj in block.proj.items():
  wt=proj.weight
  data=wt._qdata if hasattr(wt,'_qdata') else wt
  assert data.ndim==2 and data.dtype==torch.int8, 'Only INT8 ConvRot was tested'
  # Each row is permuted independently, in the stored INT8 basis.
  arr=original[key].copy()
  rng.permuted(arr,axis=1,out=arr)
  assert np.array_equal(np.sort(arr[0]),np.sort(original[key][0]))
  data.copy_(torch.from_numpy(arr))
  print(key,tuple(data.shape),data.dtype,round(float((arr!=original[key]).mean()),4))
def snapshot():
 out={}
 for key,proj in block.proj.items():
  w=proj.weight
  t=w._qdata if hasattr(w,'_qdata') else w
  out[key]=t.detach().cpu().numpy().copy()
 return out
assert list(block.proj)==['qkv','o','ffn_up_gate','ffn_down']
seeds=[20261214,7359]
cases=['normal','skip','random','random2']
steps=20
W,H=512,640
with torch.inference_mode():
 original=snapshot()
 for case in cases:
  m=model.clone()
  if case=='skip':m.set_model_patch_replace(skip,'dit','single_block',22)
  if case.startswith('random'):corrupt(2201 if case=='random' else 2202)
  for seed in seeds:
   fn=root/f'{case}_{seed}.pt'
   if fn.exists():continue
   t=time.time()
   print('start',case,seed)
   lat={'samples':torch.zeros((1,128,H//16,W//16))}
   result=nodes.common_ksampler(m,seed,steps,3.,'euler','normal',pos,negative,lat)[0]['samples'].cpu()
   print('latent',case,seed,time.time()-t,result.std().item())
   assert torch.isfinite(result).all()
   torch.save(result,fn)
  del m
 del block,model
 mm.unload_all_models();gc.collect();mm.soft_empty_cache()
 print('decode')
 vae=nodes.VAELoader().load_vae('flux2-vae.safetensors')[0]
 for case in cases:
  for seed in seeds:
   fn=root/f'{case}_{seed}.pt'
   x=vae.decode(torch.load(fn,map_location='cpu',weights_only=True))[0].cpu().numpy()
   Image.fromarray(np.clip(x*255,0,255).round().astype('uint8')).save(fn.with_suffix('.png'))
   print(fn.stem)

