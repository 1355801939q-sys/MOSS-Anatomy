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
import json
def tap(args,wrap):
 i=args['transformer_options']['block_index']
 pre=args['img'].clone()
 out=wrap['original_block'](args)
 post=out['img']
 d=post.float()-pre.float()
 # Record the positive branch. This setup uses one image and no references.
 for ix,label in enumerate(args['transformer_options']['cond_or_uncond']):
  if label!=0:continue
  def frac(a,b):
   return torch.linalg.vector_norm(a)/torch.linalg.vector_norm(b.float())
  vals[i].append(torch.stack([frac(d[ix,:1280],pre[ix,:1280]),frac(d[ix,1280:],pre[ix,1280:])]))
 return out
with torch.inference_mode():
 original=snapshot()
 for case in ['normal','skip21','skip23','random']:
  m=model.clone()
  if case.startswith('skip'):m.set_model_patch_replace(skip,'dit','single_block',int(case[-2:]))
  else:
   for j in (20,21,22,23,24):m.set_model_patch_replace(tap,'dit','single_block',j)
  if case=='random':corrupt(2201)
  for seed in seeds:
   vals={i:[] for i in range(20,25)}
   lat={'samples':torch.zeros((1,128,40,32))}
   print('start',case,seed)
   result=nodes.common_ksampler(m,seed,20,3.,'euler','normal',pos,negative,lat)[0]['samples'].cpu()
   base=torch.load(root/f'normal_{seed}.pt',map_location='cpu',weights_only=True)
   def diff(t):return float(torch.linalg.vector_norm(t-base)/torch.linalg.vector_norm(base))
   print('delta',case,seed,diff(result),'skip22',diff(torch.load(root/f'skip_{seed}.pt',map_location='cpu',weights_only=True)))
   if not case.startswith('skip'):
    ref=torch.load(root/f'{case}_{seed}.pt',map_location='cpu',weights_only=True)
    print('repro',torch.max(abs(result-ref)).item())
    assert all(len(v)==20 for v in vals.values())
    stats={k:torch.stack(v).cpu().tolist() for k,v in vals.items() if v}
    (root/f'probe_{case}_{seed}.json').write_text(json.dumps(stats))
    for i,v in stats.items():print(i,len(v),np.round(np.mean(v,axis=0)*100,3))
   else: torch.save(result,root/f'{case}_{seed}.pt')
  del m
 del block,model
 mm.unload_all_models();gc.collect();mm.soft_empty_cache()
 vae=nodes.VAELoader().load_vae('flux2-vae.safetensors')[0]
 for case in ['skip21','skip23']:
  for seed in seeds:
   fn=root/f'{case}_{seed}.pt'
   x=vae.decode(torch.load(fn,map_location='cpu',weights_only=True))[0].cpu().numpy()
   Image.fromarray(np.clip(x*255,0,255).round().astype('uint8')).save(fn.with_suffix('.png'))
   print(fn.stem)

