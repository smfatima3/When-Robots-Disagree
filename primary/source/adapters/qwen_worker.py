"""Frozen RGB grounding worker. Files contain observations, never simulator state."""
import hashlib,json,resource,time,sys
from pathlib import Path
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration,AutoProcessor
from huggingface_hub import snapshot_download
root=Path(sys.argv[1]); root.mkdir(parents=True,exist_ok=True)
model_id='Qwen/Qwen2.5-VL-7B-Instruct'; revision='cc594898137f460bfe9f0759e9844b3ce807cfb5'
snapshot=snapshot_download(model_id,revision=revision,cache_dir='/evidence/models',local_files_only=True,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','README.md'])
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(snapshot,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa')
model.eval();model.requires_grad_(False)
processor=AutoProcessor.from_pretrained(snapshot,min_pixels=256*28*28,max_pixels=640*480)
warm_start=time.monotonic()
warm_image=Image.new('RGB',(560,420),(127,127,127))
warm_messages=[{'role':'user','content':[{'type':'image','image':warm_image},{'type':'text','text':'Describe this image briefly.'}]}]
warm_text=processor.apply_chat_template(warm_messages,tokenize=False,add_generation_prompt=True)
warm_inputs=processor(text=[warm_text],images=[warm_image],do_resize=False,return_tensors='pt').to('cuda')
with torch.inference_mode():model.generate(**warm_inputs,max_new_tokens=8,do_sample=False)
torch.cuda.synchronize()
(root/'ready.json').write_text(json.dumps({'revision':revision,'frozen':True,'warmup_wall_s':time.monotonic()-warm_start,
 'warmup_input':'uniform gray image, no study data','runtime':'warmed inference kernels; measured query latency still charged during physical episodes'}))
while not (root/'stop').exists():
    for request in sorted(root.glob('*.request.json')):
        response=request.with_name(request.name.replace('.request.json','.response.json'))
        if response.exists():continue
        data=json.loads(request.read_text()); start=time.monotonic(); original=Image.open(data['image']).convert('RGB')
        # Qwen2.5 reports absolute coordinates on its processed image grid.
        # An explicit 28-pixel-aligned resize makes that transform auditable.
        image=original.resize((560,420),Image.Resampling.BICUBIC)
        prompt=f'Return only JSON with a list named objects. For each visible navigation obstacle give label and bbox_xyxy in image pixels, width {image.width} and height {image.height}. Only report visible objects.'
        messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}]
        text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=processor(text=[text],images=[image],do_resize=False,return_tensors='pt').to('cuda')
        grid=inputs.image_grid_thw[0].tolist()
        assert grid[1]*14==image.height and grid[2]*14==image.width
        with torch.inference_mode(): result=model.generate(**inputs,max_new_tokens=256,do_sample=False)
        torch.cuda.synchronize()
        raw=processor.batch_decode(result[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        boxes=[]; error=None
        try:
            cleaned=raw.strip()
            if cleaned.startswith('```'):cleaned=cleaned.split('\n',1)[1].rsplit('```',1)[0]
            parsed=json.loads(cleaned)
            for obj in parsed['objects']:
                box=obj['bbox_xyxy']; x0,y0,x1,y1=box
                if not (0<=x0<x1<=image.width and 0<=y0<y1<=image.height):raise ValueError('box_outside_original_image')
                boxes.append({'label':str(obj['label']),'bbox_xyxy':[x0*original.width/image.width,y0*original.height/image.height,x1*original.width/image.width,y1*original.height/image.height], 'processed_bbox_xyxy':box})
        except Exception as exc: error=type(exc).__name__+': '+str(exc);boxes=[]
        payload={'raw':raw,'valid_boxes':boxes,'validation_error':error,'inference_wall_s':time.monotonic()-start,
                 'capture_time_s':data['capture_time_s'],'image_sha256':data['image_sha256'],
                 'prompt':prompt,'revision':revision,'response_status':'rejected' if error else 'parsed_uncalibrated',
                 'fallback':'continue_common_depth_controller','grounding_not_calibrated':True}
        payload['preprocessing']={'original_wh':list(original.size),'processed_wh':list(image.size),'do_resize':False,'image_grid_thw':grid,
            'processed_rgb_sha256':hashlib.sha256(image.tobytes()).hexdigest(),'coordinate_rule':'absolute_processed_pixels_rescaled_to_original'}
        payload['resource']={'max_rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        tmp=response.with_suffix('.tmp');tmp.write_text(json.dumps(payload));tmp.replace(response)
    time.sleep(.02)
