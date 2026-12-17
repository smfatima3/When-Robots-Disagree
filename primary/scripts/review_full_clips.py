"""Post-outcome AI video review. No simulations; labels never change endpoints."""
import os,sys,json,time,hashlib,traceback
from pathlib import Path
import subprocess,numpy as np,torch
from transformers import Qwen2_5_VLForConditionalGeneration,AutoProcessor
from huggingface_hub import snapshot_download
B=Path('/home/ec2-user/SageMaker/safebelief');W=B/'paper_results_20261117';R=B/'evidence/PRIMARY_SAGEMAKER/E07_cpu_review_20261117T020502Z'
gpu=int(sys.argv[1]);out=W/'audit/video_review';out.mkdir(exist_ok=True)
selected=[r for r in json.loads((R/'SELECTION.json').read_text())['selected_records'] if r['method']=='P']
revision='cc594898137f460bfe9f0759e9844b3ce807cfb5'
snapshot=snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct',revision=revision,cache_dir=str(B/'evidence/models'),local_files_only=True)
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(snapshot,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
model.requires_grad_(False);processor=AutoProcessor.from_pretrained(snapshot)
(out/f'gpu{gpu}_ready.json').write_text(json.dumps({'gpu':gpu,'reviewer':'Qwen2.5-VL-7B-Instruct','revision':revision,'human_annotators':0}))
for row in selected[gpu::4]:
 rid=row['record_id'];dest=out/(rid+'.json')
 if dest.exists():continue
 start=time.monotonic();video=R/'videos'/(rid+'.mp4')
 try:
  metadata=json.loads((R/'video_records'/(rid+'.json')).read_text());fps=float(metadata['fps']);total=metadata['frames']
  sys.path.insert(0,str(B/'analysis_helpers_E07_cpu_20261117/site-packages'))
  import imageio_ffmpeg
  decoded=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(video),'-vf','scale=448:280','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True).stdout
  stack=np.frombuffer(decoded,dtype=np.uint8).reshape(-1,280,448,3)
  if len(stack)!=total:raise RuntimeError('incomplete video decoding')
  frames=stack;times=[i/fps for i in range(total)]
  trace=json.loads((R/'traces'/(rid+'.json')).read_text())
  facts={k:trace.get(k) for k in ['first_contact_s','contact_steps','empty_path_control_fraction','localization_stop_control_fraction','completed_queries','invalid_or_late_responses']}
  prompt='Review the ENTIRE recorded robot navigation clip in temporal order. Left: robot RGB cameras; right: evaluator-only trajectories. Describe motion, visible obstructions, stalls and changes over time. Do not infer force, hidden contacts, humans, or causal efficacy from images. Distinguish visible observations from supplied trace facts. Return concise JSON with visible_timeline (3 time intervals), visual_observations, cannot_determine, candidate_failure_modes. Candidate modes: planner/controller, wrong/late response, unsafe acquisition, missed conflict, poor query value, unresolvable uncertainty, UNKNOWN. These are hypotheses, not proven causes. Trace facts: '+json.dumps(facts)
  messages=[{'role':'user','content':[{'type':'video','video':str(video)},{'type':'text','text':prompt}]}]
  text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  inputs=processor(text=[text],videos=[np.stack(frames)],do_resize=False,fps=fps,return_tensors='pt').to('cuda')
  with torch.inference_mode():answer=model.generate(**inputs,max_new_tokens=240,do_sample=False)
  raw=processor.batch_decode(answer[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
  cleaned=raw.strip()
  if cleaned.startswith(chr(96)*3):cleaned=cleaned.split(chr(10),1)[-1].rsplit(chr(96)*3,1)[0]
  try:parsed=json.loads(cleaned)
  except Exception:parsed=None
  result=dict(record_id=rid,status='AI_FULL_CLIP_REVIEW_COMPLETE',reviewer='Qwen2.5-VL-7B-Instruct',revision=revision,human_annotators=0,independent_reviewer=False,selection='Previously specified post-outcome 50 P contact clips and all 29 P successes',video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),decoded_frames=total,submitted_frames=len(frames),fps=fps,frame_wh=[448,280],start_s=times[0],last_frame_s=times[-1],input_tokens=inputs.input_ids.shape[1],prompt=prompt,raw_review=raw,parsed_review=parsed,wall_s=time.monotonic()-start,limitations='AI reviewer uses same model family as perception backbone; not independent human validation. Full clip at original 5fps, spatially reduced. Candidate causal labels remain hypotheses.')
  del inputs,answer;torch.cuda.empty_cache()
 except Exception as exc:result=dict(record_id=rid,status='FAILED',error=str(exc),traceback=traceback.format_exc())
 tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(dest)
 print(rid,result['status'],flush=True)
