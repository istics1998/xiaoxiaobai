"""Replay every shipped Xiaoxiaobai neural policy and complete prerecorded body clip."""
import argparse,hashlib,importlib.util,json,os,sys
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
import torch
import mjlab_xiaoxiaobai.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
ROOT=Path(__file__).resolve().parents[1];REPO=Path(os.environ.get('XIAOXIAOBAI_REPO',str(ROOT/'upstream'))).resolve();SRC=REPO/'mjlab_xiaoxiaobai';POL=REPO/'xiaoxiaobai/src/agents';MOTION=ROOT/'assets/motions';OUT=ROOT/'outputs';OUT.mkdir(parents=True,exist_ok=True)
CASES={
 'walk_low_battery_1':('Mjlab-Velocity-Xiaoxiaobai','walk_low_battery_1.onnx',None),
 'walk_low_battery_2':('Mjlab-Velocity-Xiaoxiaobai','walk_low_battery_2.onnx',None),
 'walk_free_arms':('Mjlab-Velocity-Xiaoxiaobai-FreeArms','walk_free_arms.onnx',None),
 'skate_glide':('Mjlab-Skate-Xiaoxiaobai','skate_glide.onnx',None),
 'skate_single_leg':('Mjlab-Skate-Stroke-Xiaoxiaobai','skate_single_leg.onnx',None),
 'gymnastics':('Mjlab-Gymnastics-Xiaoxiaobai','gymnastics.onnx','gymnastics_v1_50hz.npz'),
 'peek':('Mjlab-Peek-Xiaoxiaobai','peek.onnx','peek_v2_50hz.npz'),
 'propup':('Mjlab-PropUp-Xiaoxiaobai','propup.onnx','propup_fast_50hz.npz')}
CLIPS=['chill_lie','chill_sit','chill_chair','wake_stretch']
ap=argparse.ArgumentParser();ap.add_argument('case',choices=list(CASES)+CLIPS);ap.add_argument('--no-video',action='store_true');ap.add_argument('--speed',type=float,default=.2);ap.add_argument('--refresh-command-observation',action='store_true');ap.add_argument('--deployment',action='store_true');ap.add_argument('--deployment-no-reset',action='store_true');ap.add_argument('--head-pitch',action='store_true');ap.add_argument('--max-seconds',type=float);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--output-root',type=Path);a=ap.parse_args()
if a.output_root:OUT=a.output_root.resolve();OUT.mkdir(parents=True,exist_ok=True)
clip=a.case in CLIPS
if clip:task,filename,motionfile='Mjlab-PropUp-Xiaoxiaobai',a.case+'.npz','propup_fast_50hz.npz'
else:task,filename,motionfile=CASES[a.case]
cfg=load_env_cfg(task,play=True);cfg.scene.num_envs=1;cfg.seed=a.seed
if a.deployment_no_reset:cfg.terminations={k:v for k,v in cfg.terminations.items() if k=='time_out'}
cfg.scene.terrain.terrain_type='plane';cfg.viewer.origin_type=cfg.viewer.OriginType.ASSET_ROOT;cfg.viewer.entity_name='robot';cfg.viewer.azimuth=135;cfg.viewer.elevation=-15;cfg.viewer.distance=1.0;cfg.viewer.width=640;cfg.viewer.height=360
raw=None;initial_pose=None;props=None
if motionfile and not clip:
 # Match the upstream deployment checker: tracking-error episode boundaries must
 # not restart a live routine. Physical falls and tracking errors are measured below.
 cfg.terminations={k:v for k,v in cfg.terminations.items() if k=='time_out'}
if motionfile:
 cfg.commands['motion'].motion_file=str(MOTION/motionfile);cfg.commands['motion'].debug_vis=False
if clip:
 raw=np.load(POL/filename);cfg.terminations={k:v for k,v in cfg.terminations.items() if k=='time_out'}
 ref=np.load(MOTION/'propup_fast_50hz.npz');idx=220 if a.case=='chill_sit' else 0
 initial_pose=np.r_[ref['body_pos_w'][idx,0],ref['body_quat_w'][idx,0]]
 # Play the shipped joint stream on the same all-contact robot and gains used by its checker.
 from dataclasses import replace
 ent=cfg.scene.entities['robot'];art=ent.articulation
 cfg.scene.entities['robot']=replace(ent,articulation=replace(art,actuators=tuple(replace(x,kp_fw=400 if a.case=='wake_stretch' else 200) for x in art.actuators)))
 if a.case=='chill_chair':
  sp=importlib.util.spec_from_file_location('official_chill',SRC/'scripts/chill_motion.py');mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
  p,q,props=mod.chair_scene([str(x) for x in raw['joint_names']],raw['joint_pos']);initial_pose=np.r_[p,q]
  def add_props(spec):
   for k,b in enumerate(props):spec.worldbody.add_geom(name=f'chill_prop_{k}',type=mujoco.mjtGeom.mjGEOM_BOX,pos=b[:3],size=b[3:6],rgba=b[6:10],quat=b[10:14],contype=1,conaffinity=1,friction=(.8,.005,.0001))
  cfg.scene.spec_fn=add_props
 cfg.episode_length_s=1000
else:cfg.episode_length_s=max(cfg.episode_length_s,1000)
if a.deployment:
 assert motionfile and not clip, 'Deployment DanceMove applies to tracking policies only'
 cfg.events.pop('encoder_bias',None);cfg.events.pop('push_robot',None)
 for group in cfg.observations.values():
  group.enable_corruption=False
  for term_cfg in group.terms.values():term_cfg.delay_min_lag=term_cfg.delay_max_lag=0
if 'twist' in cfg.commands:
 c=cfg.commands['twist'];c.ranges.lin_vel_x=(a.speed,a.speed);c.ranges.lin_vel_y=(0,0);c.ranges.ang_vel_z=(0,0);c.rel_standing_envs=0
if a.head_pitch:
 from xiaoxiaobai_head_pitch import add_physical_head_pitch
 add_physical_head_pitch(cfg)
ort_options=ort.SessionOptions();ort_options.intra_op_num_threads=ort_options.inter_op_num_threads=1
session=None if clip else ort.InferenceSession(str(POL/filename),sess_options=ort_options,providers=['CPUExecutionProvider'])
env=RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg,device='cuda:0',render_mode=None if a.no_video else 'rgb_array'));u=env.unwrapped;r=u.scene['robot'];obs,_=env.reset();act=u.action_manager.get_term('joint_pos')
if 'twist' in cfg.commands:
 from mjlab_xiaoxiaobai.tasks.mdp import set_command_velocity,_twist_cfgs
 for command_cfg in _twist_cfgs(u):command_cfg.rel_standing_envs=0
 set_command_velocity(u,lin_vel_x=(a.speed,a.speed),lin_vel_y=(0,0),ang_vel_z=(0,0))
 obs=env.get_observations()
if clip:
 ids=[r.joint_names.index(str(n)) for n in raw['joint_names']]
 pose=torch.tensor(initial_pose,dtype=torch.float32,device=u.device)[None];pose[:,:3]+=u.scene.env_origins
 r.write_root_link_pose_to_sim(pose);r.write_root_link_velocity_to_sim(torch.zeros((1,6),device=u.device))
 q=torch.tensor(raw['joint_pos'][0],device=u.device)[None];r.write_joint_state_to_sim(q,torch.zeros_like(q),joint_ids=ids);u.sim.forward()
 total=len(raw['joint_pos']);joint_cols=[list(raw['joint_names']).index(n) for n in act.target_names]
 head_ids=[r.joint_names.index('head')];head_col=list(raw['joint_names']).index('head')
elif motionfile:total=u.command_manager.get_term('motion').motion.time_step_total-1
else:total=400
if a.max_seconds:total=min(total,round(a.max_seconds/u.step_dt))
deployment_move=None
if a.deployment:
 os.chdir(REPO/'xiaoxiaobai')
 sys.path.insert(0,str(SRC/'scripts'))
 from deploy_pipeline_in_training_env import SimBackedController,sensor_adr
 from moves.dance import DanceMove
 from moves.move import MotorCommand,MoveState
 from observer import Observer,Observation
 from input.input_source import UserInput
 deployment_move=DanceMove(agent_path=str(POL/filename));deployment_move.state=MoveState.ACTIVE
 deployment_observer=Observer(SimBackedController(u,0,sensor_adr(u,'angular-velocity'),sensor_adr(u,'orientation')))
 deployment_clock=[0];deployment_move.clock=lambda:deployment_clock[0]*u.step_dt
 assert list(act.target_names)==list(__import__('constants').OBSERVATION_DOF_ORDER)
start=r.data.root_link_pos_w[0].cpu().numpy().copy();resets=0;termination_events=[];rows=[];max_frame=0;physical_falls=0;was_fallen=False;tracking_errors=[];pitch_rows=[]
video=OUT/(a.case+'.mp4');writer=None if a.no_video else imageio.get_writer(video,fps=25,codec='libx264',macro_block_size=2)
try:
 with torch.no_grad():
  for i in range(total):
   if clip:
    u.command_manager.get_term('motion').time_steps[:]=0
    target=torch.tensor(raw['joint_pos'][i,joint_cols],device=u.device)[None]
    action=(target-act.offset)/act.scale
    r.set_joint_position_target(torch.tensor([[raw['joint_pos'][i,head_col]]],device=u.device),joint_ids=head_ids)
   elif deployment_move is not None:
    deployment_clock[0]=i;state=deployment_observer.read_state(u.step_dt)
    current=Observation(robot_state=state,user_input=UserInput(active_moves={'dance'},imu_roll_corr_deg=0.0,imu_pitch_corr_deg=0.0))
    command=MotorCommand()
    if i==0:deployment_move.on_start(current,command)
    deployment_move.step(current,command)
    target=torch.tensor([[command.target_angles[n] for n in act.target_names]],device=u.device)
    action=(target-act.offset)/act.scale
    if 'head' in command.target_angles:r.set_joint_position_target(torch.tensor([[command.target_angles['head']]],device=u.device),joint_ids=[r.joint_names.index('head')])
   else:
    if a.refresh_command_observation and 'twist' in cfg.commands:
     twist=u.command_manager.get_term('twist');twist.vel_command_b[:]=torch.tensor([a.speed,0,0],device=u.device)
     for flag in ('is_standing_env','is_heading_env','is_world_env','is_forward_env','is_rotation_env'):
      if hasattr(twist,flag):getattr(twist,flag)[:]=False
     obs=env.get_observations()
    x=obs['actor'].cpu().numpy().astype(np.float32);assert list(x.shape)==session.get_inputs()[0].shape,(x.shape,session.get_inputs()[0].shape)
    value=session.run(None,{session.get_inputs()[0].name:x})[0];assert np.isfinite(value).all();action=torch.from_numpy(value).to(u.device)
   pitch_target=float(raw['head_pitch'][i]) if clip else 0.0
   if a.head_pitch:r.set_joint_position_target(torch.tensor([[pitch_target]],device=u.device),joint_ids=[r.joint_names.index('head_pitch')])
   obs,_,done,_=env.step(action);resets+=int(done.sum())
   if bool(done.any()):termination_events.append(dict(step=i,terms=[name for name in u.termination_manager.active_terms if bool(u.termination_manager.get_term(name).any())]))
   assert torch.isfinite(obs['actor']).all()
   q=r.data.root_link_quat_w[0];tilt=float(torch.rad2deg(torch.acos((1-2*(q[1]**2+q[2]**2)).clamp(-1,1))))
   height=float(r.data.root_link_pos_w[0,2]);rows.append([i*u.step_dt,height,tilt])
   if a.head_pitch:pitch_rows.append([pitch_target,float(r.data.joint_pos[0,r.joint_names.index('head_pitch')]),float(r.data.joint_pos_target[0,r.joint_names.index('head_pitch')])])
   if not clip and a.case!='propup':
    fallen=tilt>50 or height<.10;physical_falls+=int(fallen and not was_fallen);was_fallen=fallen
   if motionfile and not clip:
    motion=u.command_manager.get_term('motion');tracking_errors.append(float(torch.norm(motion.body_pos_relative_w-motion.robot_body_pos_w,dim=-1).mean()))
   if i%250==0:print(f'[progress] {a.case}: {i}/{total}, resets={resets}',flush=True)
   if motionfile:max_frame=max(max_frame,int(u.command_manager.get_term('motion').time_steps[0]))
   if writer and i%2==0:
    frame=u.render();frame=frame[0] if frame.ndim==4 else frame;writer.append_data(frame)
    if i in [total//4//2*2,total//2//2*2,3*total//4//2*2]:imageio.imwrite(OUT/(a.case+f'_{i}.png'),frame)
finally:
 if writer:writer.close()
result=dict(refresh_command_observation=a.refresh_command_observation,requested_speed=a.speed,case=a.case,file=filename,task=task,type='joint_stream' if clip else 'neural_policy',observation_path='upstream DanceMove+Observer' if a.deployment else 'task actor observation',status='executed',seed=a.seed,seconds=total*u.step_dt,steps=total,deployment_no_reset=a.deployment_no_reset,reset_count=resets,termination_events=termination_events,physical_fall_events=None if clip or a.case=='propup' else physical_falls,
 policy_sha256=hashlib.sha256((POL/filename).read_bytes()).hexdigest(),video=None if a.no_video else str(video),
 min_height=min(x[1] for x in rows),max_tilt_deg=max(x[2] for x in rows),final_height=rows[-1][1],final_tilt_deg=rows[-1][2],
 displacement_xyz=(r.data.root_link_pos_w[0].cpu().numpy()-start).tolist())
if motionfile and not clip:result.update(motion_file=str(MOTION/motionfile),tracking_termination_mode='upstream deployment checker: no automatic reference-error reset',mean_body_tracking_error_m=float(np.mean(tracking_errors)),max_reference_frame=max_frame,reference_frames=u.command_manager.get_term('motion').motion.time_step_total)
if clip:result.update(clip_frames=total,environment_reference_frozen=True)
if a.head_pitch:
 pitch=np.array(pitch_rows);result.update(head_pitch='Physical BAM motor-20, reduced-order hinge at motor mesh centre',head_pitch_rmse_deg=float(np.rad2deg(np.sqrt(np.mean((pitch[:,0]-pitch[:,1])**2)))),head_pitch_actual_range_deg=np.rad2deg([pitch[:,1].min(),pitch[:,1].max()]).tolist())
 np.savez_compressed(OUT/(a.case+'_head_pitch.npz'),target=pitch[:,0],actual=pitch[:,1],dt=u.step_dt)
else:result['head_pitch']='Not simulated in the upstream model'
(OUT/(a.case+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);env.close()
