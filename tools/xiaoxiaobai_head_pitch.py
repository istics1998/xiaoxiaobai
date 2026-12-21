"""Derived physical motor-20 model, preserving the published policy I/O layout.

Hardware limits/sign: src/constants.py and scripts/chill_motion.py (+ pitch is down).
The upstream CAD merges the head assembly into one rigid link: we use the pitch-motor mesh centre
(40.955 mm above the neck), inertia and collision box, adding a Y hinge after yaw. This is an
explicit reduced-order model, not a newly measured CAD export of the motor-20 pivot.
"""
from dataclasses import replace
import numpy as np
import mujoco

def add_physical_head_pitch(cfg):
    entity=cfg.scene.entities['robot'];base=entity.spec_fn
    def spec_fn():
        spec=base()
        assert not any(j.name=='head_pitch' for j in spec.joints)
        body=next(b for b in spec.bodies if b.name=='head')
        joint=body.add_joint(name='head_pitch',type=mujoco.mjtJoint.mjJNT_HINGE,axis=[0,1,0],pos=[0,0,.04095516],range=np.deg2rad([-10,30]),limited=True,armature=.0018,frictionloss=.013,damping=[.041,0,0])
        # BAM's edit_spec preserves XML actuator order whereas torque vectors use
        # joint order. Insert the new actuator in matching order, not at the end:
        # otherwise head_pitch torque drives the shoulder and all later motors shift.
        old_targets={act.target for act in spec.actuators}
        old_targets.add('head_pitch')
        for act in list(spec.actuators):spec.delete(act)
        for item in spec.joints:
            if item.name not in old_targets:continue
            actuator=spec.add_actuator(name=item.name,target=item.name,trntype=mujoco.mjtTrn.mjTRN_JOINT)
            actuator.set_to_position(kp=.277,kv=0)
            actuator.forcelimited=True;actuator.forcerange=[-.77,.77]
        return spec
    cfg.scene.entities['robot']=replace(entity,spec_fn=spec_fn,init_state=replace(entity.init_state,joint_pos={**entity.init_state.joint_pos,'head_pitch':0.0}))
    if 'motion' in cfg.commands:
        # Tracking data is in full physical joint order; inserting a motor shifts
        # every subsequent column. Preserve the old data by explicit name mapping.
        from pathlib import Path
        import hashlib
        source=Path(cfg.commands['motion'].motion_file)
        data=dict(np.load(source))
        old=base().compile();new=spec_fn().compile()
        old_names=[old.joint(i).name for i in range(old.njnt) if old.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
        new_names=[new.joint(i).name for i in range(new.njnt) if new.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
        assert data['joint_pos'].shape[1]==len(old_names)
        for key in ('joint_pos','joint_vel'):
            original=data[key];mapped=np.zeros((len(original),len(new_names)),dtype=original.dtype)
            for j,name in enumerate(old_names):mapped[:,new_names.index(name)]=original[:,j]
            data[key]=mapped
        if 'joint_names' in data:data['joint_names']=np.array(new_names)
        folder=Path(__file__).resolve().parents[1]/'outputs/derived-head-pitch';folder.mkdir(exist_ok=True,parents=True)
        target=folder/(source.stem+'_'+hashlib.sha256(source.read_bytes()).hexdigest()[:12]+'.npz')
        np.savez_compressed(target,**data);cfg.commands['motion'].motion_file=str(target)
    # Never extend actor observations or actions: shipped networks omit all head motors.
    return cfg
