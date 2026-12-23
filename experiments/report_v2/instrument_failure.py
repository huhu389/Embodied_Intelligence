"""Passive 25 Hz contact diagnostics for the original failed contact episodes."""
import json
import gzip
from pathlib import Path
import numpy as np
import mujoco as mj
from experiment import Experiment


def record(job, root, repo, finish):
    old=job['original']
    c={k:old[k] for k in ('strategy','seed','loads','friction','noise','errors','shape')}
    e=Experiment()
    if c['strategy'] in ('imitation','risk'):
        e.local_weights=repo/'models'/f"{c['strategy']}.npz"
        c['strategy']='local'
    # Install collection before the first simulation tick, without advancing physics.
    original_prepare=e.prepare
    frames=[]

    def prepare(config,forget,staged=None):
        original_prepare(config,forget,staged)
        rig=e.rig
        motion=rig.move
        fingers=[rig.model.geom(n).id for n in ('fingerL','fingerR')]
        body_ids=[rig.model.body('sample'+str(i)).id for i in range(3)]

        def instrument(*args,**kwargs):
            for value in motion(*args,**kwargs):
                i=e.focus
                if i is not None and e.stage in ('夹持','试提','稳态测量'):
                    body=body_ids[i]
                    d=rig.d; m=rig.model
                    force=[0.,0.]; tangent=[0.,0.]; cnt=[0,0]; slips=[[],[]]
                    for k in range(d.ncon):
                        contact=d.contact[k]
                        geom1,geom2=int(contact.geom1),int(contact.geom2)
                        for ix,finger in enumerate(fingers):
                            if finger not in (geom1,geom2): continue
                            other=geom2 if finger==geom1 else geom1
                            if m.geom_bodyid[other]!=body: continue
                            cf=np.zeros(6); mj.mj_contactForce(m,d,k,cf)
                            force[ix]+=float(cf[0]); tangent[ix]+=float(np.linalg.norm(cf[1:3]));cnt[ix]+=1
                            # Relative rigid-body point velocity projected onto the contact tangent plane.
                            pt=np.asarray(contact.pos)
                            jb1=np.zeros((3,m.nv));jb2=np.zeros((3,m.nv))
                            jr=np.zeros((3,m.nv))
                            mj.mj_jac(m,d,jb1,jr,pt,int(m.geom_bodyid[finger]))
                            mj.mj_jac(m,d,jb2,jr,pt,body)
                            rel=(jb1-jb2)@d.qvel
                            normal=np.asarray(contact.frame).reshape(3,3)[0]
                            slips[ix].append(float(np.linalg.norm(rel-normal*np.dot(rel,normal))))
                    frames.append(dict(t=float(d.time),probe=e.count,stage=e.stage,target=i,
                        normal_force_n=force,tangent_force_n=tangent,contacts=cnt,
                        tangential_speed_mm_s=[1000*max(v) if v else None for v in slips],
                        object_pos=d.xpos[body].tolist(),object_quat=d.xquat[body].tolist(),
                        finger_pos=[d.geom_xpos[k].tolist() for k in fingers],actuator_force_n=float(value)))
                yield value
        rig.move=instrument
    e.prepare=prepare
    e.command('start',dict(config=c,forget=True))
    result=finish(e)
    path=root/'logs'/'failure_frames'/f"{job['k']:03d}.json.gz"
    path.parent.mkdir(exist_ok=True)
    with gzip.open(path,'wt',encoding='utf8') as f:json.dump(dict(config=c,original=old,frames=frames),f,ensure_ascii=False)
    return dict(**result,frames_path=str(path.relative_to(root)),frame_count=len(frames),
                exact_success=result['success']==old['success'],exact_actions=result['actions']==old['actions'],
                exact_outcome=result['result']['outcome']==old['outcome'])
