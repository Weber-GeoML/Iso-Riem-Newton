"""Three unique pipelines via unchanged installed two-pipeline orchestration."""
from __future__ import annotations
import copy
from dataclasses import fields,is_dataclass
import hashlib,math
from typing import Any
import torch

PIPELINES=('RD_RN','IRD_IRN_iso_exp','IRD_IRN_exp')
SHARED_KEYS={'prefix/armijo_rd','prefix/armijo_ird','newton/armijo_rd+rn'}
PHYSICAL_KEYS=SHARED_KEYS|{'newton/armijo_ird+irn_iso_exp','newton/armijo_ird+irn_exp'}


def tensor_id(value):
    v=value.detach().cpu().contiguous()
    return {'dtype':str(v.dtype).removeprefix('torch.'),'shape':list(v.shape),
        'sha256':hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def tree(value):
    if isinstance(value,torch.Tensor):return tensor_id(value)
    if is_dataclass(value):return {f.name:tree(getattr(value,f.name)) for f in fields(value)}
    if isinstance(value,dict):return {str(k):tree(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [tree(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return {'nonfinite':repr(value)}
    if hasattr(value,'__dict__'):return {str(k):tree(v) for k,v in vars(value).items()}
    return value


def run_shared_target(geometry,datum,z0,*,target_id,configuration,stage_executor,
                      progress_callback=None,descent_runner=None,newton_runner=None):
    """Compute two fresh prefixes, one RN control, and both IRN suffixes.

    ``stage_executor`` owns atomic storage/resume and receives five distinct
    physical keys. Shared stages are fetched once, cloned on capture and on
    each use. No mutable kernel input is shared between endpoint branches.
    """
    from irn_experiments.mnist.two_pipeline import run_two_pipeline_target
    from irn_experiments.mnist.descent import run_descent_policy
    from irn_experiments.mnist.newton import run_full_newton
    descent=run_descent_policy if descent_runner is None else descent_runner
    newton=run_full_newton if newton_runner is None else newton_runner
    source_datum=datum.detach().clone();source_z=z0.detach().clone()
    source_identity=(tensor_id(source_datum),tensor_id(source_z))
    cache={};cache_identity={};starts={};stage_starts={};active=['iso_exp'];executed=[];shared_reads=[]

    def guarded_descent(g,b,z,policy,**kwargs):
        bb=b.detach().clone();zz=z.detach().clone();before=(tensor_id(bb),tensor_id(zz))
        result=descent(g,bb,zz,policy,**kwargs)
        if before!=(tensor_id(bb),tensor_id(zz)):raise ValueError('descent mutated its supplied inputs')
        return result

    def guarded_newton(g,b,z,method,**kwargs):
        bb=b.detach().clone();zz=z.detach().clone();before=(tensor_id(bb),tensor_id(zz))
        if method=='irn_exact':
            starts[active[0]]={'datum':bb,'z':zz,'before':before}
        result=newton(g,bb,zz,method,**kwargs)
        if before!=(tensor_id(bb),tensor_id(zz)):raise ValueError('Newton mutated its supplied checkpoint or datum')
        if tensor_id(result.z_start)!=before[1]:raise ValueError('Newton did not retain its supplied start')
        return result

    def execute(key,compute):
        physical=key if key in SHARED_KEYS else key+'_'+active[0]
        if physical not in PHYSICAL_KEYS:raise ValueError('Unknown shared3 physical stage: '+physical)
        if key in SHARED_KEYS and key in cache:
            if tree(cache[key])!=cache_identity[key]:raise ValueError('Shared stage changed before reuse')
            shared_reads.append(key)
            return copy.deepcopy(cache[key])
        result=stage_executor(physical,compute)
        if physical.startswith('newton/armijo_ird+irn_'):
            stage_starts[active[0]]=tensor_id(result.z_start)
        executed.append(physical)
        if key in SHARED_KEYS:
            cache[key]=copy.deepcopy(result);cache_identity[key]=tree(cache[key])
        return copy.deepcopy(result)

    common=dict(configuration);common.pop('irn_update_map',None)
    iso=run_two_pipeline_target(geometry,source_datum,source_z,target_id=target_id,
        irn_update_map='iso_exp',stage_executor=execute,progress_callback=progress_callback,
        descent_runner=guarded_descent,newton_runner=guarded_newton,**common)
    active[0]='exp'
    exp=run_two_pipeline_target(geometry,source_datum,source_z,target_id=target_id,
        irn_update_map='exp',stage_executor=execute,progress_callback=progress_callback,
        descent_runner=guarded_descent,newton_runner=guarded_newton,**common)
    if any(tree(cache[k])!=identity for k,identity in cache_identity.items()):
        raise ValueError('Shared stage mutated by an endpoint branch')
    if source_identity!=(tensor_id(source_datum),tensor_id(source_z)):
        raise ValueError('Pipeline mutated original datum or initial coordinate')
    rd0,rd1=iso.summary['arms'][0],exp.summary['arms'][0]
    if rd0!=rd1:raise ValueError('Shared RD-RN control differs between logical views')
    for field in ('z_final','x_final','z_trajectory','x_trajectory'):
        key='arms/armijo_rd+rn/'+field
        if tensor_id(iso.tensors[key])!=tensor_id(exp.tensors[key]):raise ValueError('RD-RN tensor view differs')
    checkpoint_key='warm_starts/armijo_ird/z_checkpoint'
    if (checkpoint_key in iso.tensors)!=(checkpoint_key in exp.tensors):raise ValueError('IRD eligibility differs')
    sharing={'target_id':target_id,'physical_keys':executed,'shared_reads':shared_reads,
        'same_campaign_fresh_stages_only':True,'historical_results_reused':False,
        'shared_prefix_and_control_immutable':True,'native_inputs_immutable':True}
    if checkpoint_key in iso.tensors:
        ziso,zexp=iso.tensors[checkpoint_key],exp.tensors[checkpoint_key]
        if tensor_id(ziso)!=tensor_id(zexp):raise ValueError('IRD checkpoint identities differ')
        sharing['ird_checkpoint']=tensor_id(ziso)
    if stage_starts:
        if set(stage_starts)!={'iso_exp','exp'} or stage_starts['iso_exp']!=stage_starts['exp']:
            raise ValueError('IRN branches used different checkpoints')
        if stage_starts['iso_exp']!=sharing['ird_checkpoint']:
            raise ValueError('IRN start differs from the fresh shared checkpoint')
        for start in starts.values():
            if start['before']!=(source_identity[0],stage_starts['iso_exp']):
                raise ValueError('Computed IRN input identity changed')
        if set(starts)=={'iso_exp','exp'}:
            s0,s1=starts['iso_exp'],starts['exp']
            if s0['z'].data_ptr()==s1['z'].data_ptr() or s0['datum'].data_ptr()==s1['datum'].data_ptr():
                raise ValueError('IRN branches share mutable input storage')
        sharing.update(irn_start_identity=stage_starts['iso_exp'],datum_identity=source_identity[0],
            irn_starts_byte_identical=True,irn_start_storage_independent=True,
            storage_verification='live independent tensors' if len(starts)==2 else 'verified cached starts and isolated deep copies')
    else:
        sharing.update(irn_starts_byte_identical=None,irn_start_storage_independent=None,
            irn_not_started_reason='shared prefix failed or already converged')
    return iso,exp,sharing
