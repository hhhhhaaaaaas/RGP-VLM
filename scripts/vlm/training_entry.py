"""Task-local LoRA training entry, with compact ZeRO-3 adapter saves and progress records."""
import inspect
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get('LLAMAFACTORY_REPO', str(Path(__file__).resolve().parents[2] / 'third_party/LLaMA-Factory')))
sys.path.insert(0,str(REPO/'src'))

import torch
from accelerate import Accelerator
from peft import PeftModel
from transformers import TrainerCallback


def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


# Accelerate 1.11 otherwise consolidates every frozen 30B parameter on CPU at each save.
# PEFT only needs the trainable adapter tensors; optimizer checkpoints already exclude frozen tensors.
original_get_state_dict=Accelerator.get_state_dict


def adapter_only_state_dict(self,model,unwrap=True):
    if hasattr(model,'zero_optimization_stage') and model.zero_optimization_stage()==3:
        if not isinstance(model.module,PeftModel):
            raise RuntimeError('Compact ZeRO-3 saving requires a PEFT model.')
        method=model._zero3_consolidated_16bit_state_dict
        if 'exclude_frozen_parameters' not in inspect.signature(method).parameters:
            raise RuntimeError('This DeepSpeed version cannot consolidate adapter tensors only.')
        return method(exclude_frozen_parameters=True)
    return original_get_state_dict(self,model,unwrap=unwrap)


Accelerator.get_state_dict=adapter_only_state_dict


class ProgressCallback(TrainerCallback):
    def __init__(self):
        self.rank=int(os.environ.get('RANK','0'))
        self.phase=os.environ.get('COURTROOM_TRAIN_PHASE', 'formal')
        self.output=Path(os.environ.get('COURTROOM_TRAIN_OUTPUT', 'outputs/vlm_progress'))
        self.output.mkdir(parents=True,exist_ok=True)
        self.evaluations=[]
        self.eval_batches=0
        self.started=time.time()

    def store(self,state,phase,**extra):
        values={'rank':self.rank,'run_phase':self.phase,'phase':phase,'global_step':state.global_step,'max_steps':state.max_steps,'epoch':state.epoch,'evaluations_completed':len(self.evaluations),'elapsed_seconds':time.time()-self.started,'updated_unix':time.time(),**extra}
        if torch.cuda.is_available():
            device=torch.cuda.current_device()
            values.update({'gpu_uuid':str(torch.cuda.get_device_properties(device).uuid),'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(device),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(device)})
        write_json(self.output/f'progress_rank{self.rank}.json',values)

    def on_train_begin(self,args,state,control,**kwargs):
        if self.phase=='formal' and (args.num_train_epochs!=1.0 or state.max_steps!=615):
            raise RuntimeError(f'Unexpected training schedule: epochs={args.num_train_epochs}, steps={state.max_steps}')
        self.store(state,'training')

    def on_step_begin(self,args,state,control,**kwargs):
        if state.global_step%10==0:self.store(state,'training')

    def on_step_end(self,args,state,control,**kwargs):
        if state.global_step<=2 or state.global_step%10==0 or state.global_step==state.max_steps:self.store(state,'training')

    def on_log(self,args,state,control,logs=None,**kwargs):
        if self.rank==0 and logs:
            with (self.output/'events.jsonl').open('a') as stream:
                stream.write(json.dumps({'step':state.global_step,'epoch':state.epoch,**logs})+'\n')
        self.store(state,'validation_complete' if logs and 'eval_loss' in logs else 'training',last_metrics=logs or {})

    def on_prediction_step(self,args,state,control,**kwargs):
        self.eval_batches+=1
        if self.eval_batches==1 or self.eval_batches%50==0:self.store(state,'validating',validation_batches=self.eval_batches)

    def on_evaluate(self,args,state,control,metrics=None,**kwargs):
        self.evaluations.append({'step':state.global_step,'epoch':state.epoch,**(metrics or {})})
        if self.rank==0:write_json(self.output/'validation_history.json',self.evaluations)
        self.eval_batches=0
        self.store(state,'validation_complete',last_metrics=metrics or {})

    def on_save(self,args,state,control,**kwargs):
        self.store(state,'checkpoint_saved')

    def on_train_end(self,args,state,control,**kwargs):
        self.store(state,'train_loop_completed')


if __name__=='__main__':
    from llamafactory.train.tuner import run_exp
    run_exp(callbacks=[ProgressCallback()])
