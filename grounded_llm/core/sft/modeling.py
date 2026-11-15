"""Existing reader architecture, trainable-scope switch and uniform token CE."""
from contextlib import nullcontext
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM
from grounded_llm.core.reader.build import build_reader, build_memory_encoder
from grounded_llm.core.reader.relations import RelationEncoder
from .lora import install_lora, lora_state_dict, load_lora_state_dict

class TokenLM(nn.Module):
    def __init__(self,base,chunk):
        super().__init__();self.base=base;self.chunk=chunk
    def forward(self,input_ids,attention_mask,labels):
        hidden=self.base.model(input_ids=input_ids,attention_mask=attention_mask,use_cache=False).last_hidden_state[:,:-1]
        target=labels[:,1:];selected=target.ne(-100);features=hidden[selected];target=target[selected]
        def ce(x,y):return nn.functional.cross_entropy(self.base.lm_head(x).float(),y,reduction='sum')
        loss=sum(checkpoint(ce,x,y,use_reentrant=False) if self.training else ce(x,y)
                 for x,y in zip(features.split(self.chunk),target.split(self.chunk)))
        return loss/len(target)
    def generate(self,**kwargs):return self.base.generate(**kwargs)

def build(config,baseline,model_path,training=True,checkpoint_path=None):
    spec=config['baselines'][baseline]
    stage = spec.get('stage')
    if stage == 'abstraction':
        width = AutoConfig.from_pretrained(model_path, local_files_only=True).hidden_size
        model = RelationEncoder(build_memory_encoder(config['map'], width), spec['loss'], spec.get('readout'))
        source = checkpoint_path or spec.get('initialize_from')
        if source:
            saved = torch.load(Path(source)/'weights.pt', map_location='cpu', weights_only=True)
            if saved['baseline'] != baseline:
                raise ValueError('Checkpoint baseline mismatch')
            model.load_adapter_state_dict(saved['weights'])
        model.train(training)
        return model
    base=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float32 if training else torch.bfloat16,attn_implementation='sdpa')
    base.config.use_cache=not training
    if spec['interface']:
        reader_config=dict(config,map=dict(config['map'],**spec.get('map',{})))
        model=build_reader(base,reader_config,sequence_mean_loss=config['training'].get('sequence_mean_loss',False),cache_generation=not training)
        if spec['full_llm']:base.requires_grad_(True)
    else:
        model=TokenLM(base,config['training']['loss_chunk_tokens'])
        if training:base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if stage in ('alignment', 'execution'):
        if not checkpoint_path:
            alignment_source = spec.get('initialize_alignment_from') if stage == 'alignment' else None
            source = alignment_source or spec.get('initialize_from')
            if not source:
                raise ValueError(f'{stage} requires --initialize-from or --resume')
            saved = torch.load(Path(source)/'weights.pt', map_location='cpu', weights_only=True)
            expected = 'abstraction' if stage == 'alignment' and not alignment_source else 'alignment'
            if saved.get('stage') != expected:
                raise ValueError(f'{stage} must initialize from {expected}')
            if stage == 'alignment' and not alignment_source:
                model.memory_encoder.load_state_dict(saved['weights']['memory_encoder'])
            else:
                model.load_adapter_state_dict(saved['weights'])
        model.memory_encoder.requires_grad_(False)
        if hasattr(model.memory_encoder, 'coordinate_augmentation'):
            # Coordinate augmentation belongs to stage1 training, not to the
            # frozen map interface in a subsequent alignment/execution stage.
            model.memory_encoder.coordinate_augmentation = None
        if stage == 'execution':
            model.requires_grad_(False)
            install_lora(base, spec['lora'])
    if checkpoint_path:
        saved=torch.load(Path(checkpoint_path)/'weights.pt',map_location='cpu',weights_only=True)
        if saved['baseline']!=baseline:raise ValueError('Checkpoint baseline mismatch')
        if spec['interface'] and not spec['full_llm']:model.load_adapter_state_dict(saved['weights'])
        else:model.load_state_dict(saved['weights'])
        if stage == 'execution':load_lora_state_dict(model, saved['lora'])
    model.train(training)
    return model

def infer_weights(model,config,baseline):
    spec=config['baselines'][baseline]
    weights=model.adapter_state_dict() if spec['interface'] and not spec['full_llm'] else model.state_dict()
    def cpu(value):
        if isinstance(value,torch.Tensor):return value.detach().to(device='cpu',dtype=torch.bfloat16) if value.is_floating_point() else value.cpu()
        if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
        return [cpu(v) for v in value]
    saved = dict(baseline=baseline,weights=cpu(weights))
    if spec.get('stage'):saved['stage'] = spec['stage']
    if spec.get('stage') == 'execution':saved['lora'] = cpu(lora_state_dict(model))
    return saved
