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
        memory = build_memory_encoder(config['map'], width)
        if spec.get('two_vector_encoder'):
            from grounded_llm.core.reader.map_heads import TwoVectorReadout
            model = TwoVectorReadout(memory, spec['two_vector_encoder'])
        elif spec.get('dual_map_heads'):
            from grounded_llm.core.reader.map_heads import MapHeads
            model = MapHeads(memory, spec['dual_map_heads']['hidden_dim'])
        else:
            model = RelationEncoder(memory, spec['loss'], spec.get('readout'))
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
        model=build_reader(base,reader_config,sequence_mean_loss=config['training'].get('sequence_mean_loss',False),
                           cache_generation=not training,train_encoder=spec.get('train_encoder',False),
                           readout=spec.get('map_readout') if training else None)
        if spec['full_llm']:
            base.requires_grad_(True)
            if config['training'].get('distributed_strategy') == 'fsdp' and not config.get('map_tokens'):
                for layer in model.conditioned_layers:
                    attention = layer.map_attention
                    # FSDP requires a tensor dimension for each parameter.
                    attention.gate = nn.Parameter(attention.gate.detach().reshape(1),
                                                  requires_grad=attention.gate.requires_grad)
    else:
        model=TokenLM(base,config['training']['loss_chunk_tokens'])
        if training:base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if stage in ('alignment', 'execution') and spec['interface']:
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
                if config.get('map_tokens'):
                    model.memory_encoder.load_adapter_state_dict(saved['weights'])
                else:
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
        elif stage != 'execution' or spec['interface']:model.load_state_dict(saved['weights'])
        if stage == 'execution':load_lora_state_dict(model, saved['lora'])
    model.train(training)
    return model

def infer_weights(model,config,baseline):
    spec=config['baselines'][baseline]
    if spec['interface'] and not spec['full_llm']:
        weights=model.adapter_state_dict()
    else:
        weights={} if spec.get('stage') == 'execution' and not spec['interface'] else model.state_dict()
    def cpu(value):
        if isinstance(value,torch.Tensor):return value.detach().to(device='cpu',dtype=torch.bfloat16) if value.is_floating_point() else value.cpu()
        if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
        if isinstance(value,str):return value
        return [cpu(v) for v in value]
    saved = dict(baseline=baseline, **split_map_readout(cpu(weights), spec))
    if spec.get('stage'):saved['stage'] = spec['stage']
    if spec.get('stage') == 'execution':saved['lora'] = cpu(lora_state_dict(model))
    return saved


def split_map_readout(weights, spec):
    if not spec.get('map_readout'):
        return {'weights': weights}
    prefix = 'readout.'
    return {
        'weights': {key: value for key, value in weights.items() if not key.startswith(prefix)},
        'map_readout': {key.removeprefix(prefix): value for key, value in weights.items()
                        if key.startswith(prefix)},
    }
