import os
import json
import tempfile
import gc
import shutil
from typing import Dict, Any
import jax
import torch
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaConfig
from llama_train.llama3 import LLaMAConfig, LLAMA_STANDARD_CONFIGS
import tyro
from llama_train.utils import (
    load_checkpoint, open_with_bucket,
    float_tensor_to_dtype,
)
from flax.traverse_util import flatten_dict

def permute(w, n_heads, input_dim, output_dim):
    # permute for sliced rotary embedding
    return w.view(
        n_heads, output_dim // n_heads // 2, 2, input_dim
    ).transpose(1, 2).reshape(output_dim, input_dim)

def match_keywords(string, positives, negatives):
    for positive in positives:
        if positive not in string:
            return False
    for negative in negatives:
        if negative in string:
            return False
    return True

def main(
    load_model: str,
    output_path: str,
    model_config_override: str='{}',
):
    model_config_override: Dict[str, Any] = json.loads(model_config_override)

    if load_model.startswith('paths:'):
        model_paths = json.loads(load_model[len('paths:'):])
        if not ('remove_dict_prefix' in model_paths):
            model_paths['remove_dict_prefix'] = None
    else:
        raise ValueError(f'Unknown model info type: {load_model}')
        
    os.makedirs(output_path, exist_ok=True)
    tmp_model_path = os.path.join(output_path, "tmp")
    os.makedirs(tmp_model_path, exist_ok=True)
    
    config_is_temp = False
    if 'config' in model_paths and model_paths['config'].startswith('gcs://'):
        temp_file = tempfile.NamedTemporaryFile('wb', delete=False)
        with open_with_bucket(model_paths['config'], 'rb') as f:
            temp_file.write(f.read())
        temp_file.close()
        model_paths['config'] = temp_file.name
        config_is_temp = True
    
    if 'config' in model_paths:
        config = LLaMAConfig.from_pretrained(model_paths['config'], **model_config_override)
    elif 'default_config_name' in model_paths:
        config = LLaMAConfig(**LLAMA_STANDARD_CONFIGS[model_paths['default_config_name']], **model_config_override)
    else:
        config = LLaMAConfig(**model_config_override)
    
    if config_is_temp:
        os.remove(model_paths['config'])
    
    with jax.default_device(jax.devices('cpu')[0]):
        params = load_checkpoint(
            model_paths['params'],
            shard_fns=None,
            remove_dict_prefix=model_paths['remove_dict_prefix'],
            convert_to_dtypes=None,
        )
    
    flax_params = flatten_dict(params, sep='.')
    torch_params = {}
    for key, tensor in flax_params.items():
        if match_keywords(key, ["kernel"], ["norm", 'ln_f']):
            tensor = tensor.T
        torch_params[key] = torch.tensor(
            float_tensor_to_dtype(tensor, 'fp32'), dtype=torch.float16
        )
    
    params = torch_params
    
    n_layers = config.num_hidden_layers
    n_heads = config.num_attention_heads
    n_kv_heads = config.num_key_value_heads
    dim = config.hidden_size
    dims_per_head = dim // n_heads
    base = config.rope_theta
    inv_freq = 1.0 / (base ** (torch.arange(0, dims_per_head, 2).float() / dims_per_head))

    param_count = 0
    index_dict = {"weight_map": {}}
    for layer_i in range(n_layers):
        filename = f"pytorch_model-{layer_i + 1}-of-{n_layers + 1}.bin"
        state_dict = {
            f"model.layers.{layer_i}.self_attn.q_proj.weight": permute(
                params[f"transformer.h.{layer_i}.attention.wq.kernel"],
                config.num_attention_heads,
                config.hidden_size,
                config.hidden_size,
            ),
            f"model.layers.{layer_i}.self_attn.k_proj.weight": permute(
                params[f"transformer.h.{layer_i}.attention.wk.kernel"],
                config.num_key_value_heads,
                config.hidden_size,
                config.hidden_size // (
                    config.num_attention_heads
                    // config.num_key_value_heads
                ),
            ),
            f"model.layers.{layer_i}.self_attn.v_proj.weight": params[f"transformer.h.{layer_i}.attention.wv.kernel"],
            f"model.layers.{layer_i}.self_attn.o_proj.weight": params[f"transformer.h.{layer_i}.attention.wo.kernel"],

            f"model.layers.{layer_i}.mlp.gate_proj.weight": params[f"transformer.h.{layer_i}.feed_forward.w1.kernel"],
            f"model.layers.{layer_i}.mlp.down_proj.weight": params[f"transformer.h.{layer_i}.feed_forward.w2.kernel"],
            f"model.layers.{layer_i}.mlp.up_proj.weight": params[f"transformer.h.{layer_i}.feed_forward.w3.kernel"],

            f"model.layers.{layer_i}.input_layernorm.weight": params[f"transformer.h.{layer_i}.attention_norm.kernel"],
            f"model.layers.{layer_i}.post_attention_layernorm.weight": params[f"transformer.h.{layer_i}.ffn_norm.kernel"],

        }

        state_dict[f"model.layers.{layer_i}.self_attn.rotary_emb.inv_freq"] = inv_freq
        for k, v in state_dict.items():
            index_dict["weight_map"][k] = filename
            param_count += v.numel()
        torch.save(state_dict, os.path.join(tmp_model_path, filename))

    filename = f"pytorch_model-{n_layers + 1}-of-{n_layers + 1}.bin"
        # Unsharded
    state_dict = {
        "model.embed_tokens.weight": params["transformer.wte.embedding"],
        "model.norm.weight": params["transformer.ln_f.kernel"],
        "lm_head.weight": params["lm_head.kernel"],
    }

    for k, v in state_dict.items():
        index_dict["weight_map"][k] = filename
        param_count += v.numel()
    torch.save(state_dict, os.path.join(tmp_model_path, filename))

    # Write configs
    index_dict["metadata"] = {"total_size": param_count * 2}
    with open(os.path.join(tmp_model_path, "pytorch_model.bin.index.json"), 'w') as f:
        json.dump(index_dict, f)

    config = LlamaConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        initializer_range=config.initializer_range,
        rms_norm_eps=config.rms_norm_eps,
        max_position_embeddings=config.max_sequence_length,
        rope_theta=config.rope_theta,
    )
    config.save_pretrained(tmp_model_path)

    # Make space so we can load the model properly now.
    del state_dict
    del params
    gc.collect()

    print("Loading the checkpoint in a Llama model.")
    model = LlamaForCausalLM.from_pretrained(tmp_model_path, torch_dtype=torch.float16)
    # Avoid saving this as part of the config.
    del model.config._name_or_path

    print("Saving in the Transformers format.")
    model.save_pretrained(output_path)
    shutil.rmtree(tmp_model_path)


if __name__ == "__main__":
    tyro.cli(main)

