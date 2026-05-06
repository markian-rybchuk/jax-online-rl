from typing import Optional, List, Dict, Any, Union, NamedTuple
import json
from functools import partial
import os
import tempfile
import copy

import tyro
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
from scalax.sharding import MeshShardingHelper, TreePathShardingRule
from tqdm.auto import tqdm
from transformers.generation.flax_utils import GenerationConfig
from transformers import AutoTokenizer
from jax.sharding import PartitionSpec as PS
from optax import softmax_cross_entropy_with_integer_labels
import numpy as np
from jax.experimental.pallas.ops.tpu.paged_attention.quantization_utils import QuantizedTensor, quantize_to_int8, unquantize_from_int8

from llama_train.utils import (
    load_checkpoint, open_with_bucket,
    get_float_dtype_by_name, jax_distributed_initalize,
    jax_distributed_barrier,
)
from llama_train.llama3 import (
    LLaMAConfig, FlaxLLaMAForCausalLM,
    download_openllama_easylm, LLAMA_STANDARD_CONFIGS,
)

class TokensDuctType(NamedTuple):
    input_ids: Union[np.ndarray, List[int]]
    attention_mask: Union[np.ndarray, List[int]]

def process_data_item(
    tokenizer: AutoTokenizer,
    prompt: str,
    max_input_length: int,
    max_output_length: int,
):
    input_tokens = tokenizer.encode(prompt, add_special_tokens=True)
    input_tokens = input_tokens[:max_input_length]
    
    prefill_tokens = input_tokens[:-1]
    prefill_tokens_padded = np.asarray(prefill_tokens + [tokenizer.pad_token_id] * (max_input_length - len(prefill_tokens)))
    # prefill_attention_mask = np.concatenate(((prefill_tokens_padded != tokenizer.pad_token_id).astype(np.int32), np.ones((max_output_length,), dtype=np.int32)), axis=-1)
    prefill_attention_mask = prefill_tokens_padded != tokenizer.pad_token_id
    # prefill_position_ids = np.maximum(np.cumsum(prefill_attention_mask, axis=-1) - 1, 0)[:max_input_length]
    prefill_position_ids = np.maximum(np.cumsum(prefill_attention_mask, axis=-1) - 1, 0)
    
    initial_tokens = np.asarray(input_tokens[-1:])
    initial_attention_mask = np.asarray([1])
    initial_position_ids = np.asarray([prefill_position_ids[max_input_length-1]+1])

    return dict(
        prefill_input_ids=prefill_tokens_padded[None],
        prefill_attention_mask=prefill_attention_mask[None],
        prefill_position_ids=prefill_position_ids[None],
        initial_input_ids=initial_tokens[None],
        initial_attention_mask=initial_attention_mask[None],
        initial_position_ids=initial_position_ids[None],
    )


def main(
    load_model: str,
    data_path: str,
    bsize: int,
    max_input_length: int,
    max_output_length: int,
    save_path: str,
    sharding: str,
    param_dtype: str='bf16',
    activation_dtype: str='fp32',
    generation_config: str='{}',
    model_config_override: str='{}',
    tokenizer_override: str='{}',
    prefill_attention_kernel_config: str='splash:{}',
    generate_attention_kernel_config: str='paged:{}',
    jax_distributed_initalize_config:str='{}',
    n_batches: Optional[int]=None,
    n_generations: Optional[int]=None,
):
    args_dict = dict(locals())
    print(args_dict)
    sharding: List[int] = list(map(lambda x: int(x.strip()), sharding.split(',')))

    param_dtype = get_float_dtype_by_name(param_dtype)
    activation_dtype = get_float_dtype_by_name(activation_dtype)

    generation_config: Dict[str, Any] = json.loads(generation_config)
    model_config_override: Dict[str, Any] = json.loads(model_config_override)
    tokenizer_override: Dict[str, Any] = json.loads(tokenizer_override)
    jax_distributed_initalize_config: Dict[str, Any] = json.loads(jax_distributed_initalize_config)

    jax_distributed_initalize(**jax_distributed_initalize_config)
    jax_distributed_barrier()

    if prefill_attention_kernel_config.startswith('splash:'):
        prefill_attention_kernel_config = json.loads(prefill_attention_kernel_config[len('splash:'):])
        prefill_attention_kernel = 'splash'
    elif prefill_attention_kernel_config.startswith('default:'):
        prefill_attention_kernel_config = json.loads(prefill_attention_kernel_config[len('default:'):])
        prefill_attention_kernel = 'default'
    else:
        raise ValueError(f'Unknown prefill attention kernel config: {prefill_attention_kernel_config}')
    
    if generate_attention_kernel_config.startswith('paged:'):
        generate_attention_kernel_config = json.loads(generate_attention_kernel_config[len('paged:'):])
        generate_attention_kernel = 'paged'
    elif generate_attention_kernel_config.startswith('default:'):
        generate_attention_kernel_config = json.loads(generate_attention_kernel_config[len('default:'):])
        generate_attention_kernel = 'default'
    else:
        raise ValueError(f'Unknown generate attention kernel config: {generate_attention_kernel_config}')

    mesh = MeshShardingHelper(sharding, ['replica', 'fsdp', 'sequence', 'tensor'], mesh_axis_splitting=False)  # Create a 3D mesh with data, fsdp, and model parallelism axes
    with mesh.get_context():
        print('mesh:', mesh.mesh)
        print('loading model ...')

        if load_model.startswith('openllama:'):
            model_paths = download_openllama_easylm(load_model[len('openllama:'):])
            model_paths['remove_dict_prefix'] = None
        elif load_model.startswith('paths:'):
            model_paths = json.loads(load_model[len('paths:'):])
            if not ('remove_dict_prefix' in model_paths):
                model_paths['remove_dict_prefix'] = None
        else:
            raise ValueError(f'Unknown model info type: {load_model}')
        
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
        
        prefill_config = copy.deepcopy(config)
        prefill_config.attention_kernel = prefill_attention_kernel
        prefill_config.attention_kernel_settings = prefill_attention_kernel_config
        
        generate_config = copy.deepcopy(config)
        
        if config_is_temp:
            os.remove(model_paths['config'])
        
        prefill_model = FlaxLLaMAForCausalLM(prefill_config, dtype=activation_dtype, _do_init=False, param_dtype=param_dtype, input_shape=(bsize, 1024))
        generate_model = FlaxLLaMAForCausalLM(generate_config, dtype=activation_dtype, _do_init=False, param_dtype=param_dtype, input_shape=(bsize, 1024))
        generate_model.config.attention_kernel = generate_attention_kernel
        generate_model.config.attention_kernel_settings = generate_attention_kernel_config
        generate_model.config.fp32_logits = True
        
        tokenizer_is_temp = False
        if model_paths['tokenizer'].startswith('gcs://'):
            temp_file = tempfile.NamedTemporaryFile('wb', delete=False)
            with open_with_bucket(model_paths['tokenizer'], 'rb') as f:
                temp_file.write(f.read())
            temp_file.close()
            model_paths['tokenizer'] = temp_file.name
            tokenizer_is_temp = True
        
        tokenizer_kwargs = dict(
            truncation_side='right',
            padding_side='right',
            pad_token="<|reserved_special_token_0|>",
        )
        tokenizer_kwargs.update(tokenizer_override)
        tokenizer = AutoTokenizer.from_pretrained(model_paths['tokenizer'], **tokenizer_kwargs)

        if tokenizer_is_temp:
            os.remove(model_paths['tokenizer'])
        
        # load params sharded
        params_sharding_rules = TreePathShardingRule(*prefill_config.get_partition_rules())
        params_shape = jax.eval_shape(lambda: prefill_model.init_weights(jax.random.PRNGKey(0), (bsize, 1024)))
        shard_param_fns, gather_param_fns = mesh.make_shard_and_gather_fns(params_shape, params_sharding_rules)
        
        @partial(
            mesh.sjit,
            in_shardings=(PS(),),
            out_shardings=params_sharding_rules,
        )
        def init_fn(rng):
            return prefill_model.init_weights(rng, (bsize, 1024))

        if 'params' in model_paths:
            params = load_checkpoint(
                model_paths['params'],
                shard_fns=shard_param_fns,
                remove_dict_prefix=model_paths['remove_dict_prefix'],
            )
        else:
            print('WARNING: no params path provided, initializing with random weights...')
            params = init_fn(jax.random.PRNGKey(0))
        
        print('model loaded.')
        
        def quantize_kv_cache(kv_cache):
            return jax.tree_util.tree_map(
                lambda x: quantize_to_int8(x) if x.shape == 4 else x,
                kv_cache,
            )
        if generate_attention_kernel_config.get('use_int8', False):
            kv_cache_shape = jax.eval_shape(lambda: quantize_kv_cache(prefill_model.init_cache(bsize, max_input_length)))
        else:
            kv_cache_shape = jax.eval_shape(lambda: prefill_model.init_cache(bsize, max_input_length))
        generation_config = GenerationConfig(**generation_config)
        
        @partial(
            mesh.sjit,
            in_shardings=(params_sharding_rules, PS(), PS(), PS(), PS(), PS(), PS(), PS()),
            out_shardings=PS(),
            args_sharding_constraint=(
                params_sharding_rules,
                PS(('replica', 'fsdp'), 'sequence'),
                PS(('replica', 'fsdp'), 'sequence'),
                PS(('replica', 'fsdp'), 'sequence'),
                PS(('replica', 'fsdp'), 'sequence'),
                PS(('replica', 'fsdp'), 'sequence'),
                PS(('replica', 'fsdp'), 'sequence'),
                None,
            ),
            # static_argnums=(8,),
        )
        def generate(
            params: PyTree,
            prefill_input_ids: jnp.ndarray,
            prefill_attention_mask: Optional[jnp.ndarray],
            prefill_position_ids: Optional[jnp.ndarray],
            initial_input_ids: jnp.ndarray,
            initial_attention_mask: Optional[jnp.ndarray],
            initial_position_ids: Optional[jnp.ndarray],
            prng_key: Optional[jnp.ndarray],
            # generation_config: Optional[GenerationConfig],
        ) -> jnp.ndarray:
            kv_cache = jax.tree_util.tree_map(
                lambda x: MeshShardingHelper.with_sharding_constraint(jnp.zeros(x.shape, dtype=x.dtype), PS(("replica", "fsdp"), None, "tensor", None)) if len(x.shape) == 4 else MeshShardingHelper.with_sharding_constraint(jnp.zeros(x.shape, dtype=x.dtype), PS()),
                kv_cache_shape,
            )
            if generate_attention_kernel_config.get('use_int8', False):
                kv_cache = jax.tree_util.tree_map(
                    lambda x: unquantize_from_int8(QuantizedTensor(x.weight, x.scales), dtype=activation_dtype) if isinstance(x, QuantizedTensor) else x,
                    kv_cache,
                    is_leaf=lambda x: isinstance(x, QuantizedTensor) or isinstance(x, jnp.ndarray),
                )
            kv_cache = prefill_model(
                prefill_input_ids,
                prefill_attention_mask,
                prefill_position_ids,
                params=params,
                train=False,
                past_key_values=kv_cache,
            ).past_key_values
            if generate_attention_kernel_config.get('use_int8', False):
                kv_cache = jax.tree_util.tree_map(
                    lambda x: quantize_to_int8(x) if len(x.shape) == 4 else x,
                    kv_cache,
                )
                kv_cache = jax.tree_util.tree_map(
                    lambda x: QuantizedTensor(
                        jnp.concatenate((x.weight, jnp.zeros((x.weight.shape[0], max_output_length, *x.weight.shape[2:]), dtype=x.weight.dtype)), axis=1),
                        jnp.concatenate((x.scales, jnp.zeros((x.scales.shape[0], max_output_length, *x.scales.shape[2:]), dtype=x.scales.dtype)), axis=1),
                    ) if isinstance(x, QuantizedTensor) else x,
                    kv_cache,
                    is_leaf=lambda x: isinstance(x, QuantizedTensor) or isinstance(x, jnp.ndarray),
                )
            else:
                kv_cache = jax.tree_util.tree_map(
                    lambda x: jnp.concatenate((x, jnp.zeros((x.shape[0], max_output_length, *x.shape[2:]), dtype=x.dtype)), axis=1) if len(x.shape) == 4 else x,
                    kv_cache,
                )
            generation = generate_model.generate(
                input_ids=initial_input_ids,
                attention_mask=initial_attention_mask,
                position_ids=initial_position_ids,
                prng_key=prng_key,
                generation_config=generation_config,
                params=params,
                past_key_values=kv_cache,
            )
            return generation.sequences

        if n_generations is None:
            n_generations = 1
        print('loading data ...')
        if data_path.endswith('.jsonl'):
            examples = []
            with open_with_bucket(data_path, 'r') as f:
                for line in f:
                    examples.append(json.loads(line.strip()))
        else:
            with open_with_bucket(data_path, 'r') as f:
                examples = json.load(f)*n_generations
        print('data loaded.')

        if n_batches is None:
            n_batches = (len(examples)+bsize-1) // bsize
        else:
            n_batches = min(n_batches, (len(examples)+bsize-1) // bsize)

        print('running generation ...')
        all_results = []
        prng_key = jax.random.PRNGKey(0)
        for gen_idx in range(1):
            print(f'starting generation round {gen_idx+1} ...')
            for batch_idx in tqdm(range(n_batches)):
                
                batch_prompts = [example['prompt'] for example in examples[(batch_idx*bsize):((batch_idx+1)*bsize)]]
                true_bsize = len(batch_prompts)
                if true_bsize < bsize:
                    batch_prompts += [''] * (bsize-true_bsize)
                
                processed_batch_examples = [process_data_item(
                    tokenizer=tokenizer,
                    prompt=prompt,
                    max_input_length=max_input_length,
                    max_output_length=max_output_length,
                ) for prompt in batch_prompts]

                batch = dict()
                for key in processed_batch_examples[0]:
                    batch[key] = np.concatenate([example[key] for example in processed_batch_examples], axis=0)

                prng_key, new_key = jax.random.split(prng_key)
                generations = generate(
                    params,
                    batch['prefill_input_ids'],
                    batch['prefill_attention_mask'],
                    batch['prefill_position_ids'],
                    batch['initial_input_ids'],
                    batch['initial_attention_mask'],
                    batch['initial_position_ids'],
                    new_key,
                    # GenerationConfig(**generation_config),
                )

                for i in range(true_bsize):
                    all_results.append({
                        'request_type': 'generation',
                        'prefill_tokens': batch['prefill_input_ids'][i].tolist(),
                        'prefill_attention_mask': batch['prefill_attention_mask'][i].tolist(),
                        'initial_tokens': batch['initial_input_ids'][i].tolist(),
                        'initial_attention_mask': batch['initial_attention_mask'][i].tolist(),
                        'generation_tokens': generations[i].tolist(),
                        'generation': tokenizer.decode(generations[i], skip_special_tokens=True),
                        'batch_idx': batch_idx,
                        'example': examples[(batch_idx*bsize)+i],
                        'generation_idx': gen_idx,
                    })
        print('finished generation.')

        jax_distributed_barrier()

        print(f'saving results to {save_path} ...')
        with open_with_bucket(save_path, 'w') as f:
            json.dump({
                'results': all_results,
                'model_config': config.to_dict(),
                'generation_config': generation_config.to_dict(),
                'model_paths': model_paths,
                'n_batches': n_batches,
                'n_examples': len(examples),
                'raw_args': args_dict,
            }, f)
        print('saved.')

        jax_distributed_barrier()
  
if __name__ == "__main__":
    tyro.cli(main)
