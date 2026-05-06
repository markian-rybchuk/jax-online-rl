from typing import Optional, List, Dict, Any, Union, NamedTuple
import json
from functools import partial
import os
import tempfile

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

from llama_train.utils import (
    load_checkpoint, open_with_bucket,
    get_float_dtype_by_name, jax_distributed_initalize,
    jax_distributed_barrier,
)
from llama_train.llama3 import (
    LLaMAConfig, FlaxLLaMAForCausalLM,
    download_openllama_easylm, LLAMA_STANDARD_CONFIGS,
)

def logprobs_from_logits(logits, tokens, valid=None):
    if valid is None:
        valid = jnp.ones(tokens.shape[:2])
    valid = valid.astype(jnp.float32)
    logits = logits.astype(jnp.float32) # for numerical stability
    token_loss = softmax_cross_entropy_with_integer_labels(logits, tokens)
    logprobs = -jnp.sum(token_loss, where=valid > 0.0, axis=-1)
    return logprobs

def process_example_logprobs(
    input_str: str,
    output_str: str,
    max_input_length: int,
    max_output_length: int,
    inputs_tokenizer: AutoTokenizer,
    outputs_tokenizer: AutoTokenizer,
):
    input_tokenization = inputs_tokenizer(
        [input_str],
        padding='max_length',
        truncation=True,
        max_length=max_input_length,
        return_tensors='np',
        add_special_tokens=True,
    )

    output_tokenization = outputs_tokenizer(
        [output_str],
        padding='max_length',
        truncation=True,
        max_length=max_output_length,
        return_tensors='np',
        add_special_tokens=False,
    )

    full_ids = np.concatenate((input_tokenization.input_ids, output_tokenization.input_ids), axis=-1)
    input_ids, target_ids = full_ids[:, :-1], full_ids[:, 1:]
    attention_mask = np.concatenate((input_tokenization.attention_mask, output_tokenization.attention_mask), axis=-1)[:, :-1]
    position_ids = np.maximum(np.cumsum(attention_mask, axis=-1) - 1, 0)
    loss_masks = np.concatenate((np.zeros((1, max_input_length-1), dtype=np.int32), output_tokenization.attention_mask), axis=-1)

    batch_items = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        target_ids=target_ids,
        loss_masks=loss_masks,
    )

    return batch_items

class TokensDuctType(NamedTuple):
    input_ids: Union[np.ndarray, List[int]]
    attention_mask: Union[np.ndarray, List[int]]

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
    inputs_tokenizer_override: str='{}',
    outputs_tokenizer_override: str='{}',
    jax_distributed_initalize_config: str='{}',
    n_batches_generation: Optional[int]=None,
    n_batches_logprob: Optional[int]=None,
    n_generations: Optional[int]=None,
    is_pretokenized: bool=False,
):
    args_dict = dict(locals())
    print(args_dict)
    sharding: List[int] = list(map(lambda x: int(x.strip()), sharding.split(',')))

    param_dtype = get_float_dtype_by_name(param_dtype)
    activation_dtype = get_float_dtype_by_name(activation_dtype)

    generation_config: Dict[str, Any] = json.loads(generation_config)
    model_config_override: Dict[str, Any] = json.loads(model_config_override)
    inputs_tokenizer_override: Dict[str, Any] = json.loads(inputs_tokenizer_override)
    outputs_tokenizer_override: Dict[str, Any] = json.loads(outputs_tokenizer_override)
    jax_distributed_initalize_config: Dict[str, Any] = json.loads(jax_distributed_initalize_config)

    jax_distributed_initalize(**jax_distributed_initalize_config)
    jax_distributed_barrier()

    mesh = MeshShardingHelper(sharding, ['replica', 'fsdp', 'sequence', 'tensor'], mesh_axis_splitting=False)  # Create a 3D mesh with data, fsdp, and model parallelism axes
    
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
    
    if config_is_temp:
        os.remove(model_paths['config'])
    
    model = FlaxLLaMAForCausalLM(config, dtype=activation_dtype, _do_init=False, param_dtype=param_dtype)
    
    tokenizer_is_temp = False
    if model_paths['tokenizer'].startswith('gcs://'):
        temp_file = tempfile.NamedTemporaryFile('wb', delete=False)
        with open_with_bucket(model_paths['tokenizer'], 'rb') as f:
            temp_file.write(f.read())
        temp_file.close()
        model_paths['tokenizer'] = temp_file.name
        tokenizer_is_temp = True
    
    inputs_tokenizer_kwargs = dict(
        truncation_side='left',
        padding_side='left',
        pad_token="<|reserved_special_token_0|>",
    )
    inputs_tokenizer_kwargs.update(inputs_tokenizer_override)
    inputs_tokenizer = AutoTokenizer.from_pretrained(model_paths['tokenizer'], **inputs_tokenizer_kwargs)
    outputs_tokenizer_kwargs = dict(
        truncation_side='right',
        padding_side='right',
        pad_token="<|reserved_special_token_0|>",
    )
    outputs_tokenizer_kwargs.update(outputs_tokenizer_override)
    outputs_tokenizer = AutoTokenizer.from_pretrained(model_paths['tokenizer'], **outputs_tokenizer_kwargs)

    if tokenizer_is_temp:
        os.remove(model_paths['tokenizer'])
    
    # load params sharded
    params_sharding_rules = TreePathShardingRule(*config.get_partition_rules())
    params_shape = jax.eval_shape(lambda: model.init_weights(jax.random.PRNGKey(0), (1, 1)))
    shard_param_fns, gather_param_fns = mesh.make_shard_and_gather_fns(params_shape, params_sharding_rules)
    
    @partial(
        mesh.sjit,
        in_shardings=(PS(),),
        out_shardings=params_sharding_rules,
    )
    def init_fn(rng):
        return model.init_weights(rng, (1, 1))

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

    generation_config = GenerationConfig(**generation_config)

    @partial(
        mesh.sjit,
        in_shardings=(params_sharding_rules, PS(), PS(), PS()),
        out_shardings=PS(),
        args_sharding_constraint=(params_sharding_rules, PS(('replica', 'fsdp')), PS(('replica', 'fsdp')), None),
    )
    def generate(
        params: PyTree,
        input_ids: jnp.ndarray,
        attention_mask: Optional[jnp.ndarray],
        prng_key: Optional[jnp.ndarray],
    ) -> jnp.ndarray:
        generation = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prng_key=prng_key,
            generation_config=generation_config,
            params=params,
        )
        return generation.sequences
    
    @partial(
        mesh.sjit,
        in_shardings=(params_sharding_rules, PS(), PS(), PS(), PS(), PS()),
        out_shardings=PS(),
        args_sharding_constraint=(params_sharding_rules, PS(('replica', 'fsdp')), PS(('replica', 'fsdp')),
                                  PS(('replica', 'fsdp')), PS(('replica', 'fsdp')), PS(('replica', 'fsdp'))),
    )
    def logprobs(
        params: PyTree,
        input_ids: jnp.ndarray,
        attention_mask: jnp.ndarray,
        position_ids: jnp.ndarray,
        target_ids: jnp.ndarray,
        loss_masks: jnp.ndarray,
    ) -> jnp.ndarray:
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            params=params,
            train=False,
        ).logits
        logprob_value = logprobs_from_logits(
            logits, target_ids, loss_masks,
        )
        return logprob_value

    print('loading data ...')
    if data_path.endswith('.jsonl'):
        examples = []
        with open_with_bucket(data_path, 'r') as f:
            for line in f:
                examples.append(json.loads(line.strip()))
    else:
        with open_with_bucket(data_path, 'r') as f:
            examples = json.load(f)
    generation_examples, logprob_examples = [], []
    for example in examples:
        if 'request_type' not in example:
            print('WARNING: request_type not found, assuming generation.')
            example['request_type'] = 'generation'
        if example['request_type'] == 'logprob':
            logprob_examples.append(example)
        elif example['request_type'] == 'generation':
            generation_examples.append(example)
        else:
            raise ValueError(f'Unknown request_type: {example["request_type"]}')
    print('data loaded.')

    if n_batches_generation is None:
        n_batches_generation = (len(generation_examples)+bsize-1) // bsize
    else:
        n_batches_generation = min(n_batches_generation, (len(generation_examples)+bsize-1) // bsize)
    if n_batches_logprob is None:
        n_batches_logprob = (len(logprob_examples)+bsize-1) // bsize
    else:
        n_batches_logprob = min(n_batches_logprob, (len(logprob_examples)+bsize-1) // bsize)

    print('running generation ...')
    all_results_generation = []
    prng_key = jax.random.PRNGKey(0)
    if n_generations is None:
        n_generations = 1
    for gen_idx in range(n_generations):
        print(f'starting generation round {gen_idx+1} ...')
        for batch_idx in tqdm(range(n_batches_generation)):

            if not is_pretokenized:
                batch_prompts = [example['prompt'] for example in generation_examples[(batch_idx*bsize):((batch_idx+1)*bsize)]]
                true_bsize = len(batch_prompts)
                if true_bsize < bsize:
                    batch_prompts += [''] * (bsize-true_bsize)

                input_batch = inputs_tokenizer(
                    batch_prompts,
                    padding='max_length',
                    truncation=True,
                    max_length=max_input_length,
                    return_tensors='np',
                    add_special_tokens=True,
                )
            else:
                input_batch = []
                for item in generation_examples[(batch_idx*bsize):((batch_idx+1)*bsize)]:
                    input_ids = item['input_ids'][:max_input_length]
                    attention_mask = [1]*len(input_ids)
                    input_ids = [inputs_tokenizer.pad_token_id] * (max_input_length-len(input_ids)) + input_ids
                    attention_mask = [0] * (max_input_length-len(attention_mask)) + attention_mask
                    input_batch.append(TokensDuctType(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    ))
                true_bsize = len(input_batch)
                if true_bsize < bsize:
                    input_batch += [TokensDuctType([inputs_tokenizer.pad_token_id]*max_input_length, [0]*max_input_length)] * (bsize-true_bsize)
                input_batch = TokensDuctType(
                    input_ids=np.stack([np.asarray(item.input_ids, dtype=np.int32) for item in input_batch], axis=0),
                    attention_mask=np.stack([np.asarray(item.attention_mask, dtype=np.int32) for item in input_batch], axis=0),
                )

            prng_key, new_key = jax.random.split(prng_key)
            generations = generate(
                params,
                input_batch.input_ids,
                input_batch.attention_mask,
                new_key,
            )

            for i in range(true_bsize):
                all_results_generation.append({
                    'request_type': 'generation',
                    'prompt_tokens': input_batch.input_ids[i].tolist(),
                    'prompt_attention_mask': input_batch.attention_mask[i].tolist(),
                    'generation_tokens': generations[i].tolist(),
                    'generation': inputs_tokenizer.decode(generations[i], skip_special_tokens=True),
                    'batch_idx': batch_idx,
                    'example': generation_examples[(batch_idx*bsize)+i],
                    'generation_idx': gen_idx,
                })
    print('finished generation.')

    print('running logprobs ...')
    all_results_logprob = []
    for batch_idx in tqdm(range(n_batches_logprob)):

        if not is_pretokenized:
            batch_items = [(example['prompt'], example['target']) for example in logprob_examples[(batch_idx*bsize):((batch_idx+1)*bsize)]]
            true_bsize = len(batch_items)
            if true_bsize < bsize:
                batch_items += [('', '')] * (bsize-true_bsize)

            processed_batch_examples = []
            for prompt_item, target_item in batch_items:
                processed_batch_examples.append(process_example_logprobs(
                    prompt_item,
                    target_item,
                    max_input_length,
                    max_output_length,
                    inputs_tokenizer,
                    outputs_tokenizer,
                ))
        else:
            raise NotImplementedError
        
        batch = dict()
        for key in processed_batch_examples[0]:
            batch[key] = np.concatenate([example[key] for example in processed_batch_examples], axis=0)
        
        logprobs_value = logprobs(
            params,
            batch['input_ids'],
            batch['attention_mask'],
            batch['position_ids'],
            batch['target_ids'],
            batch['loss_masks'],
        )

        for i in range(true_bsize):
            all_results_logprob.append({
                'request_type': 'logprob',
                'prompt_tokens': batch['input_ids'][i].tolist(),
                'prompt_attention_mask': batch['attention_mask'][i].tolist(),
                'target_tokens': batch['target_ids'][i].tolist(),
                'loss_masks': batch['loss_masks'][i].tolist(),
                'logprob': float(logprobs_value[i].item()),
                'batch_idx': batch_idx,
                'example': logprob_examples[(batch_idx*bsize)+i],
            })
    print('finished logprobs.')

    all_results = all_results_generation + all_results_logprob

    jax_distributed_barrier()

    print(f'saving results to {save_path} ...')
    with open_with_bucket(save_path, 'w') as f:
        json.dump({
            'results': all_results,
            'model_config': config.to_dict(),
            'generation_config': generation_config.to_dict(),
            'model_paths': model_paths,
            'n_batches_generation': n_batches_generation,
            'n_batches_logprob': n_batches_logprob,
            'n_examples_generation': len(generation_examples),
            'n_examples_logprob': len(logprob_examples),
            'raw_args': args_dict,
        }, f)
    print('saved.')

    jax_distributed_barrier()

if __name__ == "__main__":
    tyro.cli(main)
