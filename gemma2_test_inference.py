from typing import Optional, List, Dict, Any, Sequence
import json
from functools import partial
import os
import tempfile
import dataclasses

import tyro
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
from scalax.sharding import MeshShardingHelper, TreePathShardingRule
from tqdm.auto import tqdm
from jax.sharding import PartitionSpec as PS

from llama_train.utils import (
    load_checkpoint, open_with_bucket,
    get_float_dtype_by_name, jax_distributed_initalize,
    jax_distributed_barrier,
)
from llama_train import gemma2
import sentencepiece as spm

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
    jax_distributed_initalize_config: str='{}',
    n_batches_generation: Optional[int]=None,
    n_generations: Optional[int]=None,
):
    args_dict = dict(locals())
    print(args_dict)
    sharding: List[int] = list(map(lambda x: int(x.strip()), sharding.split(',')))

    param_dtype = get_float_dtype_by_name(param_dtype)
    activation_dtype = get_float_dtype_by_name(activation_dtype)

    generation_config: Dict[str, Any] = json.loads(generation_config)
    model_config_override: Dict[str, Any] = json.loads(model_config_override)
    jax_distributed_initalize_config: Dict[str, Any] = json.loads(jax_distributed_initalize_config)

    jax_distributed_initalize(**jax_distributed_initalize_config)
    jax_distributed_barrier()

    mesh = MeshShardingHelper(sharding, ['replica', 'fsdp', 'sequence', 'tensor'], mesh_axis_splitting=False)  # Create a 3D mesh with data, fsdp, and model parallelism axes
    
    with mesh.get_context():
        print('mesh:', mesh.mesh)
        print('loading model ...')

        if load_model.startswith('paths:'):
            model_paths = json.loads(load_model[len('paths:'):])
            if not ('remove_dict_prefix' in model_paths):
                model_paths['remove_dict_prefix'] = None
        else:
            raise ValueError(f'Unknown model info type: {load_model}')
        
        cache_size = 1024
        if 'cache_size' in model_paths:
            cache_size = model_paths['cache_size']

        config = gemma2.CONFIG_NAME_MAP[model_paths['config']](
            cache_size,
        )
        config = dataclasses.replace(config, **model_config_override)

        tokenizer_is_temp = False
        if model_paths['tokenizer'].startswith('gcs://'):
            temp_file = tempfile.NamedTemporaryFile('wb', delete=False)
            with open_with_bucket(model_paths['tokenizer'], 'rb') as f:
                temp_file.write(f.read())
            temp_file.close()
            model_paths['tokenizer'] = temp_file.name
            tokenizer_is_temp = True
        
        vocab = spm.SentencePieceProcessor()
        vocab.Load(model_paths['tokenizer'])

        if tokenizer_is_temp:
            os.remove(model_paths['tokenizer'])
        
        model = gemma2.Transformer(config)

        # load params sharded
        params_sharding_rules = TreePathShardingRule(*config.get_partition_rules())
        params_shape = jax.eval_shape(lambda: model.init(
            {"params": jax.random.PRNGKey(0)},
            jnp.zeros((1, 1), dtype=jnp.int32),
            jnp.zeros((1, 1), dtype=jnp.int32),
            cache=None,
            attention_mask=jnp.ones((1, 1), dtype=jnp.int32),
        ))['params']
        shard_param_fns, gather_param_fns = mesh.make_shard_and_gather_fns(params_shape, params_sharding_rules)
        
        @partial(
            mesh.sjit,
            in_shardings=(PS(),),
            out_shardings=params_sharding_rules,
        )
        def init_fn(rng):
            return model.init(
                {"params": rng},
                jnp.zeros((1, 1), dtype=jnp.int32),
                jnp.zeros((1, 1), dtype=jnp.int32),
                cache=None,
                attention_mask=jnp.ones((1, 1), dtype=jnp.int32),
            )['params']

        if 'params' in model_paths:
            params = load_checkpoint(
                model_paths['params'],
                shard_fns=shard_param_fns,
                remove_dict_prefix=model_paths['remove_dict_prefix'],
            )
        else:
            print('WARNING: no params path provided, initializing with random weights...')
            params = init_fn(jax.random.PRNGKey(0))
        
        sampler = gemma2.Sampler(
            transformer=model,
            vocab=vocab,
            params=params,
        )
        
        print('model loaded.')

        sample_state_sharding = TreePathShardingRule(
            ("decoding_step", PS(None)),
            ("num_input_tokens", PS(None)),
            ("token_buffer", PS(None)),
            ("positions", PS(('replica', 'fsdp'), 'sequence')),
            (r"cache/layer_\d+/k", PS(('replica', 'fsdp'), 'sequence', 'tensor', None)),
            (r"cache/layer_\d+/v", PS(('replica', 'fsdp'), 'sequence', 'tensor', None)),
            (r"cache/layer_\d+/end_index", PS(None)),
            ("done", PS(('replica', 'fsdp'))),
            ("total_sampling_steps", PS(None)),
            ("logits_buffer", PS(('replica', 'fsdp'), 'sequence', 'tensor')),
            ("forbidden_token_ids", PS(None)),
        )

        @partial(
            mesh.sjit,
            in_shardings=(params_sharding_rules, sample_state_sharding),
            out_shardings=sample_state_sharding,
            args_sharding_constraint=(params_sharding_rules, sample_state_sharding),
        )
        def _sharded_sample_fn(
            params: PyTree,
            sampler_state: gemma2._SamplingState,
        ) -> jnp.ndarray:
            new_state = sampler._sample_fn(
                params=params,
                initial_sampling_state=sampler_state,
            )
            return new_state
        
        @partial(
            mesh.sjit,
            in_shardings=(PS(),),
            out_shardings=sample_state_sharding,
        )
        def _sharded_sample_state(
            state: gemma2._SamplingState,
        ) -> jnp.ndarray:
            return state

        sampler._compiled_sample_fn = _sharded_sample_fn
        sampler._compiled_shard_sample_state = _sharded_sample_state

        print('loading data ...')
        if data_path.endswith('.jsonl'):
            examples = []
            with open_with_bucket(data_path, 'r') as f:
                for line in f:
                    examples.append(json.loads(line.strip()))
        else:
            with open_with_bucket(data_path, 'r') as f:
                examples = json.load(f)
        print('data loaded.')

        if n_batches_generation is None:
            n_batches_generation = (len(examples)+bsize-1) // bsize
        else:
            n_batches_generation = min(n_batches_generation, (len(examples)+bsize-1) // bsize)

        print('running generation ...')
        all_results_generation = []
        prng_key = jax.random.PRNGKey(0)
        if n_generations is None:
            n_generations = 1
        for gen_idx in range(n_generations):
            print(f'starting generation round {gen_idx+1} ...')
            for batch_idx in tqdm(range(n_batches_generation)):

                batch_prompts = [example['prompt'] for example in examples[(batch_idx*bsize):((batch_idx+1)*bsize)]]
                true_bsize = len(batch_prompts)
                if true_bsize < bsize:
                    batch_prompts += [''] * (bsize-true_bsize)

                prng_key, new_key = jax.random.split(prng_key)
                generations = sampler(
                    batch_prompts,
                    total_generation_steps=max_output_length,
                    **generation_config,
                ).text

                for i in range(true_bsize):
                    all_results_generation.append({
                        'request_type': 'generation',
                        'output': generations[i],
                        'batch_idx': batch_idx,
                        'example': examples[(batch_idx*bsize)+i],
                        'generation_idx': gen_idx,
                    })
        print('finished generation.')

        all_results = all_results_generation

        jax_distributed_barrier()

        print(f'saving results to {save_path} ...')
        with open_with_bucket(save_path, 'w') as f:
            json.dump({
                'results': all_results,
                'generation_config': generation_config,
                'model_paths': model_paths,
                'n_batches_generation': n_batches_generation,
                'raw_args': args_dict,
            }, f)
        print('saved.')

        jax_distributed_barrier()

if __name__ == "__main__":
    tyro.cli(main)
