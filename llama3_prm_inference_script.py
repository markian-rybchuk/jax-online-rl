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
from jax.sharding import PartitionSpec as PS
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

def process_example(
    input_ids: np.ndarray,
    max_length: int,
    PAD_TOKEN_ID: int,
):
    input_ids = np.asarray(input_ids)
    assert len(input_ids.shape) == 1
    input_length = min(len(input_ids), max_length)
    input_ids = np.concatenate((input_ids[:input_length], np.full((max_length-input_length,), PAD_TOKEN_ID)), axis=-1)
    attention_mask = np.concatenate((np.full((input_length,), 1), np.full((max_length-input_length,), 0)), axis=-1)
    position_ids = np.maximum(np.cumsum(attention_mask, axis=-1) - 1, 0)

    input_ids = input_ids[None]
    attention_mask = attention_mask[None]
    position_ids = position_ids[None]

    assert input_ids.shape == attention_mask.shape == position_ids.shape
    assert input_ids.shape[1] == max_length

    batch_items = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )

    return batch_items

class TokensDuctType(NamedTuple):
    input_ids: Union[np.ndarray, List[int]]
    attention_mask: Union[np.ndarray, List[int]]

def main(
    load_model: str,
    data_path: str,
    bsize: int,
    max_length: int,
    save_path: str,
    sharding: str,
    param_dtype: str='bf16',
    activation_dtype: str='fp32',
    model_config_override: str='{}',
    jax_distributed_initalize_config: str='{}',
    n_batches: Optional[int]=None,
    PAD_TOKEN_ID: Optional[int]=None,
    OUTPUT_TOKEN_ID: Optional[int]=None,
    physical_axis_splitting: bool=False,
):
    args_dict = dict(locals())
    print(args_dict)
    sharding: List[int] = list(map(lambda x: int(x.strip()), sharding.split(',')))

    param_dtype = get_float_dtype_by_name(param_dtype)
    activation_dtype = get_float_dtype_by_name(activation_dtype)

    model_config_override: Dict[str, Any] = json.loads(model_config_override)
    jax_distributed_initalize_config: Dict[str, Any] = json.loads(jax_distributed_initalize_config)

    jax_distributed_initalize(**jax_distributed_initalize_config)
    jax_distributed_barrier()

    mesh = MeshShardingHelper(sharding, ['replica', 'fsdp', 'sequence', 'tensor'], mesh_axis_splitting=physical_axis_splitting)  # Create a 3D mesh with data, fsdp, and model parallelism axes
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
        
        if config_is_temp:
            os.remove(model_paths['config'])
        
        model = FlaxLLaMAForCausalLM(config, dtype=activation_dtype, _do_init=False, param_dtype=param_dtype, input_shape=(bsize, max_length))

        if PAD_TOKEN_ID is None:
            PAD_TOKEN_ID = 128004
        if OUTPUT_TOKEN_ID is None:
            OUTPUT_TOKEN_ID = 128013
        
        # load params sharded
        params_sharding_rules = TreePathShardingRule(*config.get_partition_rules())
        intermediate_sharding_rules = config.get_intermediate_sharding_rules()
        batch_sharding_rules = config.get_batch_sharding()

        params_shape = jax.eval_shape(lambda: model.init_weights(jax.random.PRNGKey(0), (bsize, max_length)))
        shard_param_fns, gather_param_fns = mesh.make_shard_and_gather_fns(params_shape, params_sharding_rules)
        
        @partial(
            mesh.sjit,
            in_shardings=(PS(),),
            out_shardings=params_sharding_rules,
            annotation_shardings=intermediate_sharding_rules,
        )
        def init_fn(rng):
            return model.init_weights(rng, (bsize, max_length))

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
        
        @partial(
            mesh.sjit,
            in_shardings=(params_sharding_rules, PS(), PS(), PS()),
            out_shardings=PS(),
            args_sharding_constraint=(params_sharding_rules, batch_sharding_rules,
                                      batch_sharding_rules, batch_sharding_rules),
            annotation_shardings=intermediate_sharding_rules,
        )
        def scores(
            params: PyTree,
            input_ids: jnp.ndarray,
            attention_mask: jnp.ndarray,
            position_ids: jnp.ndarray,
        ) -> jnp.ndarray:
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                params=params,
                train=False,
            ).logits
            pred_logits = logits[:, :, OUTPUT_TOKEN_ID]
            return pred_logits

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

        if n_batches is None:
            n_batches = (len(examples)+bsize-1) // bsize
        else:
            n_batches = min(n_batches, (len(examples)+bsize-1) // bsize)

        print('running logprobs ...')
        all_results = []
        for batch_idx in tqdm(range(n_batches)):
            batch_items = [example for example in examples[(batch_idx*bsize):((batch_idx+1)*bsize)]]
            true_bsize = len(batch_items)
            if true_bsize < bsize:
                batch_items += [{
                    'input_ids': [PAD_TOKEN_ID]*max_length,
                    'attention_mask': [0]*max_length,
                    'position_ids': [0]*max_length,
                }] * (bsize-true_bsize)

            processed_batch_examples = []
            for example in batch_items:
                processed_batch_examples.append(process_example(
                    example['input_ids'],
                    max_length,
                    PAD_TOKEN_ID,
                ))
            
            batch = dict()
            for key in processed_batch_examples[0]:
                batch[key] = np.concatenate([example[key] for example in processed_batch_examples], axis=0)
            
            all_scores = scores(
                params,
                batch['input_ids'],
                batch['attention_mask'],
                batch['position_ids'],
            )

            for i in range(true_bsize):
                all_results.append({
                    'request_type': 'prm_score',
                    'scores': all_scores[i, :batch['attention_mask'][i].sum()].tolist(),
                    'batch_idx': batch_idx,
                    'example': batch_items[i],
                })
        print('finished logprobs.')

        jax_distributed_barrier()

        print(f'saving results to {save_path} ...')
        with open_with_bucket(save_path, 'w') as f:
            json.dump({
                'results': all_results,
                'model_config': config.to_dict(),
                'model_paths': model_paths,
                'n_batches': n_batches,
                'n_examples': len(examples),
                'raw_args': args_dict,
            }, f)
        print('saved.')

        jax_distributed_barrier()

if __name__ == "__main__":
    tyro.cli(main)
