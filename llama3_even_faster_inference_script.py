from typing import Optional, List, Dict, Any, Union, NamedTuple, Tuple, Iterator, Iterable, Generator
import json
from functools import partial
import os
import tempfile
import copy
from collections import defaultdict
import time

import tyro
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
from scalax.sharding import MeshShardingHelper, TreePathShardingRule
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from jax.sharding import PartitionSpec as PS
import numpy as np
from flax import struct
import flax.serialization
from jax.experimental.shard_map import shard_map

from llama_train.utils import (
    load_checkpoint, open_with_bucket,
    get_float_dtype_by_name, jax_distributed_initalize,
    jax_distributed_barrier,
)
from llama_train.llama3 import (
    LLaMAConfig, FlaxLLaMAForCausalLM,
    download_openllama_easylm, LLAMA_STANDARD_CONFIGS,
)

profileing_stats = defaultdict(list)

def profile_fn(fn, name):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = fn(*args, **kwargs)
        result = jax.block_until_ready(result)
        end_time = time.time()
        profileing_stats[name].append(end_time - start_time)
        return result
    return wrapper

def print_profileing_stats(skip_first_n_calls: int=2):
    for name, stats in profileing_stats.items():
        print(f'{name}: {np.mean(stats[skip_first_n_calls:]):.4f}s - {len(stats)} calls - total time: {np.mean(stats[skip_first_n_calls:])*len(stats):.4f}s')

def process_data_item(
    tokenizer: AutoTokenizer,
    prompt: str,
    max_input_length: int,
):
    input_tokens = tokenizer.encode(prompt, add_special_tokens=True)
    input_tokens = input_tokens[-max_input_length:]
    
    input_tokens_padded = np.asarray(input_tokens + [tokenizer.pad_token_id] * (max_input_length - len(input_tokens)))
    attention_mask = input_tokens_padded != tokenizer.pad_token_id
    position_ids = np.maximum(np.cumsum(attention_mask, axis=-1) - 1, 0)

    return dict(
        input_ids=input_tokens_padded[None],
        attention_mask=attention_mask[None],
        position_ids=position_ids[None],
    )

def get_index_gather_fn(
    mesh,
    input_kv_cache_sharding_rules,
    output_kv_cache_sharding_rules,
    max_input_length: int,
):
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(input_kv_cache_sharding_rules, PS()),
        out_specs=output_kv_cache_sharding_rules,
        check_rep=False,
    )
    def index_gather(
        kv_cache,
        index,
    ):
        shard_index = jax.lax.axis_index(('replica', 'fsdp'))
        shard_bsize = kv_cache['transformer']['h']['0']['attention']['cached_key'].shape[0]
        global_start = shard_index * shard_bsize
        global_end = global_start + shard_bsize
        belongs_to_this_shard = (index >= global_start) & (index < global_end)
        local_index = (index - global_start) % shard_bsize
        def extract_slice(x):
            return jnp.where(belongs_to_this_shard,
                            x[local_index, :max_input_length, :, :],
                            jnp.zeros_like(x[0, :max_input_length, :, :]))
        local_selected = jax.tree_util.tree_map(lambda x: (extract_slice(x)[None] if len(x.shape) == 4 else x), kv_cache)
        gathered = jax.tree_util.tree_map(lambda x: jax.lax.psum(x, ('replica', 'fsdp')) if len(x.shape) == 4 else x, local_selected)
        return gathered
    return index_gather

def get_index_scatter_fn(
    mesh,
    source_kv_cache_sharding_rules,
    target_kv_cache_sharding_rules,
):
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(source_kv_cache_sharding_rules, target_kv_cache_sharding_rules, PS()),
        out_specs=target_kv_cache_sharding_rules,
    )
    def index_scatter(
        source_kv_cache,
        target_kv_cache,
        indicies,
    ):
        shard_index = jax.lax.axis_index(('replica', 'fsdp'))
        shard_bsize = target_kv_cache['transformer']['h']['0']['attention']['cached_key'].shape[0]
        global_start = shard_index * shard_bsize
        global_end = global_start + shard_bsize
        belongs_to_this_shard = (indicies >= global_start) & (indicies < global_end)
        local_indicies = (indicies - global_start) % shard_bsize
        perturbed_local_indicies = ((local_indicies+1) * belongs_to_this_shard)
        def extract_slice(x, y):
            broadcasted_x = jnp.where(belongs_to_this_shard[..., None, None, None], x, y[local_indicies, :x.shape[1], :, :])
            return jnp.concatenate((jnp.zeros(y.shape[1:], dtype=y.dtype)[None], y), axis=0).at[perturbed_local_indicies, :x.shape[1], :, :].set(broadcasted_x)[1:]
        local_selected = jax.tree_util.tree_map(lambda x, y: extract_slice(x, y) if len(x.shape) == 4 else x, source_kv_cache, target_kv_cache)
        return local_selected
    return index_scatter

def get_single_index_scatter_fn(
    mesh,
    source_kv_cache_sharding_rules,
    target_kv_cache_sharding_rules,
):
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(source_kv_cache_sharding_rules, target_kv_cache_sharding_rules, PS()),
        out_specs=target_kv_cache_sharding_rules,
    )
    def index_scatter(
        source_kv_cache,
        target_kv_cache,
        index,
    ):
        shard_index = jax.lax.axis_index(('replica', 'fsdp'))
        shard_bsize = target_kv_cache['transformer']['h']['0']['attention']['cached_key'].shape[0]
        global_start = shard_index * shard_bsize
        global_end = global_start + shard_bsize
        belongs_to_this_shard = (index >= global_start) & (index < global_end)
        local_index = (index - global_start) % shard_bsize
        def extract_slice(x, y):
            broadcasted_x = jnp.where(belongs_to_this_shard, x[0], y[local_index, :x.shape[1]])
            return y.at[local_index, :x.shape[1]].set(broadcasted_x)
        local_selected = jax.tree_util.tree_map(lambda x, y: extract_slice(x, y) if len(x.shape) == 4 else x, source_kv_cache, target_kv_cache)
        return local_selected
    return index_scatter

def get_index_scatter_fn_v2(
    mesh,
    kv_cache_sharding_rules,
):
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(kv_cache_sharding_rules, kv_cache_sharding_rules, PS(('replica', 'fsdp')), PS(('replica', 'fsdp'))),
        out_specs=kv_cache_sharding_rules,
    )
    def index_scatter(
        source_kv_cache,
        target_kv_cache,
        indicies,
        mask,
    ):
        def extract_slice(source, target):
            return target.at[indicies, :source.shape[1]].set(jnp.where(mask[..., None, None, None], source, target[indicies, :source.shape[1]]))
        local_scattered = jax.tree_util.tree_map(lambda x, y: extract_slice(x, y) if len(x.shape) == 4 else y, source_kv_cache, target_kv_cache)
        return local_scattered
    return index_scatter

def get_single_index_scatter_fn_v2(
    mesh,
    kv_cache_sharding_rules,
):
    @partial(
        shard_map,
        mesh=mesh,
        in_specs=(kv_cache_sharding_rules, PS(('replica', 'fsdp')), PS(('replica', 'fsdp'))),
        out_specs=kv_cache_sharding_rules,
    )
    def index_scatter(
        kv_cache,
        from_index,
        to_index,
    ):
        def extract_slice(x):
            return x.at[to_index].set(x[from_index])
        local_selected = jax.tree_util.tree_map(lambda x: extract_slice(x) if len(x.shape) == 4 else x, kv_cache)
        return local_selected
    return index_scatter

@struct.dataclass
class GenerationConfig:
    temperature: float = 1.0
    max_output_length: int = 1024
    stop_tokens: Optional[Tuple[Tuple[int, ...], ...]] = None
    pad_token_id: int = 0

    def to_dict(self):
        return flax.serialization.to_state_dict(self)

@struct.dataclass
class GenerationState:
    kv_cache: PyTree
    tokens: jnp.ndarray # [bsize, max_output_length]
    logprobs: jnp.ndarray # [bsize, max_output_length]
    dones: jnp.ndarray # [bsize]
    next_tokens: jnp.ndarray # [bsize]
    prefix_lengths: jnp.ndarray # [bsize]
    generation_lengths: jnp.ndarray # [bsize]
    temperature: jnp.ndarray # scalar
    max_output_length: jnp.ndarray # scalar
    stop_tokens: Optional[jnp.ndarray] # [n_stop_seqs, max_stop_seq_len] -- left padded with pad_token_id
    trail_tokens: Optional[jnp.ndarray] # [bsize, max_trail_seq_len] -- left padded with pad_token_id
    pad_token_id: jnp.ndarray # scalar
    frozen_items: jnp.ndarray # [bsize]

    @classmethod
    def init(
        cls,
        bsize: int,
        kv_cache: PyTree,
        generation_config: GenerationConfig,
    ):
        stop_tokens = generation_config.stop_tokens
        trail_tokens = None
        if stop_tokens is not None:
            max_stop_seq_len = max(len(stop_seq) for stop_seq in stop_tokens)
            stop_tokens = [[generation_config.pad_token_id] * (max_stop_seq_len - len(stop_seq)) + list(stop_seq) for stop_seq in stop_tokens]
            stop_tokens = jnp.asarray(stop_tokens, dtype=jnp.int32)
            trail_tokens = jnp.full((bsize, max_stop_seq_len), generation_config.pad_token_id, dtype=jnp.int32)
        return cls(
            kv_cache=kv_cache,
            tokens=jnp.full((bsize, generation_config.max_output_length), generation_config.pad_token_id, dtype=jnp.int32),
            logprobs=jnp.zeros((bsize, generation_config.max_output_length), dtype=jnp.float32),
            dones=jnp.full((bsize,), False, dtype=jnp.bool_),
            next_tokens=jnp.full((bsize,), generation_config.pad_token_id, dtype=jnp.int32),
            prefix_lengths=jnp.zeros((bsize,), dtype=jnp.int32),
            generation_lengths=jnp.zeros((bsize,), dtype=jnp.int32),
            temperature=jnp.asarray(generation_config.temperature, dtype=jnp.float32),
            max_output_length=jnp.asarray(generation_config.max_output_length, dtype=jnp.int32),
            stop_tokens=stop_tokens,
            trail_tokens=trail_tokens,
            pad_token_id=jnp.asarray(generation_config.pad_token_id, dtype=jnp.int32),
            frozen_items=jnp.full((bsize,), False, dtype=jnp.bool_),
        )
    
    def insert_tokens(
        self,
        kv_cache: PyTree,
        tokens: jnp.ndarray, # [bsize]
        logprobs: jnp.ndarray, # [bsize]
    ):
        all_frozen = jnp.logical_or(self.frozen_items, self.dones)
        new_tokens = self.tokens.at[jnp.arange(tokens.shape[0]), self.generation_lengths].set(
            jnp.where(all_frozen, self.pad_token_id, tokens),
        )
        new_logprobs = self.logprobs.at[jnp.arange(tokens.shape[0]), self.generation_lengths].set(
            jnp.where(all_frozen, 0.0, logprobs),
        )
        new_generation_lengths = self.generation_lengths + (1 - all_frozen)
        new_dones = jnp.logical_or(
            self.dones,
            new_generation_lengths >= self.max_output_length,
        )
        new_trail_tokens = self.trail_tokens
        if self.stop_tokens is not None:
            assert new_trail_tokens is not None
            new_trail_tokens = jnp.concatenate((new_trail_tokens[:, 1:], tokens[:, None]), axis=1)
            stop_tokens_mask = self.stop_tokens != self.pad_token_id
            new_dones = jnp.logical_or(
                new_dones,
                jnp.any(((new_trail_tokens[:, None, :] == self.stop_tokens[None, :, :]) * stop_tokens_mask).sum(axis=-1) == stop_tokens_mask.sum(axis=-1), axis=-1),
            )
        return self.replace(
            kv_cache=kv_cache,
            tokens=MeshShardingHelper.with_sharding_constraint(new_tokens, PS()),
            logprobs=MeshShardingHelper.with_sharding_constraint(new_logprobs, PS()),
            dones=MeshShardingHelper.with_sharding_constraint(new_dones, PS()),
            next_tokens=MeshShardingHelper.with_sharding_constraint(tokens, PS()),
            generation_lengths=MeshShardingHelper.with_sharding_constraint(new_generation_lengths, PS()),
            trail_tokens=MeshShardingHelper.with_sharding_constraint(new_trail_tokens, PS()),
        )
    
    # def clear_indicies(
    #     self,
    #     indicies: jnp.ndarray, # [bsize]
    #     freeze: jnp.ndarray, # [bsize]
    #     next_tokens: Optional[jnp.ndarray] = None, # [bsize]
    # ):
    #     new_tokens = self.tokens.at[indicies, :].set(self.pad_token_id)
    #     new_logprobs = self.logprobs.at[indicies, :].set(0.0)
    #     new_dones = self.dones.at[indicies].set(False)
    #     new_next_tokens = self.next_tokens.at[indicies].set(self.pad_token_id if next_tokens is None else next_tokens)
    #     new_generation_lengths = self.generation_lengths.at[indicies].set(0)
    #     new_trail_tokens = self.trail_tokens
    #     if self.stop_tokens is not None:
    #         assert new_trail_tokens is not None
    #         new_trail_tokens = new_trail_tokens.at[indicies, :].set(self.pad_token_id)
    #     new_frozen_items = self.frozen_items.at[indicies].set(freeze)
    #     return self.replace(
    #         tokens=MeshShardingHelper.with_sharding_constraint(new_tokens, PS()),
    #         logprobs=MeshShardingHelper.with_sharding_constraint(new_logprobs, PS()),
    #         dones=MeshShardingHelper.with_sharding_constraint(new_dones, PS()),
    #         next_tokens=MeshShardingHelper.with_sharding_constraint(new_next_tokens, PS()),
    #         generation_lengths=MeshShardingHelper.with_sharding_constraint(new_generation_lengths, PS()),
    #         trail_tokens=MeshShardingHelper.with_sharding_constraint(new_trail_tokens, PS()),
    #         frozen_items=MeshShardingHelper.with_sharding_constraint(new_frozen_items, PS()),
    #     )
    def clear_indicies(
        self,
        indicies: jnp.ndarray, # [bsize]
        freeze: jnp.ndarray, # [bsize]
        next_tokens: Optional[jnp.ndarray] = None, # [bsize]
        masked_items: Optional[jnp.ndarray] = None, # [bsize]
    ):
        if masked_items is None:
            masked_items = jnp.full((indicies.shape[0],), True, dtype=jnp.bool_)
        new_tokens = self.tokens.at[indicies].set(jnp.where(masked_items[..., None], self.pad_token_id, self.tokens[indicies]))
        new_logprobs = self.logprobs.at[indicies, :].set(jnp.where(masked_items[..., None], 0.0, self.logprobs[indicies]))
        new_dones = self.dones.at[indicies].set(jnp.where(masked_items, False, self.dones[indicies]))
        new_next_tokens = self.next_tokens.at[indicies].set(jnp.where(masked_items, self.pad_token_id if next_tokens is None else next_tokens, self.next_tokens[indicies]))
        new_generation_lengths = self.generation_lengths.at[indicies].set(jnp.where(masked_items, 0, self.generation_lengths[indicies]))
        new_trail_tokens = self.trail_tokens
        if self.stop_tokens is not None:
            assert new_trail_tokens is not None
            new_trail_tokens = new_trail_tokens.at[indicies].set(jnp.where(masked_items[..., None], self.pad_token_id, new_trail_tokens[indicies]))
        new_frozen_items = self.frozen_items.at[indicies].set(jnp.where(masked_items, freeze, self.frozen_items[indicies]))
        return self.replace(
            tokens=MeshShardingHelper.with_sharding_constraint(new_tokens, PS()),
            logprobs=MeshShardingHelper.with_sharding_constraint(new_logprobs, PS()),
            dones=MeshShardingHelper.with_sharding_constraint(new_dones, PS()),
            next_tokens=MeshShardingHelper.with_sharding_constraint(new_next_tokens, PS()),
            generation_lengths=MeshShardingHelper.with_sharding_constraint(new_generation_lengths, PS()),
            trail_tokens=MeshShardingHelper.with_sharding_constraint(new_trail_tokens, PS()),
            frozen_items=MeshShardingHelper.with_sharding_constraint(new_frozen_items, PS()),
        )

def main(
    load_model: str,
    data_path: str,
    bsize: int,
    prefill_bsize: int,
    max_input_length: int,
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
    physical_axis_splitting: bool=False,
):
    assert bsize % prefill_bsize == 0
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

    mesh = MeshShardingHelper(sharding, ['replica', 'fsdp', 'sequence', 'tensor'], mesh_axis_splitting=physical_axis_splitting)  # Create a 3D mesh with data, fsdp, and model parallelism axes
    # jax.profiler.start_trace("/tmp/tensorboard")
    with mesh.get_context():
        n_replicas = mesh.get_global_mesh().shape['replica']
        assert bsize % n_replicas == 0, f'bsize must be divisible by n_replicas, got {bsize} and {n_replicas}'
        assert prefill_bsize % n_replicas == 0, f'prefill_bsize must be divisible by n_replicas, got {prefill_bsize} and {n_replicas}'
        per_replica_bsize = bsize // n_replicas
        per_replica_prefill_bsize = prefill_bsize // n_replicas
        assert per_replica_bsize > 0, f'per_replica_bsize must be greater than 0, got {per_replica_bsize}'
        assert per_replica_prefill_bsize > 0, f'per_replica_prefill_bsize must be greater than 0, got {per_replica_prefill_bsize}'
        assert per_replica_prefill_bsize <= per_replica_bsize, f'per_replica_prefill_bsize must be <= per_replica_bsize, got {per_replica_prefill_bsize} and {per_replica_bsize}'
        print('mesh:', mesh.mesh)
        print('n_replicas:', n_replicas)
        print('per_replica_bsize:', per_replica_bsize)
        print('per_replica_prefill_bsize:', per_replica_prefill_bsize)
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
        
        prefill_model = FlaxLLaMAForCausalLM(prefill_config, dtype=activation_dtype, _do_init=False, param_dtype=param_dtype, input_shape=(prefill_bsize, max_input_length))
        generate_model = FlaxLLaMAForCausalLM(generate_config, dtype=activation_dtype, _do_init=False, param_dtype=param_dtype, input_shape=(prefill_bsize, max_input_length))
        generate_model.config.attention_kernel = generate_attention_kernel
        generate_model.config.attention_kernel_settings = generate_attention_kernel_config
        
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
        params_shape = jax.eval_shape(lambda: prefill_model.init_weights(jax.random.PRNGKey(0), (prefill_bsize, max_input_length)))
        shard_param_fns, gather_param_fns = mesh.make_shard_and_gather_fns(params_shape, params_sharding_rules)
        intermediate_sharding_rules = config.get_intermediate_sharding_rules()

        @partial(
            mesh.sjit,
            in_shardings=(PS(),),
            out_shardings=params_sharding_rules,
            annotation_shardings=intermediate_sharding_rules,
        )
        def init_fn(rng):
            return prefill_model.init_weights(rng, (prefill_bsize, max_input_length))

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
        kv_cache_shape = jax.eval_shape(lambda: prefill_model.init_cache(bsize, max_input_length+generation_config.max_output_length-1))
        prefill_kv_cache_shape = jax.eval_shape(lambda: prefill_model.init_cache(prefill_bsize, max_input_length))

        kv_cache_sharding_rules = jax.tree_util.tree_map(
            lambda x: PS(("replica", "fsdp"), None, "tensor", None) if len(x.shape) == 4 else PS(),
            kv_cache_shape,
        )
        prefill_kv_cache_sharding_rules = jax.tree_util.tree_map(
            lambda x: PS(None, None, "tensor", None) if len(x.shape) == 4 else PS(),
            prefill_kv_cache_shape,
        )
        # generation_state_sharding_rules = GenerationState(
        #     kv_cache_sharding_rules,
        #     PS(('replica', 'fsdp'), 'sequence'),
        #     PS(('replica', 'fsdp'), 'sequence'),
        #     PS(),
        #     PS(('replica', 'fsdp')),
        #     PS(),
        #     PS(('replica', 'fsdp')),
        #     PS(),
        #     PS(),
        #     PS(),
        #     PS(('replica', 'fsdp')),
        #     PS(),
        #     PS(),
        # )

        generation_state_sharding_rules = GenerationState(
            kv_cache_sharding_rules,
            PS(),
            PS(),
            PS(),
            PS(),
            PS(),
            PS(),
            PS(),
            PS(),
            PS(),
            PS(),
            PS(),
            PS(),
        )

        do_sample = generation_config.temperature > 0.0
        def select_tokens(
            logits: jnp.ndarray, # [bsize, vocab_size]
            prng_key: jnp.ndarray,
            temperature: float,
        ) -> Tuple[jnp.ndarray, jnp.ndarray]:
            logits = logits.astype(jnp.float32)
            logprobs = jax.nn.log_softmax(logits, axis=-1)
            if do_sample:
                temperature_logits = logits / temperature
                selected_tokens = jax.random.categorical(prng_key, temperature_logits, axis=-1)
            else:
                selected_tokens = jnp.argmax(logits, axis=-1)
            selected_logprobs = logprobs[jnp.arange(logits.shape[0]), selected_tokens]
            return selected_tokens, selected_logprobs
        
        @partial(
            mesh.sjit,
            out_shardings=generation_state_sharding_rules,
        )
        def init_generation_state():
            kv_cache = jax.tree_util.tree_map(
                lambda x: MeshShardingHelper.with_sharding_constraint(jnp.zeros(x.shape, dtype=x.dtype), PS(("replica", "fsdp"), None, "tensor", None)) if len(x.shape) == 4 else MeshShardingHelper.with_sharding_constraint(jnp.zeros(x.shape, dtype=x.dtype), PS()),
                kv_cache_shape,
            )
            return GenerationState.init(
                bsize,
                kv_cache,
                generation_config,
            )
        
        def insert_prefill_kv(
            generation_state: GenerationState,
            kv_cache: PyTree,
            freeze: jnp.ndarray, # [bsize]
            prefix_lengths: jnp.ndarray, # [bsize]
            map_indicies: Optional[jnp.ndarray] = None, # [bsize]
            next_tokens: Optional[jnp.ndarray] = None, # [bsize]
        ):
            if map_indicies is None:
                map_indicies = jnp.arange(freeze.shape[0])
            if map_indicies.shape[0] == 1:
                kv_cache = get_single_index_scatter_fn(mesh.get_global_mesh(), prefill_kv_cache_sharding_rules, kv_cache_sharding_rules)(kv_cache, generation_state.kv_cache, map_indicies[0])
            else:
                kv_cache = get_index_scatter_fn(mesh.get_global_mesh(), prefill_kv_cache_sharding_rules, kv_cache_sharding_rules)(kv_cache, generation_state.kv_cache, map_indicies)
            return generation_state.replace( 
                kv_cache=MeshShardingHelper.with_sharding_constraint(kv_cache, kv_cache_sharding_rules),
                prefix_lengths=MeshShardingHelper.with_sharding_constraint(generation_state.prefix_lengths.at[map_indicies].set(prefix_lengths), PS()),
            ).clear_indicies(
                map_indicies,
                freeze,
                next_tokens,
            )
        
        @partial(profile_fn, name='prefill')
        @partial(
            mesh.sjit,
            in_shardings=(params_sharding_rules, PS(), PS(), PS(), PS(), PS(), generation_state_sharding_rules),
            out_shardings=generation_state_sharding_rules,
            args_sharding_constraint=(
                params_sharding_rules,
                PS(('replica', 'fsdp'), 'sequence'),
                PS(('replica', 'fsdp'), 'sequence'),
                PS(('replica', 'fsdp'), 'sequence'),
                None,
                None,
                generation_state_sharding_rules,
            ),
            donate_argnums=(6,),
            annotation_shardings=intermediate_sharding_rules,
        )
        def prefill(
            params: PyTree,
            input_ids: jnp.ndarray,
            attention_mask: jnp.ndarray,
            position_ids: jnp.ndarray,
            map_indicies: jnp.ndarray,
            freeze: jnp.ndarray,
            generation_state: GenerationState,
        ) -> GenerationState:
            prefill_kv_cache = jax.tree_util.tree_map(
                lambda x: MeshShardingHelper.with_sharding_constraint(jnp.zeros(x.shape, dtype=x.dtype), PS(("replica", "fsdp"), None, "tensor", None)) if len(x.shape) == 4 else MeshShardingHelper.with_sharding_constraint(jnp.zeros(x.shape, dtype=x.dtype), PS()),
                prefill_kv_cache_shape,
            )
            model_output = prefill_model(
                input_ids,
                attention_mask,
                position_ids,
                params=params,
                train=False,
                past_key_values=prefill_kv_cache,
            )
            prefill_kv_cache = model_output.past_key_values
            prefix_lengths = attention_mask.sum(axis=-1)
            masked_items = prefix_lengths >= 1
            kv_cache = get_index_scatter_fn_v2(mesh.get_global_mesh(), kv_cache_sharding_rules)(prefill_kv_cache, generation_state.kv_cache, map_indicies % per_replica_bsize, masked_items)
            return generation_state.replace(
                kv_cache=MeshShardingHelper.with_sharding_constraint(kv_cache, kv_cache_sharding_rules),
                prefix_lengths=MeshShardingHelper.with_sharding_constraint(generation_state.prefix_lengths.at[map_indicies].set(jnp.where(masked_items, prefix_lengths, generation_state.prefix_lengths[map_indicies])), PS()),
            ).clear_indicies(
                MeshShardingHelper.with_sharding_constraint(map_indicies, PS()),
                MeshShardingHelper.with_sharding_constraint(jnp.where(masked_items, freeze, generation_state.frozen_items[map_indicies]), PS()),
                MeshShardingHelper.with_sharding_constraint(jnp.where(masked_items, input_ids[jnp.arange(input_ids.shape[0]), prefix_lengths-1], generation_state.next_tokens[map_indicies]), PS()),
                MeshShardingHelper.with_sharding_constraint(masked_items, PS()),
            )
            # return insert_prefill_kv(
            #     generation_state,
            #     MeshShardingHelper.with_sharding_constraint(prefill_kv_cache, prefill_kv_cache_sharding_rules),
            #     freeze,
            #     prefix_lengths,
            #     map_indicies,
            #     input_ids[jnp.arange(input_ids.shape[0]), prefix_lengths-1],
            # )
        
        @partial(profile_fn, name='generate_step')
        @partial(
            mesh.sjit,
            in_shardings=(
                params_sharding_rules,
                generation_state_sharding_rules,
                PS(),
            ),
            out_shardings=generation_state_sharding_rules,
            args_sharding_constraint=(
                params_sharding_rules,
                generation_state_sharding_rules,
                None,
            ),
            donate_argnums=(1,),
            annotation_shardings=intermediate_sharding_rules,
        )
        def generate_step(
            params: PyTree,
            generation_state: GenerationState,
            prng_key: jnp.ndarray,
        ) -> GenerationState:
            position_ids = generation_state.prefix_lengths+generation_state.generation_lengths-1
            model_output = generate_model(
                input_ids=generation_state.next_tokens[..., None],
                attention_mask=None,
                position_ids=position_ids[..., None],
                params=params,
                train=False,
                past_key_values=generation_state.kv_cache,
            )
            logits = model_output.logits
            kv_cache = model_output.past_key_values
            selected_tokens, selected_logprobs = select_tokens(
                logits[:, -1, :],
                prng_key,
                generation_state.temperature,
            )
            selected_tokens = MeshShardingHelper.with_sharding_constraint(selected_tokens, PS())
            selected_logprobs = MeshShardingHelper.with_sharding_constraint(selected_logprobs, PS())
            kv_cache = MeshShardingHelper.with_sharding_constraint(kv_cache, kv_cache_sharding_rules)
            return generation_state.insert_tokens(
                kv_cache,
                selected_tokens,
                selected_logprobs,
            )
        
        @partial(profile_fn, name='extract_dones')
        @partial(
            mesh.sjit,
            in_shardings=(generation_state_sharding_rules,),
            out_shardings=PS(),
            args_sharding_constraint=(generation_state_sharding_rules,),
        )
        def extract_dones(
            generation_state: GenerationState,
        ) -> Tuple[bool, Dict[str, jnp.ndarray]]:
            argmax_idx = jnp.argmax(generation_state.dones)
            return generation_state.dones[argmax_idx], {
                'tokens': generation_state.tokens[argmax_idx],
                'logprobs': generation_state.logprobs[argmax_idx],
                'generation_length': generation_state.generation_lengths[argmax_idx],
                'idx': argmax_idx,
            }
        
        @partial(profile_fn, name='all_finished')
        @partial(
            mesh.sjit,
            in_shardings=(generation_state_sharding_rules,),
            out_shardings=PS(),
            args_sharding_constraint=(generation_state_sharding_rules,),
        )
        def all_finished(
            generation_state: GenerationState,
        ) -> bool:
            return jnp.all(generation_state.frozen_items)

        @partial(profile_fn, name='clear_indicies')
        @partial(
            mesh.sjit,
            in_shardings=(generation_state_sharding_rules, PS(), PS(), PS()),
            out_shardings=generation_state_sharding_rules,
            args_sharding_constraint=(generation_state_sharding_rules, None, None, None),
            donate_argnums=(0,),
        )
        def clear_indicies(
            generation_state: GenerationState,
            indicies: jnp.ndarray,
            freeze: jnp.ndarray,
            next_tokens: Optional[jnp.ndarray] = None,
        ) -> GenerationState:
            return generation_state.clear_indicies(indicies, freeze, next_tokens)
        
        # @partial(
        #     mesh.sjit,
        #     in_shardings=(generation_state_sharding_rules, PS()),
        #     out_shardings=prefill_kv_cache_sharding_rules,
        #     args_sharding_constraint=(generation_state_sharding_rules, None),
        # )
        # def copy_index_all(
        #     generation_state: GenerationState,
        #     from_idx: jnp.ndarray,
        # ) -> PyTree:
        #     return MeshShardingHelper.with_sharding_constraint(jax.tree_util.tree_map(
        #         lambda x: x[from_idx, :, :, :][None] if len(x.shape) == 4 else x,
        #         generation_state.kv_cache,
        #     ), prefill_kv_cache_sharding_rules)
        
        # @partial(
        #     mesh.sjit,
        #     in_shardings=(generation_state_sharding_rules, PS()),
        #     out_shardings=prefill_kv_cache_sharding_rules,
        #     args_sharding_constraint=(generation_state_sharding_rules, None),
        # )
        # def copy_index_all(
        #     generation_state: GenerationState,
        #     from_idx: jnp.ndarray,
        # ) -> PyTree:
        #     mask = (jnp.arange(generation_state.next_tokens.shape[0]) == from_idx)[..., None, None, None]
        #     return MeshShardingHelper.with_sharding_constraint(jax.tree_util.tree_map(
        #         lambda x: (x * mask).sum(axis=0)[None] if len(x.shape) == 4 else x,
        #         generation_state.kv_cache,
        #     ), prefill_kv_cache_sharding_rules)

        @partial(profile_fn, name='copy_index_all')
        @partial(
            mesh.sjit,
            in_shardings=(generation_state_sharding_rules, PS()),
            out_shardings=prefill_kv_cache_sharding_rules,
            args_sharding_constraint=(generation_state_sharding_rules, None),
        )
        def copy_index_all(
            generation_state: GenerationState,
            from_idx: jnp.ndarray,
        ) -> PyTree:
            return get_index_gather_fn(mesh.get_global_mesh(), kv_cache_sharding_rules, prefill_kv_cache_sharding_rules, max_input_length)(generation_state.kv_cache, from_idx)
        
        @partial(profile_fn, name='copy_index_to')
        @partial(
            mesh.sjit,
            in_shardings=(generation_state_sharding_rules, prefill_kv_cache_sharding_rules, PS(), PS(), PS()),
            out_shardings=generation_state_sharding_rules,
            args_sharding_constraint=(generation_state_sharding_rules, prefill_kv_cache_sharding_rules, None, None, None),
            donate_argnums=(0,),
        )
        def copy_index_to(
            generation_state: GenerationState,
            kv_cache: PyTree,
            from_idx: jnp.ndarray,
            to_idx: jnp.ndarray,
            initial_token: jnp.ndarray,
        ) -> GenerationState:
            return insert_prefill_kv(
                generation_state,
                MeshShardingHelper.with_sharding_constraint(kv_cache, prefill_kv_cache_sharding_rules),
                jnp.asarray([False], dtype=jnp.bool_),
                MeshShardingHelper.with_sharding_constraint(jnp.asarray([generation_state.prefix_lengths[from_idx]], dtype=jnp.int32), PS()),
                jnp.asarray([to_idx], dtype=jnp.int32),
                jnp.asarray([initial_token], dtype=jnp.int32),
            )
        
        @partial(profile_fn, name='copy_index_to_v2')
        @partial(
            mesh.sjit,
            in_shardings=(generation_state_sharding_rules, PS(), PS(), PS(), PS(), PS()),
            out_shardings=generation_state_sharding_rules,
            args_sharding_constraint=(generation_state_sharding_rules, PS(('replica', 'fsdp')), PS(('replica', 'fsdp')), None, None, None),
            donate_argnums=(0,),
        )
        def copy_index_to_v2(
            generation_state: GenerationState,
            from_idx: jnp.ndarray,
            to_idx: jnp.ndarray,
            initial_token: jnp.ndarray,
            freeze: jnp.ndarray,
            masked_items: Optional[jnp.ndarray] = None,
        ) -> GenerationState:
            if masked_items is None:
                masked_items = jnp.full((from_idx.shape[0],), True, dtype=jnp.bool_)
            kv_cache = get_single_index_scatter_fn_v2(mesh.get_global_mesh(), kv_cache_sharding_rules)(
                generation_state.kv_cache,
                MeshShardingHelper.with_sharding_constraint(from_idx % per_replica_bsize, PS(('replica', 'fsdp'))),
                MeshShardingHelper.with_sharding_constraint(to_idx % per_replica_bsize, PS(('replica', 'fsdp'))),
            )
            return generation_state.replace(
                kv_cache=MeshShardingHelper.with_sharding_constraint(kv_cache, kv_cache_sharding_rules),
                prefix_lengths=MeshShardingHelper.with_sharding_constraint(generation_state.prefix_lengths.at[to_idx].set(jnp.where(masked_items, generation_state.prefix_lengths[from_idx], generation_state.prefix_lengths[to_idx])), PS()),
            ).clear_indicies(
                MeshShardingHelper.with_sharding_constraint(to_idx, PS()),
                MeshShardingHelper.with_sharding_constraint(freeze, PS()),
                MeshShardingHelper.with_sharding_constraint(initial_token, PS()),
                MeshShardingHelper.with_sharding_constraint(masked_items, PS()),
            )
        
        # @partial(profile_fn, name='copy_index')
        # @partial(
        #     mesh.sjit,
        #     in_shardings=(generation_state_sharding_rules, PS(), PS(), PS()),
        #     out_shardings=generation_state_sharding_rules,
        #     args_sharding_constraint=(generation_state_sharding_rules, None, None, None),
        #     donate_argnums=(0,),
        # )
        # def copy_index(
        #     generation_state: GenerationState,
        #     from_idx: jnp.ndarray,
        #     to_idx: jnp.ndarray,
        #     initial_token: jnp.ndarray,
        # ) -> GenerationState:
        #     kv_cache = get_index_gather_fn(mesh.get_global_mesh(), kv_cache_sharding_rules, prefill_kv_cache_sharding_rules, max_input_length)(generation_state.kv_cache, from_idx)
        #     return insert_prefill_kv(
        #         generation_state,
        #         MeshShardingHelper.with_sharding_constraint(kv_cache, prefill_kv_cache_sharding_rules),
        #         jnp.asarray([False], dtype=jnp.bool_),
        #         MeshShardingHelper.with_sharding_constraint(jnp.asarray([generation_state.prefix_lengths[from_idx]], dtype=jnp.int32), PS()),
        #         jnp.asarray([to_idx], dtype=jnp.int32),
        #         jnp.asarray([initial_token], dtype=jnp.int32),
        #     )
        
        @partial(profile_fn, name='copy_index')
        def copy_index(
            generation_state: GenerationState,
            from_idx: jnp.ndarray,
            to_idx: jnp.ndarray,
            initial_token: jnp.ndarray,
        ) -> GenerationState:
            kv_cache = copy_index_all(generation_state, from_idx)
            return copy_index_to(
                generation_state,
                kv_cache,
                from_idx,
                to_idx,
                initial_token,
            )
        
        @partial(profile_fn, name='copy_index')
        def copy_index_v2(
            generation_state: GenerationState,
            from_idx: jnp.ndarray,
            to_idx: jnp.ndarray,
            initial_token: jnp.ndarray,
            freeze: jnp.ndarray,
            masked_items: Optional[jnp.ndarray] = None,
        ) -> GenerationState:
            return copy_index_to_v2(
                generation_state,
                from_idx,
                to_idx,
                initial_token,
                freeze,
                masked_items,
            )

        def sampling_loop(
            params: PyTree,
            batch_iterable: Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray, str]],
            prng_key: jnp.ndarray,
            n_generations: Optional[int] = None,
        ) -> Generator[Dict[str, jnp.ndarray], None, None]:
            batch_iterator = iter(batch_iterable)
            generation_state = init_generation_state()
            is_done = False
            to_prefill = [i for i in range(bsize)]
            unique_prompts_state = dict()
            idx_to_item_id = dict()

            @partial(profile_fn, name='build_prefill_batch')
            def build_prefill_batch():
                nonlocal is_done
                nonlocal to_prefill
                nonlocal unique_prompts_state
                nonlocal idx_to_item_id

                batch_input_ids, batch_attention_mask, batch_position_ids = [], [], []
                idxs, freeze = [], []
                sorted_to_prefill = sorted(to_prefill, reverse=True)
                unused_idxs = np.arange(bsize).reshape(n_replicas, per_replica_bsize).tolist()
                for prefill_idx in range(prefill_bsize):
                    if len(sorted_to_prefill) == 0:
                        break
                    new_idx = sorted_to_prefill.pop()
                    while new_idx // per_replica_bsize < prefill_idx // per_replica_prefill_bsize:
                        if len(sorted_to_prefill) == 0:
                            new_idx = None
                            break
                        new_idx = sorted_to_prefill.pop()
                    if new_idx is None:
                        break
                    if new_idx // per_replica_bsize > prefill_idx // per_replica_prefill_bsize:
                        batch_input_ids.append(np.full((1, max_input_length), tokenizer.pad_token_id, dtype=jnp.int32))
                        batch_attention_mask.append(np.zeros((1, max_input_length), dtype=jnp.int32))
                        batch_position_ids.append(np.zeros((1, max_input_length), dtype=jnp.int32))
                        idxs.append(unused_idxs[prefill_idx // per_replica_prefill_bsize].pop())
                        freeze.append(True)
                        sorted_to_prefill.append(new_idx)
                        continue
                    assert new_idx // per_replica_bsize == prefill_idx // per_replica_prefill_bsize
                    try:
                        curr_input_ids, curr_attention_mask, curr_position_ids, item_id = next(batch_iterator)
                    except StopIteration:
                        is_done = True
                        break
                    batch_input_ids.append(curr_input_ids)
                    batch_attention_mask.append(curr_attention_mask)
                    batch_position_ids.append(curr_position_ids)
                    idxs.append(new_idx)
                    freeze.append(False)
                    if n_generations is not None and n_generations > 1:
                        unique_prompts_state[item_id] = {
                            'generation_counts': 1,
                            'last_prefill_token': curr_input_ids[0][curr_attention_mask[0].sum()-1],
                            'source_idx': new_idx,
                        }
                    idx_to_item_id[new_idx] = item_id
                    unused_idxs[prefill_idx // per_replica_prefill_bsize].remove(new_idx)
                    to_prefill.remove(new_idx)
                if len(batch_input_ids) < prefill_bsize:
                    for prefill_idx in range(len(batch_input_ids), prefill_bsize):
                        batch_input_ids.append(np.full((1, max_input_length), tokenizer.pad_token_id, dtype=jnp.int32))
                        batch_attention_mask.append(np.zeros((1, max_input_length), dtype=jnp.int32))
                        batch_position_ids.append(np.zeros((1, max_input_length), dtype=jnp.int32))
                        idxs.append(unused_idxs[prefill_idx // per_replica_prefill_bsize].pop())
                        freeze.append(True)
                batch_input_ids = np.concatenate(batch_input_ids, axis=0)
                batch_attention_mask = np.concatenate(batch_attention_mask, axis=0)
                batch_position_ids = np.concatenate(batch_position_ids, axis=0)
                idxs = np.asarray(idxs, dtype=jnp.int32)
                freeze = np.asarray(freeze, dtype=jnp.bool_)
                assert len(batch_input_ids) == prefill_bsize
                assert len(batch_attention_mask) == prefill_bsize
                assert len(batch_position_ids) == prefill_bsize
                assert len(idxs) == prefill_bsize
                assert len(freeze) == prefill_bsize
                return batch_input_ids, batch_attention_mask, batch_position_ids, idxs, freeze
            
            @partial(profile_fn, name='make_copies_from_prefill')
            def make_copies_from_prefill():
                nonlocal generation_state
                nonlocal unique_prompts_state
                nonlocal to_prefill
                nonlocal idx_to_item_id

                sorted_unique_prompts_state = sorted(unique_prompts_state.items(), key=lambda x: x[1]['generation_counts'])
                for item_id, state in sorted_unique_prompts_state:
                    to_prefill_on_device = [idx for idx in to_prefill if idx // per_replica_bsize == state['source_idx'] // per_replica_bsize]
                    while len(to_prefill_on_device) > 0 and state['generation_counts'] < n_generations:
                        to_idx = to_prefill_on_device.pop()
                        to_idx_list = [replica_idx * per_replica_bsize for replica_idx in range(n_replicas)]
                        to_idx_list[to_idx // per_replica_bsize] = to_idx
                        from_idx_list = [replica_idx * per_replica_bsize for replica_idx in range(n_replicas)]
                        from_idx_list[state['source_idx'] // per_replica_bsize] = state['source_idx']
                        mask_list = [False]*n_replicas
                        mask_list[to_idx // per_replica_bsize] = True
                        generation_state = copy_index_v2(
                            generation_state,
                            jnp.asarray(from_idx_list, dtype=jnp.int32),
                            jnp.asarray(to_idx_list, dtype=jnp.int32),
                            jnp.asarray([state['last_prefill_token']]*n_replicas, dtype=jnp.int32),
                            jnp.asarray([False]*n_replicas, dtype=jnp.bool_),
                            jnp.asarray(mask_list, dtype=jnp.bool_),
                        )
                        state['generation_counts'] += 1
                        idx_to_item_id[to_idx] = item_id
                        to_prefill.remove(to_idx)
                    # while len(to_prefill) > 0 and state['generation_counts'] < n_generations:
                    #     to_idx = to_prefill.pop()
                    #     generation_state = copy_index(
                    #         generation_state,
                    #         jnp.asarray(state['source_idx'], dtype=jnp.int32),
                    #         jnp.asarray(to_idx, dtype=jnp.int32),
                    #         jnp.asarray(state['last_prefill_token'], dtype=jnp.int32),
                    #     )
                    #     state['generation_counts'] += 1
                    #     idx_to_item_id[to_idx] = item_id
                    if state['generation_counts'] == n_generations:
                        unique_prompts_state.pop(item_id)
                    if len(to_prefill) == 0:
                        break
            
            @partial(profile_fn, name='clean_out_last_indicies')
            def clean_out_last_indicies():
                nonlocal is_done
                nonlocal to_prefill
                nonlocal generation_state

                while is_done and len(to_prefill) > 0:
                    generation_state = clear_indicies(
                        generation_state,
                        jnp.asarray([to_prefill.pop()], dtype=jnp.int32),
                        jnp.asarray([True], dtype=jnp.bool_),
                        None,
                    )
            
            @partial(profile_fn, name='add_to_prefill_queue')
            def add_to_prefill_queue(idx):
                nonlocal to_prefill
                nonlocal generation_state

                to_prefill.append(idx)
                generation_state = clear_indicies(
                    generation_state,
                    jnp.asarray([idx], dtype=jnp.int32),
                    jnp.asarray([True], dtype=jnp.bool_),
                    None,
                )
            
            @partial(profile_fn, name='add_new_idx_to_copy_from')
            def add_new_idx_to_copy_from(idx):
                nonlocal generation_state
                nonlocal unique_prompts_state
                nonlocal idx_to_item_id

                min_id, min_state = min(filter(lambda x: x[1]['source_idx'] // per_replica_bsize == idx // per_replica_bsize, unique_prompts_state.items()), key=lambda x: x[1]['generation_counts'])
                from_idx_list = [replica_idx * per_replica_bsize for replica_idx in range(n_replicas)]
                from_idx_list[min_state['source_idx'] // per_replica_bsize] = min_state['source_idx']
                to_idx_list = [replica_idx * per_replica_bsize for replica_idx in range(n_replicas)]
                to_idx_list[idx // per_replica_bsize] = idx
                mask_list = [False]*n_replicas
                mask_list[idx // per_replica_bsize] = True
                generation_state = copy_index_v2(
                    generation_state,
                    jnp.asarray(from_idx_list, dtype=jnp.int32),
                    jnp.asarray(to_idx_list, dtype=jnp.int32),
                    jnp.asarray([min_state['last_prefill_token']]*n_replicas, dtype=jnp.int32),
                    jnp.asarray([False]*n_replicas, dtype=jnp.bool_),
                    jnp.asarray(mask_list, dtype=jnp.bool_),
                )
                # min_id, min_state = min(unique_prompts_state.items(), key=lambda x: x[1]['generation_counts'])
                # generation_state = copy_index(
                #     generation_state,
                #     jnp.asarray(min_state['source_idx'], dtype=jnp.int32),
                #     jnp.asarray(idx, dtype=jnp.int32),
                #     jnp.asarray(min_state['last_prefill_token'], dtype=jnp.int32),
                # )
                idx_to_item_id[idx] = min_id
                unique_prompts_state[min_id]['generation_counts'] += 1
                if unique_prompts_state[min_id]['generation_counts'] == n_generations:
                    unique_prompts_state.pop(min_id)
            
            @partial(profile_fn, name='reset_and_re_generate')
            def reset_and_re_generate(idx, item_id):
                nonlocal generation_state
                nonlocal unique_prompts_state

                generation_state = clear_indicies(
                    generation_state,
                    jnp.asarray([idx], dtype=jnp.int32),
                    jnp.asarray([False], dtype=jnp.bool_),
                    jnp.asarray([unique_prompts_state[item_id]['last_prefill_token']], dtype=jnp.int32),
                )
                unique_prompts_state[item_id]['generation_counts'] += 1
                if unique_prompts_state[item_id]['generation_counts'] == n_generations:
                    unique_prompts_state.pop(item_id)

            @partial(profile_fn, name='done_step')
            def done_step():
                nonlocal has_done
                nonlocal generation_state
                nonlocal unique_prompts_state
                nonlocal idx_to_item_id
                nonlocal to_prefill
                nonlocal is_done

                has_done, done_info = extract_dones(generation_state)
                if has_done:
                    idx = int(done_info.pop('idx'))
                    item_id = idx_to_item_id[idx]
                    done_info['item_id'] = item_id
                    yield done_info
                    if item_id not in unique_prompts_state:
                        on_device_unique_prompts_state = list(filter(lambda x: x[1]['source_idx'] // per_replica_bsize == idx // per_replica_bsize, unique_prompts_state.items()))
                        if len(on_device_unique_prompts_state) == 0: # add to prefill queue
                            add_to_prefill_queue(idx)
                        else: # find new index to copy from
                            add_new_idx_to_copy_from(idx)
                    else: # reset and re-generate
                        reset_and_re_generate(idx, item_id)
            
            @partial(profile_fn, name='can_prefill')
            def can_prefill():
                nonlocal to_prefill
                replica_counts = [0 for _ in range(n_replicas)]
                for idx in to_prefill:
                    replica_counts[idx // per_replica_bsize] += 1
                return any([count >= per_replica_prefill_bsize for count in replica_counts])

            # @partial(profile_fn, name='can_prefill')
            # def can_prefill():
            #     nonlocal to_prefill
            #     return len(to_prefill) >= prefill_bsize
            
            while not is_done:
                while (not is_done) and can_prefill():
                    batch_input_ids, batch_attention_mask, batch_position_ids, idxs, freeze = build_prefill_batch()
                    generation_state = prefill(
                        params,
                        batch_input_ids,
                        batch_attention_mask,
                        batch_position_ids,
                        jnp.asarray(idxs, dtype=jnp.int32),
                        jnp.asarray(freeze, dtype=jnp.bool_),
                        generation_state,
                    )
                    make_copies_from_prefill()
                clean_out_last_indicies()
                
                while True:
                    has_done = True
                    while has_done:
                        for item in done_step():
                            yield item
                    if (can_prefill() and (not is_done)) or all_finished(generation_state):
                        break
                    prng_key, new_key = jax.random.split(prng_key)
                    generation_state = generate_step(
                        params,
                        generation_state,
                        new_key,
                    )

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
                examples = json.load(f)
        print('data loaded.')

        if n_batches is None:
            n_batches = (len(examples)+bsize-1) // bsize
        else:
            n_batches = min(n_batches, (len(examples)+bsize-1) // bsize)
        
        def create_batch_iterable(examples: List[Dict[str, Any]]) -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
            for i, example in enumerate(examples):
                prompt = example['prompt']
                processed_example = process_data_item(
                    tokenizer=tokenizer,
                    prompt=prompt,
                    max_input_length=max_input_length,
                )
                yield processed_example['input_ids'], processed_example['attention_mask'], processed_example['position_ids'], f'{i}'

        def postproc_result(result: Dict[str, Any]) -> Dict[str, Any]:
            generation_length = int(result['generation_length'])
            return {
                'tokens': result['tokens'][:generation_length].tolist(),
                'logprobs': result['logprobs'][:generation_length].tolist(),
                'item_id': result['item_id'],
            }
        
        print('running generation ...')
        all_results = []
        sampling_iter = sampling_loop(
            params,
            create_batch_iterable(examples),
            jax.random.PRNGKey(0),
            n_generations,
        )
        
        for i, result in tqdm(enumerate(sampling_iter), total=len(examples)*n_generations):
            all_results.append(result)
            if (i+1) % 100 == 0:
                print_profileing_stats()
        all_results = list(map(postproc_result, tqdm(all_results, total=len(all_results))))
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
    # jax.profiler.stop_trace()

if __name__ == "__main__":
    tyro.cli(main)
