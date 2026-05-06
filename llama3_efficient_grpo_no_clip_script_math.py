from typing import Optional, List, Dict, Any, Union, NamedTuple, Tuple, Iterator, Iterable, Generator, Callable
import json
from functools import partial
import os
import tempfile
import copy
from collections import defaultdict
import time
import re
import collections
import itertools
from collections import Counter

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
from optax import softmax_cross_entropy_with_integer_labels
from flax.training.train_state import TrainState
import optax
import pickle as pkl
import random

from llama_train.utils import (
    load_checkpoint, open_with_bucket,
    get_float_dtype_by_name, jax_distributed_initalize,
    jax_distributed_barrier, float_to_dtype,
    get_weight_decay_mask, global_norm, WandbLogger,
    delete_with_bucket, save_checkpoint,
)
from llama_train.llama3 import (
    LLaMAConfig, FlaxLLaMAForCausalLM,
    download_openllama_easylm, LLAMA_STANDARD_CONFIGS,
)
from llama3_even_faster_inference_clean_script import (
    build_sampler, GenerationConfig, batch_inference
)
from grade.grader import grade_answer
from llama_train.optimizer import load_adamw_optimizer, load_palm_optimizer

def load_attention_kernel_config(config: str, settings: List[str]) -> Tuple[str, Dict[str, Any]]:
    for setting in settings:
        if config.startswith(setting+':'):
            return setting, json.loads(config[len(setting+':'):])
    raise ValueError(f'Unknown attention kernel config: {config}')

def examples_iterable(examples, rng, bsize, shuffle=True, loop=True):
    while True:
        with jax.default_device(jax.devices('cpu')[0]):
            idxs = []
            for _ in range((bsize + (len(examples) - 1)) // len(examples)):
                if shuffle:
                    rng, subrng = jax.random.split(rng)
                    curr_idxs = jax.random.permutation(subrng, np.arange(len(examples)))
                    idxs.extend(curr_idxs.tolist())
                else:
                    curr_idxs = np.arange(len(examples))
                    idxs.extend(curr_idxs.tolist())
            idxs = np.asarray(idxs)
        for batch_idx in range(len(idxs) // bsize):
            batch_idxs = idxs[batch_idx*bsize:(batch_idx+1)*bsize]
            batch_examples = [examples[idx] for idx in batch_idxs]
            yield batch_examples
        if not loop:
            break

def majority_vote(grades, preds):
    ans_is_correct = {ans: grade for ans, grade in zip(preds, grades)}
    counts = Counter([pred for pred in preds if pred != ''])
    if len(counts) == 0:
        return False
    return ans_is_correct[counts.most_common(1)[0][0]]

def checkpointer(
    path: str,
    train_state: Any,
    config: Any,
    gather_fns: Any,
    metadata: Any=None,
    save_optimizer_state: bool=False,
    save_float_dtype: str='bf16',
    active=True,
):
    if not path.startswith('gcs://'):
        os.makedirs(path, exist_ok=True)
    if save_optimizer_state:
        checkpoint_state = train_state
        if not active:
            checkpoint_path = '/dev/null'
        else:
            checkpoint_path = os.path.join(path, 'train_state.msgpack')
        checkpoint_gather_fns = gather_fns
    else:
        checkpoint_state = train_state.params
        if not active:
            checkpoint_path = '/dev/null'
        else:
            checkpoint_path = os.path.join(path, 'params.msgpack')
        checkpoint_gather_fns = gather_fns.params
    metadata_path = os.path.join(path, 'metadata.pkl')
    config_path = os.path.join(path, 'config.json')
    
    save_checkpoint(
        checkpoint_state,
        checkpoint_path,
        gather_fns=checkpoint_gather_fns,
        float_dtype=save_float_dtype,
    )
    if active:
        with open_with_bucket(metadata_path, 'wb') as f:
            pkl.dump(metadata, f)
        with open_with_bucket(config_path, 'w') as f:
            json.dump(config, f)

# def validate_format(input_text):
#     """
#     Validates if input text follows the required format with <think> and <answer> tags.
#     Returns a dictionary with validation status and extracted answer.
#     """
#     # Regex to match the entire expected pattern
#     # - Looks for <think> tag followed by content, then </think> tag
#     # - Followed by <answer> tag, content, and </answer> tag
#     regex = r'<think>([\s\S]*?)</think>\s*<answer>([\s\S]*?)</answer>'
    
#     # Search for the pattern in the input
#     match = re.search(regex, input_text)
    
#     if match:
#         # If we have a match, extract the thinking and answer content
#         think_content = match.group(1).strip()
#         answer_content = match.group(2).strip()
        
#         return {
#             "is_valid": True,
#             "answer": answer_content,
#             "thinking": think_content
#         }
#     else:
#         # If no match, format is invalid
#         return {
#             "is_valid": False,
#             "answer": None,
#             "thinking": None
#         }

def validate_format(input_text):
    """
    Validates if input text follows the required format with <answer> tag.
    Returns a dictionary with validation status and extracted answer.
    """
    # Regex to match the entire expected pattern
    # - Looks for <answer> tag, content, and </answer> tag
    regex = r'<answer>([\s\S]*?)</answer>'
    
    # Search for the pattern in the input
    match = re.search(regex, input_text)
    
    if match:
        # If we have a match, extract the answer content
        answer_content = match.group(1).strip()
        
        return {
            "is_valid": True,
            "answer": answer_content,
        }
    else:
        # If no match, format is invalid
        return {
            "is_valid": False,
            "answer": None,
        }

def main(
    load_model: str,
    train_data_path: str,
    eval_data_path: str,
    output_dir: Optional[str],
    sharding: str,
    num_train_steps: int,
    max_input_length: int,
    max_output_length: int,
    train_bsize: int,
    decode_bsize: int,
    prefill_bsize: int,
    reference_logprobs_bsize: int,
    n_prompts_per_step: int,
    log_freq: int,
    num_eval_examples: int,
    save_model_freq: int,
    wandb_project: str,
    inference_param_dtype: str='bf16',
    inference_activation_dtype: str='bf16',
    training_param_dtype: str='fp32',
    training_activation_dtype: str='fp32',
    optim_config: str='adamw:{}',
    logger_config: str='{}',
    checkpointer_config: str='{}',
    generation_config: str='{}',
    test_generation_config: str='{}',
    model_config_override: str='{}',
    tokenizer_override: str='{}',
    train_attention_kernel_config: str='splash:{}',
    prefill_attention_kernel_config: str='splash:{}',
    generate_attention_kernel_config: str='paged:{}',
    jax_distributed_initalize_config:str='{}',
    save_initial_checkpoint: bool=False,
    log_initial_step: bool=True,
    max_checkpoints: Optional[int]=None,
    physical_axis_splitting: bool=False,
    pad_token_id: int=128002,
    kl_coef: float=0.0,
):
    assert decode_bsize % prefill_bsize == 0
    args_dict = dict(locals())
    print(args_dict)
    sharding: List[int] = list(map(lambda x: int(x.strip()), sharding.split(',')))

    inference_param_dtype = get_float_dtype_by_name(inference_param_dtype)
    inference_activation_dtype = get_float_dtype_by_name(inference_activation_dtype)
    training_param_dtype = get_float_dtype_by_name(training_param_dtype)
    training_activation_dtype = get_float_dtype_by_name(training_activation_dtype)

    logger_config: Dict[str, Any] = json.loads(logger_config)
    checkpointer_config: Dict[str, Any] = json.loads(checkpointer_config)
    generation_config: Dict[str, Any] = json.loads(generation_config)
    test_generation_config: Dict[str, Any] = json.loads(test_generation_config)
    model_config_override: Dict[str, Any] = json.loads(model_config_override)
    tokenizer_override: Dict[str, Any] = json.loads(tokenizer_override)
    jax_distributed_initalize_config: Dict[str, Any] = json.loads(jax_distributed_initalize_config)

    jax_distributed_initalize(**jax_distributed_initalize_config)
    jax_distributed_barrier()

    if optim_config.startswith('adamw:'):
        optim_config = json.loads(optim_config[len('adamw:'):])
        optim_config['weight_decay_mask'] = get_weight_decay_mask(optim_config.pop('weight_decay_exclusions', tuple()))
        grad_accum_steps = optim_config.pop('grad_accum_steps', 1)
        optimizer, optimizer_info = load_adamw_optimizer(**optim_config)
    elif optim_config.startswith('palm:'):
        optim_config = json.loads(optim_config[len('palm:'):])
        optim_config['weight_decay_mask'] = get_weight_decay_mask(optim_config.pop('weight_decay_exclusions', tuple()))
        grad_accum_steps = optim_config.pop('grad_accum_steps', 1)
        optimizer, optimizer_info = load_palm_optimizer(**optim_config)
    else:
        raise ValueError(f'Unknown optimizer config: {optim_config}')
    if grad_accum_steps > 1:
        optimizer = optax.MultiSteps(
            optimizer,
            grad_accum_steps,
        )

    prefill_attention_kernel, prefill_attention_kernel_config = load_attention_kernel_config(prefill_attention_kernel_config, ['splash', 'default'])
    generate_attention_kernel, generate_attention_kernel_config = load_attention_kernel_config(generate_attention_kernel_config, ['paged', 'default'])
    train_attention_kernel, train_attention_kernel_config = load_attention_kernel_config(train_attention_kernel_config, ['splash', 'default', 'ring', 'ring_jax'])
    
    mesh = MeshShardingHelper(sharding, ['replica', 'fsdp', 'sequence', 'tensor'], mesh_axis_splitting=physical_axis_splitting)  # Create a 3D mesh with data, fsdp, and model parallelism axes
    # jax.profiler.start_trace("/tmp/tensorboard")
    with mesh.get_context():
        assert mesh.get_global_mesh().shape['sequence'] == 1, 'sequence axis must be 1'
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
        train_config = copy.deepcopy(config)
        
        if config_is_temp:
            os.remove(model_paths['config'])
        
        prefill_model = FlaxLLaMAForCausalLM(prefill_config, dtype=inference_activation_dtype, _do_init=False, param_dtype=inference_param_dtype, input_shape=(prefill_bsize, max_input_length))
        generate_model = FlaxLLaMAForCausalLM(generate_config, dtype=inference_activation_dtype, _do_init=False, param_dtype=inference_param_dtype, input_shape=(decode_bsize, max_input_length+max_output_length-1))
        train_model = FlaxLLaMAForCausalLM(train_config, dtype=training_activation_dtype, _do_init=False, param_dtype=training_param_dtype, input_shape=(train_bsize, max_input_length+max_output_length-1))
        generate_model.config.attention_kernel = generate_attention_kernel
        generate_model.config.attention_kernel_settings = generate_attention_kernel_config
        train_model.config.attention_kernel = train_attention_kernel
        train_model.config.attention_kernel_settings = train_attention_kernel_config
        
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
        train_params_sharding_rules = TreePathShardingRule(*prefill_config.get_partition_rules(
            model_all_gather_axis=('fsdp', 'sequence'),
        ))
        inference_params_sharding_rules = TreePathShardingRule(*generate_config.get_partition_rules(
            model_all_gather_axis=None,
        ))
        inference_intermediate_sharding_rules = config.get_intermediate_sharding_rules(
            data_axis=('replica', 'fsdp'),
            sequence_axis=None,
        )
        train_intermediate_sharding_rules = config.get_intermediate_sharding_rules(
            data_axis=('replica', 'fsdp'),
            sequence_axis='sequence',
        )

        @partial(
            mesh.sjit,
            in_shardings=(train_params_sharding_rules,),
            out_shardings=train_params_sharding_rules,
            annotation_shardings=train_intermediate_sharding_rules,
        )
        def create_train_state_from_params(params):
            return TrainState.create(params=params, tx=optimizer, apply_fn=None)
        
        @partial(
            mesh.sjit,
            in_shardings=(PS(),),
            out_shardings=train_params_sharding_rules,
            annotation_shardings=train_intermediate_sharding_rules,
        )
        def init_fn(rng):
            params = train_model.init_weights(rng, (train_bsize, max_input_length+max_output_length-1))
            return create_train_state_from_params(params)
        
        train_state_shape = jax.eval_shape(lambda: init_fn(jax.random.PRNGKey(0)))
        inference_params_shape = jax.eval_shape(lambda: prefill_model.init_weights(jax.random.PRNGKey(0), (decode_bsize, max_input_length+max_output_length-1)))
        train_state_shard_fns, train_state_gather_fns = mesh.make_shard_and_gather_fns(train_state_shape, train_params_sharding_rules)
        inference_param_shard_fns, inference_param_gather_fns = mesh.make_shard_and_gather_fns(inference_params_shape, inference_params_sharding_rules)

        if 'params' in model_paths:
            train_state = create_train_state_from_params(load_checkpoint(
                model_paths['params'],
                shard_fns=train_state_shard_fns.params,
                remove_dict_prefix=model_paths['remove_dict_prefix'],
                convert_to_dtypes=jax.tree_util.tree_map(lambda x: training_param_dtype, train_state_shape.params),
            ))
        elif 'train_state' in model_paths:
            train_state = load_checkpoint(
                model_paths['train_state'],
                shard_fns=train_state_shard_fns,
                remove_dict_prefix=model_paths['remove_dict_prefix'],
                convert_to_dtypes=jax.tree_util.tree_map(lambda x: training_param_dtype, train_state_shape),
            )
        else:
            print('WARNING: no params path provided, initializing with random weights...')
            train_state = init_fn(jax.random.PRNGKey(0))
        
        reference_params = float_to_dtype(train_state.params, inference_param_dtype)
        
        print('model loaded.')
        
        generation_config = GenerationConfig(**generation_config)
        # assert (n_prompts_per_step * generation_config.n_generations) % train_bsize == 0
        # assert (n_prompts_per_step * generation_config.n_generations) // train_bsize == grad_accum_steps
        assert generation_config.max_output_length <= max_output_length, 'generation_config.max_output_length must be <= max_output_length'
        sampler = build_sampler(
            prefill_model=prefill_model,
            generate_model=generate_model,
            tokenizer=tokenizer,
            generation_config=generation_config,
            bsize=decode_bsize,
            prefill_bsize=prefill_bsize,
            max_input_length=max_input_length,
            params_sharding_rules=inference_params_sharding_rules,
            intermediate_sharding_rules=inference_intermediate_sharding_rules,
            replica_axis_name=('replica', 'fsdp'),
            tp_axis_name='tensor',
            mesh=mesh,
            pad_token_id=pad_token_id,
        )

        test_generation_config = GenerationConfig(**test_generation_config)
        assert test_generation_config.max_output_length <= max_output_length, 'test_generation_config.max_output_length must be <= max_output_length'
        test_sampler = build_sampler(
            prefill_model=prefill_model,
            generate_model=generate_model,
            tokenizer=tokenizer,
            generation_config=test_generation_config,
            bsize=decode_bsize,
            prefill_bsize=prefill_bsize,
            max_input_length=max_input_length,
            params_sharding_rules=inference_params_sharding_rules,
            intermediate_sharding_rules=inference_intermediate_sharding_rules,
            replica_axis_name=('replica', 'fsdp'),
            tp_axis_name='tensor',
            mesh=mesh,
            pad_token_id=pad_token_id,
        )

        print('loading data ...')
        if train_data_path.endswith('jsonl'):
            train_examples = []
            with open_with_bucket(train_data_path, 'r') as f:
                for line in f:
                    train_examples.append(json.loads(line.strip()))
        else:
            with open_with_bucket(train_data_path, 'r') as f:
                train_examples = json.load(f)
        if eval_data_path.endswith('jsonl'):
            eval_examples = []
            with open_with_bucket(eval_data_path, 'r') as f:
                for line in f:
                    eval_examples.append(json.loads(line.strip()))
        else:
            with open_with_bucket(eval_data_path, 'r') as f:
                eval_examples = json.load(f)
        print('data loaded.')

        @partial(
            mesh.sjit,
            in_shardings=(train_params_sharding_rules,),
            out_shardings=inference_params_sharding_rules,
            args_sharding_constraint=(train_params_sharding_rules,),
        )
        def reshard_params(params):
            params = float_to_dtype(params, inference_param_dtype)
            return params
        
        @partial(
            mesh.sjit,
            in_shardings=(
                train_params_sharding_rules,
                PS(),
                PS(),
                PS(),
                PS(),
            ),
            out_shardings=PS(),
            args_sharding_constraint=(
                train_params_sharding_rules,
                PS(('replica', 'fsdp')),
                PS(('replica', 'fsdp')),
                PS(('replica', 'fsdp')),
                PS(('replica', 'fsdp')),
            ),
        )
        def get_logprobs(
            params,
            input_tokens,
            input_attention_mask,
            target_tokens,
            target_attention_mask,
        ):
            full_tokens = jnp.concatenate([input_tokens, target_tokens], axis=1)
            full_attention_mask = jnp.concatenate([input_attention_mask, target_attention_mask], axis=1)
            full_position_ids = jnp.maximum(jnp.cumsum(full_attention_mask, axis=1) - 1, 0)
            logits = train_model(
                full_tokens[:, :-1],
                full_attention_mask[:, :-1],
                full_position_ids[:, :-1],
                params=params,
                train=False,
            ).logits
            logits = logits[:, input_tokens.shape[1]-1:]
            logprobs = -softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), target_tokens.astype(jnp.int32))
            logprobs = MeshShardingHelper.with_sharding_constraint(logprobs, PS(('replica', 'fsdp'), None))
            return logprobs

        @partial(
            mesh.sjit,
            in_shardings=(train_params_sharding_rules, PS(),PS()),
            out_shardings=(train_params_sharding_rules, PS()),
            args_sharding_constraint=(train_params_sharding_rules, None, PS(('replica', 'fsdp'))),
            donate_argnums=(0,),
            annotation_shardings=train_intermediate_sharding_rules,
        )
        def train_step(train_state, rng, batch):
            def loss(params):
                logits = train_model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    position_ids=batch['position_ids'],
                    params=params,
                    dropout_rng=rng,
                    train=True,
                ).logits
                logits = logits.astype(jnp.float32)
                token_loss = softmax_cross_entropy_with_integer_labels(logits, batch['target_ids'])
                log_ratio = jnp.exp((-token_loss) - jax.lax.stop_gradient(-token_loss))
                weighted_log_ratio = log_ratio * batch['loss_weights']
                # reinforce_loss = jnp.mean(jnp.mean(-weighted_log_ratio, where=batch['loss_masks'] > 0.0, axis=1))
                reinforce_loss = jnp.mean(-weighted_log_ratio, where=batch['loss_masks'] > 0.0)
                ref_log_ratio = batch['reference_logprobs'] + token_loss
                kl_loss = jnp.exp(ref_log_ratio) - 1 - ref_log_ratio
                kl_loss = jnp.mean(kl_loss, where=batch['loss_masks'] > 0.0)
                loss = reinforce_loss + kl_coef * kl_loss
                return loss, {
                    'reinforce_loss': reinforce_loss,
                    'kl_loss': kl_loss,
                }
            
            grad_fn = jax.value_and_grad(loss, has_aux=True)
            (l, aux), grads = grad_fn(train_state.params)
            train_state = train_state.apply_gradients(grads=grads)
            metrics = dict(
                loss=l,
                reinforce_loss=aux['reinforce_loss'],
                kl_loss=aux['kl_loss'],
                learning_rate=optimizer_info['learning_rate_schedule'](train_state.step),
                gradient_norm=global_norm(grads),
                param_norm=global_norm(train_state.params),
            )
            return train_state, metrics
        
        def compute_rloo_advantages_for_group(
            rewards: np.ndarray, # [bsize]
        ):  
            advantages = (rewards - rewards.mean()) / np.clip(rewards.std(), 1e-8, None)
            return advantages

        def prepare_data_from_samples(
            examples: List[Dict[str, Any]],
            samples: List[List[Dict[str, np.ndarray]]],
            rewards: np.ndarray, # [n_prompts, n_samples]
        ):
            # prepare data to compute reference logprobs
            batch_items = []
            for i, example in enumerate(examples):
                prompt_tokens = tokenizer.encode(example['prompt'], add_special_tokens=True)[-max_input_length:]
                prompt_attention_mask = [0]*(max_input_length - len(prompt_tokens)) + [1]*len(prompt_tokens)
                prompt_tokens = [pad_token_id] * (max_input_length - len(prompt_tokens)) + prompt_tokens
                for sample in samples[i]:
                    answer_tokens = sample['tokens'][:max_output_length]
                    answer_attention_mask = [1] * len(answer_tokens) + [0] * (max_output_length - len(answer_tokens))
                    answer_tokens = answer_tokens + [pad_token_id] * (max_output_length - len(answer_tokens))
                    answer_logprobs = sample['logprobs'][:max_output_length]
                    answer_logprobs = answer_logprobs + [0] * (max_output_length - len(answer_logprobs))
                    batch_items.append({
                        'prompt_tokens': np.asarray(prompt_tokens)[None],
                        'prompt_attention_mask': np.asarray(prompt_attention_mask)[None],
                        'answer_tokens': np.asarray(answer_tokens)[None],
                        'answer_attention_mask': np.asarray(answer_attention_mask)[None],
                        'answer_logprobs': np.asarray(answer_logprobs)[None],
                    })
            true_batch_items_len = len(batch_items)
            if true_batch_items_len % reference_logprobs_bsize != 0:
                for _ in range(reference_logprobs_bsize - (true_batch_items_len % reference_logprobs_bsize)):
                    batch_items.append({
                        'prompt_tokens': np.full((1, max_input_length), pad_token_id, dtype=np.int32),
                        'prompt_attention_mask': np.zeros((1, max_input_length), dtype=np.int32),
                        'answer_tokens': np.full((1, max_output_length), pad_token_id, dtype=np.int32),
                        'answer_attention_mask': np.zeros((1, max_output_length), dtype=np.int32),
                        'answer_logprobs': np.zeros((1, max_output_length), dtype=np.float32),
                    })
            
            # compute reference logprobs
            all_reference_logprobs, all_logprobs = [], []
            prompt_tokens, prompt_masks = [], []
            output_tokens, output_masks = [], []
            for i in tqdm(range(0, len(batch_items), reference_logprobs_bsize)):
                curr_batch = batch_items[i:(i+reference_logprobs_bsize)]
                curr_batch = {
                    k: np.concatenate([item[k] for item in curr_batch], axis=0)
                    for k in curr_batch[0].keys()
                }
                reference_logprobs = np.asarray(get_logprobs(
                    reference_params,
                    curr_batch['prompt_tokens'],
                    curr_batch['prompt_attention_mask'],
                    curr_batch['answer_tokens'],
                    curr_batch['answer_attention_mask'],
                ))
                if (i // reference_logprobs_bsize) == (len(batch_items) // reference_logprobs_bsize) - 1:
                    true_batch_size = true_batch_items_len % reference_logprobs_bsize
                    if true_batch_size == 0:
                        true_batch_size = reference_logprobs.shape[0]
                else:
                    true_batch_size = reference_logprobs.shape[0]
                for x in range(true_batch_size):
                    all_reference_logprobs.append(reference_logprobs[x])
                    all_logprobs.append(curr_batch['answer_logprobs'][x])
                    output_masks.append(curr_batch['answer_attention_mask'][x])
                    output_tokens.append(curr_batch['answer_tokens'][x])
                    prompt_tokens.append(curr_batch['prompt_tokens'][x])
                    prompt_masks.append(curr_batch['prompt_attention_mask'][x])
            all_reference_logprobs = np.stack(all_reference_logprobs, axis=0)
            all_logprobs = np.stack(all_logprobs, axis=0)
            output_masks = np.stack(output_masks, axis=0)
            output_tokens = np.stack(output_tokens, axis=0)
            prompt_tokens = np.stack(prompt_tokens, axis=0)
            prompt_masks = np.stack(prompt_masks, axis=0)

            # compute rloo advantages
            all_rloo_advantages = []
            for rewards_group in rewards:
                all_rloo_advantages.append(compute_rloo_advantages_for_group(
                    rewards_group,
                ))
            all_rloo_advantages = np.concatenate(all_rloo_advantages, axis=0)

            # compute returns
            all_returns = jnp.repeat(all_rloo_advantages[..., None], output_masks.shape[1], axis=1)

            return {
                'returns': all_returns,
                'policy_logprobs': all_logprobs,
                'reference_logprobs': all_reference_logprobs,
                'prompt_tokens': prompt_tokens,
                'prompt_masks': prompt_masks,
                'output_tokens': output_tokens,
                'output_masks': output_masks,
            }
        
        def prepare_rloo_examples(
            examples: Dict[str, Any],
        ):
            full_tokens = np.concatenate((
                examples['prompt_tokens'],
                examples['output_tokens'],
            ), axis=1)
            full_attention_mask = np.concatenate((
                examples['prompt_masks'],
                examples['output_masks'],
            ), axis=1)
            full_position_ids = np.maximum(
                np.cumsum(full_attention_mask, axis=1) - 1,
                0,
            )
            input_tokens = full_tokens[:, :-1]
            input_attention_mask = full_attention_mask[:, :-1]
            target_tokens = full_tokens[:, 1:]
            position_ids = full_position_ids[:, :-1]
            loss_masks = np.concatenate([
                np.zeros((
                    examples['prompt_masks'].shape[0],
                    examples['prompt_masks'].shape[1]-1,
                ), dtype=np.float32),
                examples['output_masks'].astype(np.float32),
            ], axis=1)
            loss_weights = np.concatenate([
                np.zeros((
                    examples['prompt_masks'].shape[0],
                    examples['prompt_masks'].shape[1]-1,
                ), dtype=np.float32),
                examples['returns'].astype(np.float32),
            ], axis=1)
            reference_logprobs = np.concatenate([
                np.zeros((
                    examples['prompt_masks'].shape[0],
                    examples['prompt_masks'].shape[1]-1,
                ), dtype=np.float32),
                examples['reference_logprobs'].astype(np.float32),
            ], axis=1)
            return {
                'input_ids': input_tokens,
                'attention_mask': input_attention_mask,
                'position_ids': position_ids,
                'target_ids': target_tokens,
                'loss_masks': loss_masks,
                'loss_weights': loss_weights,
                'reference_logprobs': reference_logprobs,
            }
        
        def prepare_data(
            params,
            examples,
            prng_key,
        ):
            inference_params = reshard_params(params)
            samples = batch_inference(
                sampler,
                inference_params,
                [example['prompt'] for example in examples],
                prng_key,
                generation_config.n_generations,
                verbose=True,
            )
            del inference_params

            all_rewards = []
            all_format_rewards = []
            all_correct_rewards = []
            all_lens = []
            for i, sample in tqdm(enumerate(samples)):
                group_rewards = []
                group_format_rewards = []
                group_correct_rewards = []
                for inner_sample in sample:
                    all_lens.append(len(inner_sample['tokens']))
                    decoded_sample = tokenizer.decode(inner_sample['tokens'], skip_special_tokens=True)
                    validation = validate_format(decoded_sample+'>')
                    if validation['is_valid']:
                        grade = grade_answer(validation['answer'], examples[i]['answer'])
                    else:
                        grade = False
                    if random.random() < 1/64:
                        print('='*25)
                        print(examples[i]['prompt'])
                        print(decoded_sample+'>')
                        print('='*25)
                        print('gt answer: ', examples[i]['answer'])
                        print('extracted answer: ', validation['answer'])
                        print('grade: ', grade)
                        print('='*25)
                    # score = float(grade)+float(validation['is_valid'])
                    # score = float(grade) * float(validation['is_valid']) - 0.5 * (1 - float(grade)) * float(validation['is_valid']) - 1 * (1 - float(grade)) * (1 - float(validation['is_valid']))
                    score = float(grade)
                    group_rewards.append(float(score))
                    group_format_rewards.append(float(validation['is_valid']))
                    group_correct_rewards.append(float(grade))
                all_rewards.append(group_rewards)
                all_format_rewards.append(group_format_rewards)
                all_correct_rewards.append(group_correct_rewards)
            all_rewards = np.asarray(all_rewards)
            all_format_rewards = np.asarray(all_format_rewards)
            all_correct_rewards = np.asarray(all_correct_rewards)
            all_lens = np.asarray(all_lens)
            dataset = prepare_data_from_samples(
                examples,
                samples,
                all_rewards,
            )

            mean_rs = np.mean(all_rewards)
            mean_format_rs = np.mean(all_format_rewards)
            mean_correct_rs = np.mean(all_correct_rewards)

            return dataset, {
                'train_rs': mean_rs,
                'train_format_rs': mean_format_rs,
                'train_correct_rs': mean_correct_rs,
                'train_output_len': np.mean(all_lens),
            }
        
        def evaluate_data(
            params,
            examples,
            prng_key,
        ):
            inference_params = reshard_params(params)
            samples = batch_inference(
                test_sampler,
                inference_params,
                [example['prompt'] for example in examples],
                prng_key,
                test_generation_config.n_generations,
                verbose=True,
            )
            del inference_params

            token_lens = []
            all_rewards = []
            all_format_rewards = []
            all_correct_rewards = []
            for i, sample in tqdm(enumerate(samples)):
                group_rewards = []
                group_format_rewards = []
                group_correct_rewards = []
                for inner_sample in sample:
                    decoded_sample = tokenizer.decode(inner_sample['tokens'], skip_special_tokens=True)
                    validation = validate_format(decoded_sample+'>')
                    if validation['is_valid']:
                        grade = grade_answer(validation['answer'], examples[i]['answer'])
                    else:
                        grade = False
                    if random.random() < 1/64:
                        print('='*25)
                        print(examples[i]['prompt'])
                        print(decoded_sample+'>')
                        print('='*25)
                        print('gt answer: ', examples[i]['answer'])
                        print('extracted answer: ', validation['answer'])
                        print('grade: ', grade)
                        print('='*25)
                    # score = float(grade)+float(validation['is_valid'])
                    # score = float(grade) * float(validation['is_valid']) - 0.5 * (1 - float(grade)) * float(validation['is_valid']) - 1 * (1 - float(grade)) * (1 - float(validation['is_valid']))
                    score = float(grade)
                    group_rewards.append(float(score))
                    group_format_rewards.append(float(validation['is_valid']))
                    group_correct_rewards.append(float(grade))
                    token_lens.append(len(inner_sample['tokens']))
                all_rewards.append(group_rewards)
                all_format_rewards.append(group_format_rewards)
                all_correct_rewards.append(group_correct_rewards)
            return {
                'test_rs': np.mean(np.asarray(all_rewards)),
                'test_format_rs': np.mean(np.asarray(all_format_rewards)),
                'test_correct_rs': np.mean(np.asarray(all_correct_rewards)),
                'test_output_len': np.mean(np.asarray(token_lens)),
            }
        
        def train_data_iterable(data_items, rng, bsize, shuffle=True, loop=True):
            N = data_items['returns'].shape[0]
            while True:
                with jax.default_device(jax.devices('cpu')[0]):
                    idxs = []
                    for _ in range((bsize + (N - 1)) // N):
                        if shuffle:
                            rng, subrng = jax.random.split(rng)
                            curr_idxs = jax.random.permutation(subrng, np.arange(N))
                            idxs.extend(curr_idxs.tolist())
                        else:
                            curr_idxs = np.arange(N)
                            idxs.extend(curr_idxs.tolist())
                    idxs = np.asarray(idxs)
                for batch_idx in range(len(idxs) // bsize):
                    batch_idxs = idxs[batch_idx*bsize:(batch_idx+1)*bsize]
                    batch_examples = {k: np.asarray([data_items[k][idx] for idx in batch_idxs]) for k in data_items.keys()}
                    batch = prepare_rloo_examples(
                        batch_examples,
                    )
                    yield batch
                if not loop:
                    break
        
        if 'enable' not in logger_config:
            logger_config['enable'] = (jax.process_index() == 0)
        if 'config_to_log' in logger_config:
            logger_config['config_to_log'].update(args_dict)
        else:
            logger_config['config_to_log'] = args_dict
        logger = WandbLogger(
            wandb_project,
            output_dir=output_dir,
            **logger_config,
        )

        checkpoint_queue = collections.deque()
        
        def _save_checkpoint(
            train_state,
            step,
        ):
            old_step = None
            if (max_checkpoints is not None) and (len(checkpoint_queue) >= max_checkpoints):
                old_step = checkpoint_queue.popleft()
            if logger.can_save():
                print(f'saving checkpoint at step {step} ...')
                # delete old checkpoint if max checkpoints is reached
                if old_step is not None:
                    old_path = os.path.join(logger.output_dir, 'checkpoints', f'step_{old_step}')
                    delete_with_bucket(old_path, recursive=True)
            
            metadata = dict(
                step=step,
                args_dict=args_dict,
            )

            checkpointer(
                path=os.path.join(logger.output_dir, 'checkpoints', f'step_{step}'),
                train_state=train_state,
                config=config.to_dict(),
                gather_fns=train_state_gather_fns,
                metadata=metadata,
                active=logger.can_save(),
                **checkpointer_config,
            )

            checkpoint_queue.append(step)

            if logger.can_save():
                print('saved.')
        
        if save_initial_checkpoint:
            _save_checkpoint(train_state, 0)
        
        rng = jax.random.PRNGKey(0)

        rng, eval_iterable_rng = jax.random.split(rng)
        rng, subrng = jax.random.split(rng)
        train_iterable = examples_iterable(train_examples, subrng, n_prompts_per_step, shuffle=True, loop=True)
        for step, train_batch in tqdm(itertools.islice(enumerate(train_iterable), num_train_steps), total=num_train_steps):
            rng, subrng = jax.random.split(rng)
            generated_data, dataset_metrics = prepare_data(
                train_state.params,
                train_batch,
                subrng,
            )

            generated_data_iterable = train_data_iterable(generated_data, subrng, train_bsize, shuffle=True, loop=False)
            # TODO sum metrics across steps
            # train_step_metrics = []
            for generated_train_sub_batch in tqdm(generated_data_iterable):
                train_state, metrics = train_step(train_state, subrng, generated_train_sub_batch)
                # train_step_metrics.append(metrics)
            # metrics = jax.tree_util.tree_map(lambda *x: sum(x) / len(x), *train_step_metrics)
            
            if log_freq > 0 and ((step+1) % log_freq == 0 or (log_initial_step and step == 0)):
                if num_eval_examples > 0:
                    eval_iterable = examples_iterable(eval_examples, eval_iterable_rng, num_eval_examples, shuffle=True, loop=False)
                    eval_batch = next(eval_iterable)
                    rng, subrng = jax.random.split(rng)
                    metrics.update(evaluate_data(train_state.params, eval_batch, subrng))
                log_metrics = {"step": step+1}
                log_metrics.update(metrics)
                log_metrics.update(dataset_metrics)
                log_metrics = jax.device_get(log_metrics)
                logger.log(log_metrics)
                print(log_metrics)
            
            if save_model_freq > 0 and (step+1) % save_model_freq == 0:
                _save_checkpoint(train_state, step+1)
        
        if save_model_freq > 0 and (num_train_steps not in checkpoint_queue):
            _save_checkpoint(train_state, num_train_steps)
        
        jax_distributed_barrier()
        logger.finish()
        jax_distributed_barrier()

if __name__ == '__main__':
    tyro.cli(main)
