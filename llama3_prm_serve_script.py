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

from flask import Flask, request, Response
from flask_cors import CORS
from llama_train.serve import serve_class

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

# define thread safe model client

class InferenceServer:
    def __init__(
        self,
        load_model: str,
        sharding: str,
        param_dtype: str='bf16',
        activation_dtype: str='fp32',
        model_config_override: str='{}',
        jax_distributed_initalize_config: str='{}',
        PAD_TOKEN_ID: Optional[int]=None,
        OUTPUT_TOKEN_ID: Optional[int]=None,
    ):
        sharding: List[int] = list(map(lambda x: int(x.strip()), sharding.split(',')))

        param_dtype = get_float_dtype_by_name(param_dtype)
        activation_dtype = get_float_dtype_by_name(activation_dtype)

        model_config_override: Dict[str, Any] = json.loads(model_config_override)
        jax_distributed_initalize_config: Dict[str, Any] = json.loads(jax_distributed_initalize_config)

        jax_distributed_initalize(**jax_distributed_initalize_config)
        jax_distributed_barrier()

        mesh = MeshShardingHelper(sharding, ['dp', 'fsdp', 'mp'], mesh_axis_splitting=False)  # Create a 3D mesh with data, fsdp, and model parallelism axes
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
            
            model = FlaxLLaMAForCausalLM(config, dtype=activation_dtype, _do_init=False, param_dtype=param_dtype, input_shape=(1, 1024))

            if PAD_TOKEN_ID is None:
                PAD_TOKEN_ID = 128004
            if OUTPUT_TOKEN_ID is None:
                OUTPUT_TOKEN_ID = 128013
            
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
                return model.init_weights(rng, (1, 1024))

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
                args_sharding_constraint=(params_sharding_rules, PS(('dp', 'fsdp')),
                                        PS(('dp', 'fsdp')), PS(('dp', 'fsdp'))),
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
            
        self._scores = scores
        self.mesh = mesh
        self.params = params
        self.PAD_TOKEN_ID = PAD_TOKEN_ID
    
    def prm_score(
        self, 
        in_tokens: List[List[int]],
        max_length: int,
    ) -> Dict[str, Any]:
        try:
            bsize = len(in_tokens)
            processed_batch_examples = []
            for input_ids in in_tokens:
                processed_batch_examples.append(process_example(
                    input_ids,
                    max_length,
                    self.PAD_TOKEN_ID,
                ))
            batch = dict()
            for key in processed_batch_examples[0]:
                batch[key] = np.concatenate([example[key] for example in processed_batch_examples], axis=0)
            with self.mesh.get_context():
                result = self._scores(
                    self.params,
                    batch['input_ids'],
                    batch['attention_mask'],
                    batch['position_ids'],
                )
            processed_scores = []
            for i in range(bsize):
                processed_scores.append(result[i, :batch['attention_mask'][i].sum()].tolist())

            return dict(
                data=processed_scores,
                status='success',
            )
        except Exception as e:
            print(e)
            return dict(
                status='error',
                error_message=str(e),
            )

def main(
    load_model: str,
    sharding: str,
    param_dtype: str='bf16',
    activation_dtype: str='fp32',
    model_config_override: str='{}',
    jax_distributed_initalize_config: str='{}',
    PAD_TOKEN_ID: Optional[int]=None,
    OUTPUT_TOKEN_ID: Optional[int]=None,
    host: str='0.0.0.0',
    port: int=8000,
):

    # setup app
    app = Flask(__name__)
    CORS(app)

    InferenceServerMP = serve_class(InferenceServer)

    inference_server = InferenceServerMP(
        load_model=load_model,
        sharding=sharding,
        param_dtype=param_dtype,
        activation_dtype=activation_dtype,
        model_config_override=model_config_override,
        jax_distributed_initalize_config=jax_distributed_initalize_config,
        PAD_TOKEN_ID=PAD_TOKEN_ID,
        OUTPUT_TOKEN_ID=OUTPUT_TOKEN_ID,
    )

    def serve_prm_score():
        data = request.get_json()
        return inference_server.prm_score(**data)

    app.post('/prm_score')(serve_prm_score)

    app.run(host=host, port=port, threaded=True, processes=1)

if __name__ == "__main__":
    tyro.cli(main)
