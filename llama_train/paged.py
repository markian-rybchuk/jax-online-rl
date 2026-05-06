from typing import Optional
import jax.numpy as jnp
from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as PS
from scalax.sharding import MeshShardingHelper
import functools

def _tpu_paged_attention(
    query: jnp.ndarray,
    key: jnp.ndarray,
    value: jnp.ndarray,
    lengths: jnp.ndarray,
    *,
    attention_dtype: Optional[jnp.dtype] = None,
    page_size: int = 512,
    pages_per_compute_block: int = 1,
    megacore_mode: str | None = None,
    inline_seq_dim: bool = True,
    use_int8: bool = False,
) -> Optional[jnp.ndarray]:
    # NOTE: ALL SEQUENCES MUST BE RIGHT PADDED!
    from jax.experimental.pallas.ops.tpu.paged_attention import paged_attention
    from jax.experimental.pallas.ops.tpu.paged_attention.quantization_utils import QuantizedTensor

    # if attention_dtype is None:
    attention_dtype = jnp.float32

    B, Sq, Hq, D = query.shape
    if use_int8:
        Bk, Sk, Hk, Dk = key.weight.shape
    else:
        Bk, Sk, Hk, Dk = key.shape

    # pre-divide q_ by sqrt(d) to match the reference implementation
    query = query / jnp.sqrt(D)

    # TODO: must Dk == Dv?
    if use_int8:
        if key.weight.shape != value.weight.shape:
            raise ValueError("k and v must have the same axes")
        if key.scales.shape != value.scales.shape:
            raise ValueError("k and v scales must have the same axes")
    else:
        if key.shape != value.shape:
            raise ValueError("k and v must have the same axes")

    # TODO: this isn't really necessary on TPU?
    if B != Bk:
        raise ValueError(f"Batch axes must be the same for q, k, and v: {B} != {Bk}")

    if D != Dk:
        raise ValueError(f"Embedding axes must be the same for q, k, and v: {D} != {Dk}")
    
    if Sq != 1:
        raise NotImplementedError("Paged attention only supports query sequence length 1")
    
    assert Sk % page_size == 0, "Key sequence length must be a multiple of page size"
    
    pages_per_seq = Sk // page_size

    # copied from MaxText
    @functools.partial(
        shard_map,
        mesh=MeshShardingHelper.get_global_mesh(),
        in_specs=(
            PS(("replica", "fsdp"), None, "tensor", None),
            PS(("replica", "fsdp"), None, "tensor", None),
            PS(("replica", "fsdp"), None, "tensor", None),
            PS(("replica", "fsdp")),
        ),
        out_specs=PS(("replica", "fsdp"), None, "tensor", None),
        check_rep=False,
    )
    def wrap_paged_attention(
        q,
        k,
        v,
        lengths,
    ):
        if use_int8:
            local_B, _, local_Hk, local_Dk = k.weight.shape
            k_flat = QuantizedTensor(
                k.weight.reshape(local_B*pages_per_seq, page_size, local_Hk, local_Dk).transpose(2, 0, 1, 3),
                k.scales.reshape(local_B*pages_per_seq, page_size, local_Hk, 1).transpose(2, 0, 1, 3),
            )
            v_flat = QuantizedTensor(
                v.weight.reshape(local_B*pages_per_seq, page_size, local_Hk, local_Dk).transpose(2, 0, 1, 3),
                v.scales.reshape(local_B*pages_per_seq, page_size, local_Hk, 1).transpose(2, 0, 1, 3),
            )
        else:
            local_B, _, local_Hk, local_Dk = k.shape
            k_flat = k.reshape(local_B*pages_per_seq, page_size, local_Hk, local_Dk).transpose(2, 0, 1, 3)
            v_flat = v.reshape(local_B*pages_per_seq, page_size, local_Hk, local_Dk).transpose(2, 0, 1, 3)

        q_flat = q[:, 0, :, :]

        # k_flat = k_flat.astype(attention_dtype)
        # v_flat = v_flat.astype(attention_dtype)
        # q_flat = q_flat.astype(attention_dtype)

        page_indices = jnp.arange(local_B*pages_per_seq).reshape(local_B, pages_per_seq)

        return jnp.expand_dims(paged_attention(
            q_flat,
            k_flat,
            v_flat,
            lengths,
            page_indices,
            pages_per_compute_block=pages_per_compute_block,
            megacore_mode=megacore_mode,
            inline_seq_dim=inline_seq_dim,
        ), axis=1)

    attn_output = wrap_paged_attention(query, key, value, lengths)
    return attn_output
