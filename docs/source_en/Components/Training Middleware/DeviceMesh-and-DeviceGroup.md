# DeviceMesh/DeviceGroup

These two classes express hardware resource allocation and network topology; Twinkle's data dispatch and collection also rely on them.

## DeviceGroup

```python
@dataclass
class DeviceGroup:
    name: str
    ranks: Union[List[int], int]
    device_type: str
    gpus_per_worker: int = 1
    visible_devices: Optional[Union[List[str], List[int], str, int]] = None
    shared: bool = False
    node_addresses: Optional[List[str]] = None
```

- name: name of the resource group; must be unique
- ranks: list of occupied hardware; for CPU resources only the int type is supported
- device_type: hardware type, e.g. GPU/CPU/NPU
- gpus_per_worker: how many devices each worker occupies
- visible_devices: list of visible resources, for cases where only part of the ranks' hardware should be used
- shared: whether this group shares the same set of devices with other groups
- node_addresses: node addresses paired with visible_devices, used to express a view of an existing allocation

For RL training, developers can build several such groups and assign the corresponding models and samplers into them.

## DeviceMesh

DeviceMesh carries the component topology and the distributed parallelism information. It is passed around inside components and used for data dispatch and data collection.

```python
@dataclass
class DeviceMesh:
    ...

    @staticmethod
    def from_sizes(*, world_size: int = 1, dp_size: int = 1, fsdp_size: int = None, tp_size: int = None,
                   pp_size: int = None, ulysses_size: int = None, cp_size: int = None, ep_size: int = None,
                   etp_size: int = 1, ep_fsdp_size: int = None, vpp_size: int = None,
                   device_type: Optional[str] = None, sequence_parallel: bool = False) -> "DeviceMesh":
        ...
```

Building it with `from_sizes` is recommended.

### Parameter reference

| Parameter | Description | Default |
|------|------|--------|
| `world_size` | Total number of processes | 1 |
| `dp_size` | Data parallelism | 1 |
| `fsdp_size` | Fully sharded data parallelism | None |
| `tp_size` | Tensor parallelism | None |
| `pp_size` | Pipeline parallelism | None |
| `ulysses_size` | Ulysses sequence parallelism | None |
| `cp_size` | Context parallelism | None |
| `ep_size` | Expert parallelism (MoE models) | None |
| `etp_size` | Expert tensor parallelism | 1 |
| `ep_fsdp_size` | FSDP degree within each EP group; when not passed, computed as `world_size // ep_size` | None |
| `vpp_size` | Virtual pipeline parallelism | None |
| `device_type` | Device type (`cuda`, `npu`, etc.); detected from the current platform when not passed | None |
| `sequence_parallel` | Enable Megatron-style sequence parallel | False |

When `world_size=1`, the parallel degrees are multiplied into `world_size` (i.e. the total process count is derived from the declared splits); when only `world_size` is given without any split declared, `dp_size` takes `world_size` (dp is the remaining axis).

Here is an example:

```python
sampler_device_mesh = DeviceMesh.from_sizes(dp_size=4)
actor_device_mesh = DeviceMesh.from_sizes(dp_size=2, pp_size=2, tp_size=2)

dataloader = DataLoader(...)
sampler = vLLMSampler(..., device_mesh=sampler_device_mesh, remote_group=...)
actor = MegatronModel(..., device_mesh=actor_device_mesh, remote_group=...)

for data in dataloader:
    sampler_output = sampler.sample(data)
    input_data = [seq.new_input_feature for response in sampler_output for seq in response.sequences]
    ...
    model_output = actor.forward(input_data)
```

The pseudocode above shows how data is passed.

The dataloader fetches data -> dispatches it to the sampler by dp_size=4 -> collects data by dp_size=4 -> dispatches it to the model by dp_size=2 -> collects the output by dp_size=2

Through DeviceMesh, data flows smoothly between groups and components.

The dispatch decision for data is made by the DeviceMesh `get_slice` method:

```python
batch[device_mesh.get_slice(len(batch))]
```

`get_slice(total_length, rank=None)` splits the batch as evenly as possible by the data-parallel width (`data_world_size`), giving the remainder to the earlier ranks; when `rank` is not passed, the current process's `data_rank` is used. When the width is 1 it returns the whole range. This happens inside the DataLoader's ShardedBatchSampler, and likewise in the dispatch and collect of remote_class.
