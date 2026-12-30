# Common Megatron Bridge launcher

All Kubernetes examples use `megatron-scripts.yaml` as the single source of
truth for the training command. It runs Qwen3 235B-A22B on 32 GB300 nodes with
four local processes per node and 128 ranks in total.

Each scheduler manifest supplies only two launcher inputs:

- `NODE_RANK`, `JOB_COMPLETION_INDEX`, or `VC_TASK_INDEX`;
- `MASTER_ADDR` for its controller-specific rendezvous DNS name.

Apply the ConfigMap to the workload namespace before applying a scheduler's
training manifest:

```bash
kubectl -n <workload-namespace> apply -f ../common/megatron-scripts.yaml
```

The Pod templates deliberately remain in the scheduler manifests because the
different workload APIs place them at different schema paths. They use the same
image, resource requests, environment, security context, and device access.

## NUMA binding

A GB300 node has two Grace CPUs, and each is a NUMA node with half the cores
and memory. GPUs 0 and 1 attach to NUMA node 0, GPUs 2 and 3 to node 1.
`train.sh` passes `--numa-binding=node` to `torchrun`, which pins each rank to
all CPUs of its GPU's NUMA node. The two ranks on a NUMA node share those CPUs.
On the test nodes, with 112 CPUs, the ranks got:

| Local rank | GPU NUMA node | CPUs |
|---|---|---|
| 0 | 0 | 0-55 |
| 1 | 0 | 0-55 |
| 2 | 1 | 56-111 |
| 3 | 1 | 56-111 |

Without the flag, every rank can run on all 112 CPUs. `torchrun` sets only CPU
affinity; memory isn't bound. By default Linux places a page on the NUMA node
of the CPU that first touches it, so pinned ranks mostly allocate locally.

Scheduler-level NUMA alignment, such as the kubelet Topology Manager or
Run:ai's NUMA-aware node pools, fits a Pod's GPUs, CPUs, and memory into one
NUMA node. Each Pod here takes all four GPUs, which span both NUMA nodes, so
alignment has to happen per rank inside the Pod. If you split a node into
smaller Pods, note that DRA can't pair a GPU with its nearest NIC by attribute:
they share a NUMA node but never a PCIe root, and the GPU driver publishes no
NUMA attribute.

## Static IMEX without privileged

The static IMEX manifests run unprivileged, with only the `IPC_LOCK`
capability, and mount nothing from the host. The NVIDIA container toolkit adds
the devices to every container that requests `nvidia.com/gpu`:

- InfiniBand: `rdma_cm` and every `/dev/infiniband/uverbs*` device. On Nebius
  GPU nodes the NVIDIA device plugin runs with `MOFED_ENABLED=true`, which tells
  the toolkit to add them.
- IMEX: `/dev/nvidia-caps-imex-channels/channel0`. The manifests set
  `NVIDIA_IMEX_CHANNELS=0` to ask the toolkit for it.

A host path mount of these devices doesn't work without `privileged`: the
files appear, but the container's device cgroup denies opening them.

`IPC_LOCK` is still required. The container's locked-memory limit is 8 MiB, and
without the capability NCCL fails with `Call to ibv_reg_mr failed` and
`ibv_create_cq failed with error Cannot allocate memory`.

To confirm that your nodes add the devices, run the static IMEX device check in
[Before submitting](../README.md#before-submitting).

## DRA devices

`dra-devices.yaml` is for the `*-dra.yaml` manifests. It holds a
`ResourceClaimTemplate` that gives each Pod the node's four GPUs and four
InfiniBand interfaces, and a `ComputeDomain` for IMEX. Apply it to the workload
namespace before the DRA workload:

```bash
kubectl -n <workload-namespace> apply -f ../common/dra-devices.yaml
```

A DRA manifest differs from its static IMEX twin only in device access. It
drops the `nvidia.com/gpu` requests and the `NVIDIA_IMEX_CHANNELS` variable,
and adds the `devices` and `imex-channel` claims. Keep the pairs in sync when
you edit a manifest.

The DRA manifests never name the `ComputeDomain` itself. The NVIDIA DRA driver
creates a `ResourceClaimTemplate` called `megatron-tas-imex-channel` from it, and
each Pod claims that template as `imex-channel`. That claim is what puts the Pod
in the IMEX domain. To rename the template, change
`spec.channel.resourceClaimTemplate.name` and the claim in every DRA manifest
together.

One `ComputeDomain` serves both racks: its IMEX daemons connect only to nodes
in the same NVLink domain. Jobs can reuse it one after another.
