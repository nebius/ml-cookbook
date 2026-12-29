# Topology-aware scheduling on Nebius

Topology-aware scheduling (TAS) places a distributed workload using the
physical GPU and network hierarchy, not just the number of free GPUs. This is
especially important on GB200 and GB300: GPUs within one NVLink rack have a
different communication path from GPUs in another rack, and racks may also
belong to different InfiniBand scale units or partitions.

![GB300 topology](./topology_example.png)

This guide builds one concrete placement:

- 32 Kubernetes Pods or Slurm nodes;
- 4 GPUs and 4 local processes per node (`torchrun` on Kubernetes, native
  Slurm tasks on Soperator);
- 128 global ranks;
- node ranks 0-15 (global ranks 0-63) in one rack;
- node ranks 16-31 (global ranks 64-127) in a second rack;
- both racks constrained to one `gpu-cluster-id`.

That is the Kubernetes equivalent of a 32-node Slurm step with 16-node
segments and block rank distribution.

## The Nebius topology boundary

Managed Kubernetes nodes provisioned in a Nebius GPU cluster carry topology
labels such as:

| Label | Meaning in this guide | How it is used |
| --- | --- | --- |
| `topology.nebius.com/gpu-cluster-id` | GPU-cluster/InfiniBand partition boundary | Outer constraint for all workers |
| `topology.nebius.com/nvl-instance-group-id` or `topology.nebius.com/tier-0` | Rack-scale NVLink domain | Two 16-node segments |
| `topology.nebius.com/tier-1` and `tier-2` | InfiniBand fabric hierarchy | Useful for other locality policies |
| `kubernetes.io/hostname` | One node | Leaf of the scheduler topology |

The two racks in a small cluster may share the same tier-1 scale unit. A
larger production cluster can span scale units, however, so tier-1 is not a
reliable substitute for the outer constraint. `gpu-cluster-id` is used in
every example because it identifies the common GPU-cluster/IB-partition
boundary.

Inspect the labels before installing or submitting anything:

```bash
kubectl get nodes -l node.kubernetes.io/instance-type=gpu-gb300 \
  -L topology.nebius.com/gpu-cluster-id \
  -L topology.nebius.com/nvl-instance-group-id \
  -L topology.nebius.com/tier-1
```

See the Nebius documentation for [GPU clusters and InfiniBand](https://docs.nebius.com/kubernetes/gpu/clusters)
and [GPU topology labels](https://docs.nebius.com/compute/clusters/gpu/topology/manage).

## One workload, five scheduler integrations

The Kubernetes examples deliberately share
[`common/megatron-scripts.yaml`](common/megatron-scripts.yaml). It launches the
same Megatron Bridge Qwen3 235B-A22B test everywhere:

| Setting | Value |
| --- | --- |
| Container | `nvcr.io/nvidia/nemo:26.06` |
| Nodes / GPUs | 32 nodes, 4 GPUs per node, 128 GPUs total |
| Parallelism | TP 1, PP 4, VP 12, CP 1, EP 32, ET 1 |
| Batch | global 8192, micro 2 |
| Runtime | Kubernetes: `torchrun`, four local processes per Pod; Slurm: four native tasks per node |
| Device access | Static IMEX or DRA; see below |

Only the controller-specific node-rank source, rendezvous DNS, workload
lifecycle, topology syntax, and device access differ.

## Static IMEX or DRA

A Nebius GB300 node group gives Pods their GPUs, InfiniBand interfaces, and
IMEX channel in one of two ways. Each Kubernetes runbook has a manifest for
each. The pair differs only in device access; placement is identical.

| | Static IMEX | [DRA](https://docs.nebius.com/kubernetes/gpu/dynamic-resource-allocation) |
| --- | --- | --- |
| GPUs | `nvidia.com/gpu: 4` from the NVIDIA device plugin | Claim for 4 devices of class `gpu.nvidia.com` |
| InfiniBand | Added with the GPUs by the NVIDIA device plugin | Claim for 4 devices of class `ib.networking.nebius.ai` |
| IMEX | Host `nvidia-imex` service, one domain per rack; channel 0 through `NVIDIA_IMEX_CHANNELS=0` | `ComputeDomain` channel; the DRA driver starts IMEX daemons for the job |
| Container privileges | `IPC_LOCK` only ([details](common/README.md#static-imex-without-privileged)) | `IPC_LOCK` only |
| Manifests | `*.yaml` | `*-dra.yaml`, after [`common/dra-devices.yaml`](common/dra-devices.yaml) |

Check which one your nodes use:

```bash
kubectl get nodes -l node.kubernetes.io/instance-type=gpu-gb300 \
  -o 'custom-columns=NAME:.metadata.name,GPUS:.status.allocatable.nvidia\.com/gpu'
kubectl get deviceclasses
```

Static IMEX nodes show `4` under `GPUS`. DRA nodes show `<none>`, and the
device classes include `gpu.nvidia.com`, `ib.networking.nebius.ai`, and
`compute-domain-default-channel.nvidia.com`. A manifest for the other
configuration stays Pending.

Don't mix the two. The channel device
`/dev/nvidia-caps-imex-channels/channel0` exists on DRA nodes too, but the
host IMEX service is off. A Pod there that uses that channel instead of
claiming a `ComputeDomain` channel gets no multi-node NVLink, and NCCL fails
with `Cuda failure 801 'operation not supported'`.

## Choose a scheduler

| Scheduler | Workload API | Segment expression | Static IMEX | DRA | Runbook |
| --- | --- | --- | --- | --- | --- |
| Kueue 0.21.2 | Indexed `batch/v1` Job | One multi-layer TAS annotation: 32 at GPU cluster, 16 at rack | Yes | Yes, with two alpha feature gates | [Kueue](kueue/README.md) |
| KAI 0.22.0 | PyTorchJob or LeaderWorkerSet | Automatic controller segments | Yes | Yes | [KAI](kai/README.md) |
| KAI 0.22.0 | Two Indexed Jobs plus PodGroup | Explicit root and two leaf subgroups | Yes | Yes | [KAI](kai/README.md#native-indexed-jobs-with-an-explicit-podgroup) |
| Volcano 1.16.1 | Volcano Job | Job-level GPU cluster constraint plus `partitionPolicy` 2 x 16 | Yes | No; see [Volcano](volcano/README.md#dra-is-not-supported) | [Volcano](volcano/README.md) |
| NVIDIA Run:ai 3.0.33 | PyTorchJob | Same annotations as KAI, which Run:ai includes | Yes | Yes | [Run:ai](runai/README.md) |
| Soperator / Slurm | `sbatch` script or `srun` command | `--segment=16` with block rank distribution | Not covered | Not covered | [Soperator](soperator/README.md) |

The Soperator runbook submits a Slurm job. How the Slurm worker Pods get their
devices depends on the Soperator deployment and is outside this guide.

These are the latest stable releases as of December 2026. The schedulers were
tested on Kubernetes 1.37.4. Kueue 0.21 is built against Kubernetes 1.37, and
LeaderWorkerSet 1.1 and Run:ai 3.0 list it as supported. KAI 0.22 and
Volcano 1.16 list support only up to Kubernetes 1.36.

Each directory contains only the manifests or batch file needed for that
scheduler and a README with submission commands. Do not apply configurations
for several Kubernetes schedulers to the same test workload; choose one
runbook and run one 128-GPU example at a time.

## Segments, ranks, and what to verify

For Kubernetes, TAS schedules Pods and `torchrun` assigns process ranks. The
two line up because every workload controller exposes a stable node index and
the shared launcher uses it as `--node_rank`. Four local processes then turn
node ranks 0-15 into global ranks 0-63 and node ranks 16-31 into global ranks
64-127. For Slurm, block task distribution starts four native tasks per node;
the Enroot PyTorch hook maps Slurm process and local IDs to the equivalent
PyTorch rank environment.

Gang admission is also essential. Starting only part of a 32-node job would
leave nonzero ranks waiting for a rendezvous that cannot complete. All examples
therefore require the full 32-Pod workload, or both 16-Pod subgroups, before
useful work starts.

Finally, a request for two logical 16-Pod segments does not universally mean
two distinct rack label values. On the two-rack test cluster, a rack has fewer
than 32 eligible four-GPU nodes, so both complete segments cannot fit in one
rack. On a different topology, verify the assigned
`nvl-instance-group-id` values and use a scheduler-specific distinct-domain
mechanism.

## Before submitting

Confirm all of the following:

- provisioned mk8s cluster with [Nebius recipe](https://github.com/nebius/nebius-solutions-library/tree/main/k8s-training) with at least 2 GB300 racks;
- both racks are a part of the same expected `gpu-cluster-id`;
- the scheduler/controller versions match the chosen runbook;
- the `hf-token` Secret exists for Kubernetes, or `HF_TOKEN` is exported before
  Slurm submission.

For static IMEX, also confirm:

- the NVIDIA device plugin advertises four allocatable GPUs per selected node;
- an unprivileged GPU Pod gets the InfiniBand and IMEX channel devices:

  ```bash
  kubectl run tas-device-check --restart=Never --image=ubuntu:24.04 \
    --overrides='{"spec":{"containers":[{"name":"tas-device-check",
      "image":"ubuntu:24.04",
      "command":["ls","/dev/infiniband","/dev/nvidia-caps-imex-channels"],
      "env":[{"name":"NVIDIA_IMEX_CHANNELS","value":"0"}],
      "resources":{"limits":{"nvidia.com/gpu":"4"}}}]}}'
  kubectl wait --for=jsonpath='{.status.phase}'=Succeeded \
    pod/tas-device-check --timeout=120s
  kubectl logs tas-device-check
  kubectl delete pod tas-device-check
  ```

  It must list `rdma_cm`, `uverbs0` to `uverbs4`, and `channel0`;
- the host IMEX service is active. The channel path alone is not enough: DRA
  nodes have it too, with the service off. Check one node per rack:

  ```bash
  kubectl debug node/<node-name> --profile=sysadmin --image=busybox:1.36.1 \
    -q --attach -- chroot /host systemctl is-active nvidia-imex
  ```

  It must print `active`. Delete the `node-debugger-*` Pod afterwards.

For DRA, also confirm:

- the three device classes from [Static IMEX or DRA](#static-imex-or-dra)
  exist;
- every selected node publishes four GPUs and four InfiniBand devices:

  ```bash
  kubectl get resourceslices \
    -o 'custom-columns=NODE:.spec.nodeName,DRIVER:.spec.driver,DEVICES:.spec.devices[*].name'
  ```

  Expect `gpu-0` to `gpu-3` from `gpu.nvidia.com` and four `pci-*` devices
  from `dra.net`. `dra.net` also lists a `net-*` device for the
  `cilium_vxlan` interface, which the workloads don't use.

Then continue with the [Kueue](kueue/README.md), [KAI](kai/README.md),
[Volcano](volcano/README.md), [Run:ai](runai/README.md), or
[Soperator](soperator/README.md) runbook.

## Clean up

Each Kubernetes runbook ends with cleanup steps of increasing scope:

- **Clean up the example** deletes only what the example created: its
  namespace, workload, and inputs, and its own `Topology` and queue objects.
- **Uninstall** removes the scheduler and the other components the runbook
  installed, from the whole cluster. Skip it, or parts of it, if other
  workloads use those components.
- **Remove cluster-wide leftovers (dedicated clusters only)** deletes the CRDs
  and other cluster-scoped objects that Helm keeps. Deleting a CRD deletes
  every custom resource of that kind in all namespaces, and the Run:ai steps
  also clear finalizers by hand. Run these steps only on a cluster dedicated to
  these examples.
