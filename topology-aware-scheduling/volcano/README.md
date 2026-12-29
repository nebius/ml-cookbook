# Volcano

This example uses one 32-replica Volcano task. A job-level hard topology
constraint keeps every Pod in one `gpu-cluster-id`; the task's
`partitionPolicy` divides task indices into two 16-Pod partitions and places
each partition at the rack (`nvl-instance-group-id`) tier.

This runbook covers static IMEX node groups only. Volcano 1.16.1 can't place
this workload on DRA node groups; see [DRA is not supported](#dra-is-not-supported).

## Requirements

- 32 schedulable nodes labeled
  `node.kubernetes.io/instance-type=gpu-gb300`, all in the intended
  `gpu-cluster-id`, with two usable `nvl-instance-group-id` rack domains;
- at least 4 allocatable `nvidia.com/gpu`, 108 allocatable CPUs, and 720 GiB of
  allocatable memory on every selected node;
- the Nebius NVIDIA device plugin and rack-local static IMEX, with the
  InfiniBand and IMEX channel devices that
  [Before submitting](../README.md#before-submitting) checks for;
- permission to run Pods with the `IPC_LOCK` capability;
- network access to pull `nvcr.io/nvidia/nemo:26.06` and download the Hugging
  Face model.

The workload requests and limits exactly four GPUs per Pod. CPU and memory are
Burstable: each Pod requests 108 CPUs and 720 GiB and is limited to 112 CPUs
and 760 GiB. Adjust the resource values in `10-training.yaml` if the VM shape
differs.

## Install Volcano 1.16

Run this from the `volcano` directory. `helm-values.yaml` enables the
`network-topology-aware` scheduler plugin and configures HyperNode discovery
from the Nebius GPU-cluster, NVLink rack, and hostname labels.

```bash
helm repo add volcano-sh https://volcano-sh.github.io/helm-charts --force-update
helm repo update volcano-sh
helm install volcano volcano-sh/volcano \
  --version 1.16.1 \
  --namespace volcano-system \
  --create-namespace \
  --values helm-values.yaml \
  --wait \
  --timeout 10m
kubectl -n volcano-system wait deployment \
  --all \
  --for=condition=Available \
  --timeout=5m
kubectl -n volcano-system get deployments,pods
kubectl get hypernodes.topology.volcano.sh \
  -l volcano.sh/network-topology-source=label \
  -o wide
```

Expect one HyperNode per rack and one for the GPU cluster. If there are none,
check the controller log for `failed to parse config`. The chart passes
`controller_config_override` through `toYaml`, so it must be a YAML map; a
block string reaches the controller as an unparsable nested string.

The generated `spec.tierName` values must include
`topology.nebius.com/gpu-cluster-id` and
`topology.nebius.com/nvl-instance-group-id`. The `highestTierName` fields in
`10-training.yaml` resolve against those exact names. If a tier name is
missing or mismatched, Volcano cannot enforce that named boundary.

## Verify the cluster prerequisites

Run these checks after installation:

```bash
kubectl get crd \
  jobs.batch.volcano.sh \
  queues.scheduling.volcano.sh \
  podgroups.scheduling.volcano.sh \
  hypernodes.topology.volcano.sh
kubectl -n volcano-system get deployments,pods
kubectl get hypernodes.topology.volcano.sh
kubectl get nodes -l node.kubernetes.io/instance-type=gpu-gb300 \
  -L topology.nebius.com/gpu-cluster-id \
  -L topology.nebius.com/nvl-instance-group-id \
  -L kubernetes.io/hostname
kubectl get nodes -l node.kubernetes.io/instance-type=gpu-gb300 \
  -o 'custom-columns=NAME:.metadata.name,GPUS:.status.allocatable.nvidia\.com/gpu,CPU:.status.allocatable.cpu,MEMORY:.status.allocatable.memory'
```

Every eligible node must have both Nebius topology labels, and the
device-plugin check must report at least four GPUs per node.

## Configure the queue and run the workload

Run the commands below from this directory. `00-config.yaml` creates the
dedicated workload namespace and the Volcano Queue used by the Job.

```bash
kubectl apply -f 00-config.yaml
kubectl get queues.scheduling.volcano.sh gb300-tas-volcano
kubectl -n tas-volcano create secret generic hf-token \
  --from-literal=HF_TOKEN='...'
kubectl -n tas-volcano apply -f ../common/megatron-scripts.yaml
kubectl apply -f 10-training.yaml
```

## Inspect placement

Inspect the Volcano Job, generated PodGroup, and actual placement:

```bash
kubectl -n tas-volcano get vcjob,podgroup,pods -o wide
kubectl -n tas-volcano get vcjob megatron-tas-volcano -o yaml
kubectl -n tas-volcano get podgroup -o yaml
kubectl -n tas-volcano get pods \
  -l volcano.sh/job-name=megatron-tas-volcano \
  -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName,PHASE:.status.phase
kubectl get nodes \
  -L topology.nebius.com/gpu-cluster-id \
  -L topology.nebius.com/nvl-instance-group-id
kubectl -n tas-volcano logs -f megatron-tas-volcano-trainer-0 \
  --all-containers=true
```

`minPartitions: 2` requires two complete logical partitions, but it does not
itself require two different rack label values. The current rack sizes cannot
fit both 16-Pod partitions in one rack; verify the Pod-to-node labels before
relying on the result on any other topology.

## DRA is not supported

On DRA node groups, Volcano 1.16.1 keeps this Job Pending. The scheduler logs
repeat this for one Pod of each partition:

```text
Reserve plugin DynamicResources failed for pod tas-volcano/megatron-tas-volcano-trainer-16: claim allocation not found for node
Failed to recover operations ... allocation has been rolled back
```

To choose a rack for a partition, Volcano places the partition on each
candidate rack in turn and discards each trial. It then replays the best trial
without filtering the nodes again. The DRA plugin keeps device allocations
only for the nodes it filtered last, so replaying a trial on any other rack
fails.

Three controls on a two-rack DRA cluster isolated the cause:

| Job | Result |
| --- | --- |
| Same partitions, DRA claims removed | Placed: two racks, 16 Pods each |
| DRA claims, `partitionPolicy` removed | Placed in one GPU cluster, without rack segments |
| DRA claims, partition `networkTopology` set to `soft` | Pending, same error |

Use Kueue, KAI, or Run:ai for DRA node groups. Volcano's DRA support needs no
extra settings in 1.16: the scheduler handles claims by default, and placing a
Job without partitions on DRA nodes works.

## Why this does not use Volcano's PyTorch plugin

The PyTorch plugin is useful for its conventional one-Master-plus-N-Worker
layout, but that layout does not model this exact 32-node segmentation. The
plugin generates a one-replica `master` task for rank 0 and a 31-replica
`worker` task for ranks 1-31. Volcano's `partitionPolicy` belongs to one task,
and the generated subgroup identity includes both task name and partition.
Consequently, the 31-Worker task cannot be divided into two complete
16-replica partitions (`31 != 2 x 16`), while the Master cannot join a Worker
partition.

The plugin also injects one process-level `RANK` and `WORLD_SIZE` per Pod. This
workload deliberately runs four local GPU processes per Pod with `torchrun`,
so `VC_TASK_INDEX` is the node rank and the global rank count remains 128.
Using one `trainer` task makes both the topology partition and the rank mapping
unambiguous.

## Clean up the example

Delete the workload and its inputs when finished. This does not uninstall
Volcano.

```bash
kubectl delete -f 10-training.yaml --ignore-not-found
kubectl -n tas-volcano delete configmap megatron-tas-scripts --ignore-not-found
kubectl -n tas-volcano delete secret hf-token --ignore-not-found
kubectl delete -f 00-config.yaml --ignore-not-found
```

## Uninstall Volcano

Uninstall Volcano only if nothing else in the cluster uses it.

```bash
helm uninstall volcano --namespace volcano-system
kubectl delete namespace volcano-system
```

### Remove cluster-wide leftovers (dedicated clusters only)

> [!WARNING]
> Deleting a CRD deletes every custom resource of that kind in all namespaces.
> Run this only on a cluster dedicated to these examples. On a shared cluster,
> leave it to the cluster's administrators.

Helm keeps Volcano's CRDs, with the generated HyperNodes and the `default` and
`root` queues:

```bash
kubectl get crd -o name | grep '\.volcano\.sh$' | xargs kubectl delete
```

References: [Volcano installation](https://volcano.sh/docs/gettingstarted/installation/),
[Volcano 1.16 release](https://volcano.sh/blog/volcano-1.16.0-release/),
[network-topology-aware scheduling and discovery](https://volcano.sh/docs/v1.16.0/keyfeatures/networktopologyaware/),
[network topology design](https://github.com/volcano-sh/volcano/blob/v1.16.1/docs/design/Network%20Topology%20Aware%20Scheduling.md),
and [PyTorch plugin](https://volcano.sh/docs/v1.16.0/userguide/user_guide_how_to_use_pytorch_plugin/).
