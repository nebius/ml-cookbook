# Kueue

This example uses Kueue 0.21 multi-layer TAS with a native Indexed Job. Kueue
admits the complete 32-Pod workload into one `gpu-cluster-id` and divides it
into two 16-Pod `nvl-instance-group-id` slices.

There are two variants with the same placement. Pick the one that matches your
node group; see [Static IMEX or DRA](../README.md#static-imex-or-dra).

| | Static IMEX | DRA |
| --- | --- | --- |
| Helm values | `helm-values.yaml`, plus `helm-values-rdma.yaml` for the [unprivileged option](../common/README.md#optional-static-imex-without-privileged) | `helm-values.yaml` and `helm-values-dra.yaml` |
| Workload | `10-training.yaml` | `../common/dra-devices.yaml`, then `10-training-dra.yaml` |

## Requirements

- Kueue 0.21 with the `batch/job` integration. The `TopologyAwareScheduling`
  and `TASMultiLayerTopology` feature gates are on by default;
- 32 schedulable nodes labeled
  `node.kubernetes.io/instance-type=gpu-gb300`, all in the intended
  `topology.nebius.com/gpu-cluster-id`, with two usable
  `topology.nebius.com/nvl-instance-group-id` rack domains;
- 108 allocatable CPUs and 720 GiB of allocatable memory on every selected
  node;
- network access to pull `nvcr.io/nvidia/nemo:26.06` and download the Hugging
  Face model.

For static IMEX, also:

- at least 4 allocatable `nvidia.com/gpu` per node from the Nebius NVIDIA
  device plugin;
- rack-local static IMEX and the host paths `/dev/infiniband` and
  `/dev/nvidia-caps-imex-channels`;
- permission to run privileged Pods. To run without `privileged`, see
  [Optional: static IMEX without privileged](../common/README.md#optional-static-imex-without-privileged).

For DRA, also:

- the NVIDIA DRA driver and Nebius DRANet, with the device classes
  `gpu.nvidia.com`, `ib.networking.nebius.ai`, and
  `compute-domain-default-channel.nvidia.com`;
- the alpha feature gates that `helm-values-dra.yaml` turns on.
  `KueueDRAExcludeDeviceClasses` lets the InfiniBand and IMEX channel requests
  through without quota; without it Kueue doesn't admit a workload that
  requests a device class with no quota mapping. `KueueDRADeviceFeasibility`
  makes TAS place Pods only on nodes with the requested devices free; without
  it TAS places them by CPU and memory alone.

Each Pod gets four GPUs. CPU and memory are Burstable: each Pod requests 108
CPUs and 720 GiB and is limited to 112 CPUs and 760 GiB. Adjust both the Pod
resources in the training manifest and the matching ClusterQueue quotas in
`00-config.yaml` if the VM shape differs.

## Install Kueue 0.21

Run this from the `kueue` directory. `helm-values.yaml` enables the native Job
integration and the all-or-nothing Pod readiness policy used by this workload.

For static IMEX:

```bash
helm install kueue oci://registry.k8s.io/kueue/charts/kueue \
  --version 0.21.2 \
  --namespace kueue-system \
  --create-namespace \
  --values helm-values.yaml \
  --wait \
  --timeout 5m
```

If the Pods request `rdma/ib`, as in
[Optional: static IMEX without privileged](../common/README.md#optional-static-imex-without-privileged),
add `--values helm-values-rdma.yaml`. It leaves `rdma/` resources out of
quota; without it, Kueue rejects the workload with
`resource rdma/ib unavailable in ClusterQueue`.

For DRA, add `helm-values-dra.yaml`. It enables the two alpha gates, charges
`gpu.nvidia.com` claims to the `nvidia.com/gpu` quota, and leaves the
InfiniBand and IMEX channel classes out of quota:

```bash
helm install kueue oci://registry.k8s.io/kueue/charts/kueue \
  --version 0.21.2 \
  --namespace kueue-system \
  --create-namespace \
  --values helm-values.yaml \
  --values helm-values-dra.yaml \
  --wait \
  --timeout 5m
```

Then wait for the controller:

```bash
kubectl wait deployment/kueue-controller-manager \
  --namespace kueue-system \
  --for=condition=Available \
  --timeout=5m
```

The first start generates webhook certificates and takes about two minutes.

## Verify the cluster prerequisites

Run these checks before creating the example queue. `Topology`,
`ResourceFlavor`, and `ClusterQueue` use the `v1beta2` API in these manifests.

```bash
kubectl get crd \
  topologies.kueue.x-k8s.io \
  resourceflavors.kueue.x-k8s.io \
  clusterqueues.kueue.x-k8s.io \
  localqueues.kueue.x-k8s.io
kubectl -n kueue-system get deployments,pods
kubectl get nodes -l node.kubernetes.io/instance-type=gpu-gb300 \
  -L topology.nebius.com/gpu-cluster-id \
  -L topology.nebius.com/nvl-instance-group-id
kubectl get nodes -l node.kubernetes.io/instance-type=gpu-gb300 \
  -o 'custom-columns=NAME:.metadata.name,GPUS:.status.allocatable.nvidia\.com/gpu,CPU:.status.allocatable.cpu,MEMORY:.status.allocatable.memory'
```

Every eligible node must have both Nebius topology labels. For static IMEX,
`GPUS` must be at least 4 on every node. For DRA it is `<none>`; run the DRA
checks in [Before submitting](../README.md#before-submitting) instead.

## Configure TAS and run the workload

Run the commands below from this directory. `00-config.yaml` creates the
workload namespace, the three-level Nebius `Topology`, a topology-backed
GB300 `ResourceFlavor`, a ClusterQueue with quota for all 32 Pods, and the
namespaced LocalQueue referenced by the Job. Both variants use it.

```bash
kubectl apply -f 00-config.yaml
kubectl get topologies.kueue.x-k8s.io nebius-gb300-kueue
kubectl get resourceflavors.kueue.x-k8s.io gb300-kueue
kubectl get clusterqueues.kueue.x-k8s.io gb300-tas-kueue
kubectl -n tas-kueue get localqueues.kueue.x-k8s.io gb300
```

Create the workload inputs:

```bash
kubectl -n tas-kueue create secret generic hf-token \
  --from-literal=HF_TOKEN='...'
kubectl -n tas-kueue apply -f ../common/megatron-scripts.yaml
```

Submit the static IMEX workload:

```bash
kubectl apply -f 10-training.yaml
```

Or create the DRA claim templates and IMEX domain, then submit the DRA
workload:

```bash
kubectl -n tas-kueue apply -f ../common/dra-devices.yaml
kubectl apply -f 10-training-dra.yaml
```

## Inspect placement

Inspect Kueue's authoritative topology assignment and the resulting Pods:

```bash
kubectl -n tas-kueue get workloads.kueue.x-k8s.io
kubectl -n tas-kueue get workloads.kueue.x-k8s.io -o yaml
kubectl -n tas-kueue get pods \
  -l batch.kubernetes.io/job-name=megatron-tas-kueue \
  -o 'custom-columns=INDEX:.metadata.labels.batch\.kubernetes\.io/job-completion-index,NODE:.spec.nodeName,PHASE:.status.phase'
kubectl get nodes \
  -L topology.nebius.com/gpu-cluster-id \
  -L topology.nebius.com/nvl-instance-group-id
kubectl -n tas-kueue logs -f \
  -l batch.kubernetes.io/job-name=megatron-tas-kueue,batch.kubernetes.io/job-completion-index=0 \
  --all-containers=true \
  --max-log-requests=1
```

For DRA, also check the IMEX daemons. The `ComputeDomain` status reads `Ready`
even when no daemon runs, so count Ready daemons per NVLink clique instead.
Expect two lines, 16 Ready daemons each:

```bash
kubectl -n tas-kueue get computedomains.resource.nvidia.com megatron-tas \
  -o jsonpath='{range .status.nodes[*]}{.cliqueID} {.status}{"\n"}{end}' |
  sort | uniq -c
```

The current two-rack test topology cannot fit both 16-Pod slices in one rack.
Still verify the assigned rack labels rather than assuming that two logical
slices always imply two distinct topology domains.

## Clean up the example

Delete the workload and its namespaced inputs when finished. This does not
uninstall Kueue.

```bash
kubectl delete -f 10-training.yaml --ignore-not-found
kubectl delete -f 10-training-dra.yaml --ignore-not-found
kubectl -n tas-kueue delete -f ../common/dra-devices.yaml --ignore-not-found
kubectl -n tas-kueue delete configmap megatron-tas-scripts --ignore-not-found
kubectl -n tas-kueue delete secret hf-token --ignore-not-found
kubectl delete -f 00-config.yaml --ignore-not-found
```

## Uninstall Kueue

```bash
helm uninstall kueue --namespace kueue-system
kubectl delete namespace kueue-system
```

References: [Kueue installation](https://kueue.sigs.k8s.io/docs/installation/),
[topology-aware scheduling](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/),
[dynamic resource allocation](https://kueue.sigs.k8s.io/docs/concepts/dynamic_resource_allocation/),
and [all-or-nothing startup policy](https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/).
