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

## Optional: static IMEX without privileged

The static IMEX manifests run `privileged` because they mount
`/dev/infiniband` and `/dev/nvidia-caps-imex-channels` from the host. Without
`privileged`, the files appear in the container but its device cgroup denies
opening them. To drop `privileged`, let device plugins add the devices instead:

- InfiniBand: the [RDMA shared device plugin](https://github.com/Mellanox/k8s-rdma-shared-dev-plugin)
  advertises `rdma/ib` on each node. A Pod that requests one unit gets
  `rdma_cm` and the `uverbs` and `umad` devices of all four InfiniBand HCAs.
  A unit is a share of the HCAs, not one HCA, so requesting more gives the Pod
  nothing extra.
- IMEX: the environment variable `NVIDIA_IMEX_CHANNELS=0` asks the NVIDIA
  container toolkit to add `channel0` to a container that requests GPUs.

The Pods keep `IPC_LOCK`. Their locked-memory limit is 8 MiB, and without the
capability NCCL fails with `Call to ibv_reg_mr failed`. The plugin itself still
runs `privileged`, but as one DaemonSet in `kube-system` rather than in every
training Pod.

On Nebius node groups, the NVIDIA device plugin also adds `rdma_cm` and every
`uverbs` device to GPU Pods, because it runs with `MOFED_ENABLED=true`. The RDMA
plugin makes InfiniBand an explicit request that doesn't depend on that
setting.

### Install the RDMA shared device plugin

[`rdma-shared-device-plugin.yaml`](rdma-shared-device-plugin.yaml) runs release
v1.5.4 on the GB300 nodes. It selects HCAs by the `infiniband` link type, so the
node's Ethernet NIC is left out. From a runbook directory:

```bash
kubectl apply -f ../common/rdma-shared-device-plugin.yaml
kubectl -n kube-system rollout status daemonset/rdma-shared-dp-ds --timeout=5m
kubectl get nodes -l node.kubernetes.io/instance-type=gpu-gb300 \
  -o 'custom-columns=NAME:.metadata.name,RDMA:.status.allocatable.rdma/ib'
```

Every GB300 node must show `64`, the number of Pods that can share its HCAs. If
the NVIDIA Network Operator in your cluster runs this plugin through
`rdmaSharedDevicePlugin` in its `NicClusterPolicy`, use that instead with the
same selector. Don't run both.

Check that an unprivileged GPU Pod gets the devices:

```bash
kubectl run tas-device-check --restart=Never --image=ubuntu:24.04 \
  --overrides='{"spec":{"containers":[{"name":"tas-device-check",
    "image":"ubuntu:24.04",
    "command":["ls","/dev/infiniband","/dev/nvidia-caps-imex-channels"],
    "env":[{"name":"NVIDIA_IMEX_CHANNELS","value":"0"}],
    "resources":{"limits":{"nvidia.com/gpu":"4","rdma/ib":"1"}}}]}}'
kubectl wait --for=jsonpath='{.status.phase}'=Succeeded \
  pod/tas-device-check --timeout=120s
kubectl logs tas-device-check
kubectl delete pod tas-device-check
```

It must list `rdma_cm`, `umad0` to `umad3`, `uverbs0` to `uverbs3`, and
`channel0`. On Nebius it also lists `uverbs4`, the Ethernet NIC's device, added
by the NVIDIA device plugin. NCCL doesn't use it.

### Change the manifest

Make these changes to each Pod template of the static IMEX manifest you run.
The Kueue, Volcano, and KAI PyTorchJob examples have one template; the KAI
LeaderWorkerSet and Indexed Job examples have two.

1. In `securityContext`, delete `privileged: true` and `SYS_RESOURCE`.
2. Delete the `infiniband` and `imex-channels` entries from `volumeMounts` and
   `volumes`.
3. Add `rdma/ib: "1"` to `resources.requests` and `resources.limits`.
4. Add the `NVIDIA_IMEX_CHANNELS` variable.

The changed parts of the container:

```yaml
env:
  # ... the existing variables ...
  - name: NVIDIA_IMEX_CHANNELS
    value: "0"
resources:
  requests:
    nvidia.com/gpu: "4"
    rdma/ib: "1"
    # ... cpu and memory unchanged ...
  limits:
    nvidia.com/gpu: "4"
    rdma/ib: "1"
    # ... cpu and memory unchanged ...
securityContext:
  runAsUser: 0
  capabilities:
    add:
      - IPC_LOCK
volumeMounts:
  - name: scripts
    mountPath: /opt/tas
    readOnly: true
  - name: dshm
    mountPath: /dev/shm
```

Kueue rejects a workload that requests a resource its ClusterQueue doesn't
cover, with `resource rdma/ib unavailable in ClusterQueue`. Install Kueue with
[`helm-values-rdma.yaml`](../kueue/helm-values-rdma.yaml) as well, which leaves
`rdma/` resources out of quota. Volcano and KAI need no change.

### Remove the plugin

```bash
kubectl delete -f ../common/rdma-shared-device-plugin.yaml
```

Nodes keep reporting `rdma/ib`, at `0` after about five minutes, until the
kubelet restarts.

## DRA devices

`dra-devices.yaml` is for the `*-dra.yaml` manifests. It holds a
`ResourceClaimTemplate` that gives each Pod the node's four GPUs and four
InfiniBand interfaces, and a `ComputeDomain` for IMEX. Apply it to the workload
namespace before the DRA workload:

```bash
kubectl -n <workload-namespace> apply -f ../common/dra-devices.yaml
```

A DRA manifest differs from its static IMEX twin only in device access. It
drops the `nvidia.com/gpu` requests, `privileged`, `SYS_RESOURCE`, and the
`/dev/infiniband` and `/dev/nvidia-caps-imex-channels` host paths, and adds the
`devices` and `imex-channel` claims. Keep the pairs in sync when you edit a
manifest.

The DRA manifests never name the `ComputeDomain` itself. The NVIDIA DRA driver
creates a `ResourceClaimTemplate` called `megatron-tas-imex-channel` from it, and
each Pod claims that template as `imex-channel`. That claim is what puts the Pod
in the IMEX domain. To rename the template, change
`spec.channel.resourceClaimTemplate.name` and the claim in every DRA manifest
together.

One `ComputeDomain` serves both racks: its IMEX daemons connect only to nodes
in the same NVLink domain. Jobs can reuse it one after another.
