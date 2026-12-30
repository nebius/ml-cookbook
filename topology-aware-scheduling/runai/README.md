# NVIDIA Run:ai

NVIDIA Run:ai 3.0 is [open source](https://github.com/dsx-ai-factory/run-ai)
under Apache-2.0. Its scheduler is KAI, so this example is the KAI PyTorchJob
with Run:ai names: the same `kai.scheduler/topology` and segment annotations,
submitted with `kubectl` into a Run:ai project namespace. Run:ai admits the
complete 32-Pod job into one `gpu-cluster-id` and places each 16-Pod segment
in one rack.

There are two variants with the same placement. Pick the one that matches your
node group; see [Static IMEX or DRA](../README.md#static-imex-or-dra).

| Static IMEX | DRA |
| --- | --- |
| `10-pytorchjob.yaml` | `../common/dra-devices.yaml`, then `10-pytorchjob-dra.yaml` |

Both manifests are copies of the PyTorchJob manifests in the
[KAI example](../kai/README.md). They differ only in object names and the
labels and rendezvous address derived from them, the namespace, the queue label
(`runai/queue`), the topology annotation, and the scheduler name. When you edit
one, make the same change in `../kai/`.

## Requirements

- Kubernetes 1.35-1.37;
- 32 schedulable nodes labeled
  `node.kubernetes.io/instance-type=gpu-gb300`, all in the intended
  `topology.nebius.com/gpu-cluster-id`, with two usable
  `topology.nebius.com/nvl-instance-group-id` rack domains;
- 108 allocatable CPUs and 720 GiB of allocatable memory on every selected
  node;
- CPU nodes for Run:ai's own services. Run:ai asks for at least 10 CPUs and
  12 GB for the control plane plus 10 CPUs and 20 GB for the cluster services,
  and a default storage class;
- a domain name for the control plane, a TLS certificate for it, and an
  ingress controller. See Run:ai's
  [preparations](https://github.com/dsx-ai-factory/run-ai/blob/3.0.33/docs/installation-and-configuration/installation/install-using-helm/preparations.md).
  For a short test without them, see
  [Test-only setup without a domain](#test-only-setup-without-a-domain);
- network access to pull `nvcr.io/nvidia/nemo:26.06` and download the Hugging
  Face model.

For static IMEX, also: four allocatable `nvidia.com/gpu` per node from the
Nebius NVIDIA device plugin, rack-local static IMEX with the InfiniBand and
IMEX channel devices that [Before submitting](../README.md#before-submitting)
checks for, and permission to run Pods with the `IPC_LOCK` capability.

For DRA, also: the NVIDIA DRA driver and Nebius DRANet, with the device classes
`gpu.nvidia.com`, `ib.networking.nebius.ai`, and
`compute-domain-default-channel.nvidia.com`. Run:ai 3.0 lists DRA driver
releases 25.8-25.12; Nebius DRA node groups run `dra-driver-nvidia-gpu`
0.4.1, which is outside that list. This example was run with 0.4.1.

Run:ai includes KAI Scheduler. Uninstall a standalone KAI first:

```bash
helm uninstall kai-scheduler --namespace kai-scheduler
```

## Install the prerequisites

Run:ai needs the Prometheus Operator and an NVIDIA DCGM exporter. Run:ai's
documentation installs the exporter with the NVIDIA GPU Operator. Nebius
node groups don't use the GPU Operator, so install NVIDIA's standalone exporter
chart instead. Without an exporter, the Run:ai cluster stays unreconciled with
`could not find NVIDIA GPU Stack in the cluster`.

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add gpu-helm-charts https://nvidia.github.io/dcgm-exporter/helm-charts
helm repo update prometheus-community gpu-helm-charts
helm install prometheus prometheus-community/kube-prometheus-stack \
  --version 96.11.1 \
  --namespace monitoring \
  --create-namespace \
  --set grafana.enabled=false
helm install dcgm-exporter gpu-helm-charts/dcgm-exporter \
  --version 4.10.0 \
  --namespace gpu-operator \
  --create-namespace \
  --set-string 'nodeSelector.node\.kubernetes\.io/instance-type=gpu-gb300'
```

Install the Kubeflow Training Operator V1 for the `PyTorchJob` API:

```bash
kubectl apply --server-side -k \
  'github.com/kubeflow/training-operator.git/manifests/overlays/standalone?ref=v1.9.4'
kubectl -n kubeflow wait deployment/training-operator \
  --for=condition=Available \
  --timeout=5m
```

Label the CPU nodes for Run:ai's services:

```bash
kubectl label node <cpu-node> node-role.kubernetes.io/runai-system=true
```

Run:ai only prefers labeled nodes, so its services can still land on GB300
nodes and take CPU and memory the job needs. To require labeled nodes, as in
the tested setup, save this as `system-nodes.yaml` and add
`--values system-nodes.yaml` to both `helm upgrade -i` commands below:

```yaml
global:
  affinity:
    nodeAffinity:
      requiredDuringSchedulingIgnoredDuringExecution:
        nodeSelectorTerms:
          - matchExpressions:
              - key: node-role.kubernetes.io/runai-system
                operator: In
                values: ["true"]
```

The labeled nodes need room for about 60 Run:ai Pods. Two 4-vCPU, 16 GiB CPU
nodes that also run the cluster's system Pods are too small: half the control
plane stays Pending with `Insufficient cpu`. Use larger CPU nodes, or also
label a GPU node that the job doesn't need, one beyond the 16 per rack that
it takes.

## Install Run:ai 3.0

Prepare the domain, ingress controller, and TLS secrets as described in
Run:ai's [preparations](https://github.com/dsx-ai-factory/run-ai/blob/3.0.33/docs/installation-and-configuration/installation/install-using-helm/preparations.md).
Then install the control plane:

```bash
helm repo add runai https://helm.ngc.nvidia.com/nvidia/runai-oss --force-update
helm repo update runai
helm upgrade -i runai-backend runai/control-plane \
  --version 3.0.33 \
  --namespace runai-backend \
  --set global.domain=<DOMAIN> \
  --set global.ingress.ingressClass=<INGRESS_CLASS> \
  --set tenantsManager.config.adminUsername=<ADMIN_EMAIL> \
  --set tenantsManager.config.adminPassword='<ADMIN_PASSWORD>'
```

Add `--set global.customCA.enabled=true` if a private CA signed the
certificate. Open `https://<DOMAIN>`, sign in, and add a cluster. The wizard
prints a `helm upgrade -i runai-cluster ...` command; run it within two hours,
before its bootstrap token expires. If you have no wildcard certificate for
`*.<DOMAIN>`, add `--set clusterConfig.global.subdomainSupport=false`.

Wait until the cluster reports `Available`:

```bash
kubectl -n runai get runaiconfig runai \
  -o jsonpath='{range .status.conditions[*]}{.type}={.status}{"\n"}{end}'
```

### Test-only setup without a domain

The example was tested without a DNS record, a load balancer, or a public
certificate. The control plane used the in-cluster DNS name of the ingress
controller's Service as its domain and was reached through
`kubectl port-forward`. Use this only for short tests: browsers can't reach the
UI, the certificate comes from a throwaway CA, and you register the cluster
through the API instead of the wizard.

Install HAProxy with a ClusterIP Service named `runai`, so the domain is
`runai.haproxy-controller.svc.cluster.local`:

```bash
DOMAIN=runai.haproxy-controller.svc.cluster.local
helm repo add haproxytech https://haproxytech.github.io/helm-charts
helm repo update haproxytech
helm install haproxy haproxytech/kubernetes-ingress \
  --version 1.58.3 \
  --namespace haproxy-controller \
  --create-namespace \
  --set fullnameOverride=runai \
  --set controller.ingressClass=haproxy \
  --set controller.service.type=ClusterIP \
  --set-string controller.config.ssl-redirect-port=443 \
  --set-string 'controller.nodeSelector.node-role\.kubernetes\.io/runai-system=true'
```

Create a CA and a certificate for the domain, both valid for 30 days, and store
them in the secrets Run:ai reads:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj /CN=runai-test-ca \
  -keyout ca.key -out ca.crt
openssl req -newkey rsa:2048 -nodes -subj /CN=runai -keyout tls.key -out tls.csr
openssl x509 -req -in tls.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 30 \
  -extfile <(printf 'subjectAltName=DNS:%s,DNS:*.%s' "$DOMAIN" "$DOMAIN") \
  -out tls.crt
cat tls.crt ca.crt > full.crt
kubectl create namespace runai-backend
kubectl create namespace runai
kubectl -n runai-backend create secret tls runai-backend-tls \
  --cert full.crt --key tls.key
kubectl -n runai create secret tls runai-cluster-domain-tls-secret \
  --cert full.crt --key tls.key
for ns in runai-backend runai; do
  kubectl -n "$ns" create secret generic runai-ca-cert \
    --from-file=runai-ca.pem=ca.crt
done
kubectl -n runai label secret runai-ca-cert \
  run.ai/cluster-wide=true run.ai/name=runai-ca-cert
```

Install the control plane with the command above, using `$DOMAIN` for
`<DOMAIN>` and `haproxy` for `<INGRESS_CLASS>`, and add
`--set global.customCA.enabled=true`.

Reach the API through a port-forward. Every `curl` call needs the CA and must
resolve the domain to the forwarded port:

```bash
kubectl -n haproxy-controller port-forward svc/runai 18443:443 &
RUNAI_URL=https://$DOMAIN:18443
read -rsp 'Run:ai admin password: ' RUNAI_PASSWORD; echo
curl_runai() {
  curl -fsS --cacert ca.crt --resolve "$DOMAIN:18443:127.0.0.1" \
    -H 'Content-Type: application/json' "$@"
}
TOKEN=$(jq -n --arg u '<ADMIN_EMAIL>' --arg p "$RUNAI_PASSWORD" \
    '{grantType: "password", username: $u, password: $p}' |
  curl_runai -X POST "$RUNAI_URL/api/v1/token" -d @- | jq -r .accessToken)
api() { curl_runai -H "Authorization: Bearer $TOKEN" "$@"; }
```

Register the cluster and install the cluster chart with its bootstrap token.
This replaces the wizard's command:

```bash
CLUSTER_ID=$(api -X POST "$RUNAI_URL/api/v1/clusters" \
  -d '{"name": "<CLUSTER_NAME>"}' | jq -r .uuid)
BOOTSTRAP_TOKEN=$(api \
  "$RUNAI_URL/api/v1/clusters/$CLUSTER_ID/cluster-install-info?version=3.0.33" |
  jq -r .bootstrapToken)
helm upgrade -i runai-cluster runai/runai-cluster \
  --version 3.0.33 \
  --namespace runai \
  --set controlPlane.url="$DOMAIN" \
  --set controlPlane.bootstrapToken="$BOOTSTRAP_TOKEN" \
  --set cluster.uid="$CLUSTER_ID" \
  --set cluster.url="$DOMAIN" \
  --set clusterConfig.global.ingress.ingressClass=haproxy \
  --set clusterConfig.global.subdomainSupport=false \
  --set global.customCA.enabled=true
```

Wait for `Available` as above. In the next section, keep this `RUNAI_URL`,
`TOKEN`, `api`, and `CLUSTER_ID` instead of defining them again.

## Configure topology and project

Run:ai keeps topologies, node pools, and projects in its control plane, not in
Kubernetes manifests. Create them in the UI or with the API. The API steps
below need `curl` and `jq`:

```bash
RUNAI_URL=https://<DOMAIN>
read -rsp 'Run:ai admin password: ' RUNAI_PASSWORD; echo
TOKEN=$(jq -n --arg u '<ADMIN_EMAIL>' --arg p "$RUNAI_PASSWORD" \
    '{grantType: "password", username: $u, password: $p}' |
  curl -fsS -X POST "$RUNAI_URL/api/v1/token" \
    -H 'Content-Type: application/json' -d @- | jq -r .accessToken)
api() {
  curl -fsS -H "Authorization: Bearer $TOKEN" \
    -H 'Content-Type: application/json' "$@"
}
CLUSTER_ID=$(api "$RUNAI_URL/api/v1/clusters" |
  jq -r '.[] | select(.name=="<CLUSTER_NAME>") | .uuid')
NODEPOOL_ID=$(api "$RUNAI_URL/api/v1/node-pools?filterBy=clusterId==$CLUSTER_ID" |
  jq -r '.nodepools[] | select(.name=="default") | .id')
```

Create the topology. Its levels match the KAI example:

```bash
TOPOLOGY_ID=$(api -X POST "$RUNAI_URL/api/v1/network-topologies" -d "{
  \"name\": \"nebius-gb300\",
  \"clusterId\": \"$CLUSTER_ID\",
  \"levels\": [
    \"topology.nebius.com/gpu-cluster-id\",
    \"topology.nebius.com/nvl-instance-group-id\",
    \"kubernetes.io/hostname\"
  ]
}" | jq -r .id)
```

Attach it to the node pool, then create a project with quota for 128 GPUs:

```bash
api -X PATCH "$RUNAI_URL/api/v1/node-pools/$NODEPOOL_ID" \
  -d "{\"networkTopologyId\": \"$TOPOLOGY_ID\"}"
api -X POST "$RUNAI_URL/api/v1/org-unit/projects" -d "{
  \"name\": \"gb300-tas\",
  \"clusterId\": \"$CLUSTER_ID\",
  \"resources\": [{
    \"nodePool\": {\"id\": \"$NODEPOOL_ID\"},
    \"gpu\": {\"deserved\": 128, \"limit\": 128}
  }]
}"
```

Leave out `overQuotaWeight` unless over-quota is on; otherwise the API
rejects the project.

Keep the node pool's NUMA-aware scheduling off, which is the default. It tries
to fit a Pod's GPUs, CPUs, and memory into one NUMA node, but these Pods take
all four GPUs of a node, which span both NUMA nodes. It also needs the NFD
topology updater and non-default kubelet Topology Manager, CPU manager, and
memory manager policies. The launcher binds each rank to its GPU's NUMA node
instead; see [NUMA binding](../common/README.md#numa-binding).

Run:ai creates the namespace `runai-gb300-tas` and the scheduler queue
`gb300-tas`, and makes the namespace use `runai-scheduler`. Check them:

```bash
kubectl get topologies.kai.scheduler nebius-gb300
kubectl get queues.scheduling.run.ai gb300-tas
kubectl get namespace runai-gb300-tas --show-labels
```

## Run the workload

Run the commands below from this directory. Create the workload inputs:

```bash
kubectl -n runai-gb300-tas create secret generic hf-token \
  --from-literal=HF_TOKEN='...'
kubectl -n runai-gb300-tas apply -f ../common/megatron-scripts.yaml
```

Submit the static IMEX workload:

```bash
kubectl apply -f 10-pytorchjob.yaml
```

Or create the DRA claim templates and IMEX domain, then submit the DRA
workload:

```bash
kubectl -n runai-gb300-tas apply -f ../common/dra-devices.yaml
kubectl apply -f 10-pytorchjob-dra.yaml
```

Run:ai adds a preferred workload-level topology constraint on its own, but
keeps the one a manifest sets, here `gpu-cluster-id`. It doesn't add segment
constraints to a `kubectl` workload, so the segment annotations in the
manifest are required. Run:ai's Multi-Node NVLink setting,
`GPUNetworkAccelerationEnabled`, creates ComputeDomains for workloads submitted
through Run:ai. The DRA example brings its own from `dra-devices.yaml`, and
was run with the setting off.

## Inspect placement

```bash
kubectl -n runai-gb300-tas get pytorchjobs,podgroups.scheduling.run.ai,pods -o wide
kubectl -n runai-gb300-tas get podgroups.scheduling.run.ai -o yaml
kubectl -n runai-gb300-tas get pods \
  -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName,PHASE:.status.phase
kubectl get nodes \
  -L topology.nebius.com/gpu-cluster-id \
  -L topology.nebius.com/nvl-instance-group-id
kubectl -n runai-gb300-tas logs -f \
  -l training.kubeflow.org/job-name=megatron-tas-runai,training.kubeflow.org/replica-index=0 \
  --all-containers=true \
  --max-log-requests=1
```

The PodGroup must show two `worker-*` subgroups of 16, each with a required
`nvl-instance-group-id` constraint. Workers 0-15 should be in one rack and
workers 16-31 in the other. The workload also appears in the Run:ai UI.

## Clean up the example

```bash
kubectl delete -f 10-pytorchjob.yaml --ignore-not-found
kubectl delete -f 10-pytorchjob-dra.yaml --ignore-not-found
kubectl -n runai-gb300-tas delete -f ../common/dra-devices.yaml --ignore-not-found
kubectl -n runai-gb300-tas delete configmap megatron-tas-scripts --ignore-not-found
kubectl -n runai-gb300-tas delete secret hf-token --ignore-not-found
```

Delete the project and topology in the UI, or with the API and the IDs from
[Configure topology and project](#configure-topology-and-project):

```bash
PROJECT_ID=$(api "$RUNAI_URL/api/v1/org-unit/projects" |
  jq -r '.projects[] | select(.name=="gb300-tas") | .id')
api -X DELETE "$RUNAI_URL/api/v1/org-unit/projects/$PROJECT_ID"
api -X PATCH "$RUNAI_URL/api/v1/node-pools/$NODEPOOL_ID" \
  -d '{"networkTopologyId": null}'
api -X DELETE "$RUNAI_URL/api/v1/network-topologies/$TOPOLOGY_ID"
```

Run:ai removes the `gb300-tas` queue but keeps the `runai-gb300-tas`
namespace.

## Uninstall Run:ai

Uninstall Run:ai only if nothing else in the cluster uses it. Remove the
cluster from the control plane, then uninstall both charts, as in Run:ai's
[uninstall guide](https://github.com/dsx-ai-factory/run-ai/blob/3.0.33/docs/installation-and-configuration/installation/install-using-helm/uninstall.md):

```bash
api -X DELETE "$RUNAI_URL/api/v1/clusters/$CLUSTER_ID"
helm uninstall runai-cluster --namespace runai
helm uninstall runai-backend --namespace runai-backend
```

This leaves Run:ai's webhooks, CRDs, custom resources with finalizers,
PriorityClasses, ClusterRoles, and namespaces in the cluster. The webhooks fail
closed and their Services are gone: until you remove them in
[Remove cluster-wide leftovers](#remove-cluster-wide-leftovers-dedicated-clusters-only),
Pods, Deployments, Jobs, and StatefulSets can't be created in namespaces
labeled `runai/queue`, such as `runai-gb300-tas`, and Run:ai objects can't be
created or deleted.

Remove the prerequisites that you installed for this example, and the node
labels. Skip any component that other workloads use. The Training Operator
manifests include its CRDs, so deleting them also deletes every `PyTorchJob` in
the cluster. Delete this release's Prometheus and Alertmanager objects while
the Prometheus Operator still runs. If Helm deletes them together with the
operator, their finalizers stay and the `monitoring` namespace never finishes
deleting:

```bash
kubectl delete -k \
  'github.com/kubeflow/training-operator.git/manifests/overlays/standalone?ref=v1.9.4'
helm uninstall dcgm-exporter --namespace gpu-operator
kubectl -n monitoring delete \
  prometheuses.monitoring.coreos.com,alertmanagers.monitoring.coreos.com \
  -l app.kubernetes.io/instance=prometheus
helm uninstall prometheus --namespace monitoring
kubectl -n kube-system delete service prometheus-kube-prometheus-kubelet
kubectl label node <cpu-node> node-role.kubernetes.io/runai-system-
```

The Prometheus Operator creates the kubelet Service in `kube-system` itself, so
Helm doesn't remove it.

If you created the `gpu-operator` and `monitoring` namespaces for this example,
delete them:

```bash
kubectl delete namespace gpu-operator monitoring
```

For the [test-only setup](#test-only-setup-without-a-domain), also stop the
port-forward and remove HAProxy:

```bash
kill %1
helm uninstall haproxy --namespace haproxy-controller
kubectl delete namespace haproxy-controller
```

### Remove cluster-wide leftovers (dedicated clusters only)

> [!WARNING]
> These steps delete CRDs, which deletes every custom resource of those kinds
> in all namespaces, and clear finalizers by hand. Run them only on a cluster
> dedicated to these examples. On a shared cluster, leave them to the
> cluster's administrators.

Remove Run:ai's webhooks first. Then clear the finalizers on Run:ai's custom
resources: clearing finalizers by hand is normally a recovery step, but Run:ai's
controllers, which would remove them, are already uninstalled. Then delete the
rest. The CRD list includes KAI's CRDs, which Run:ai installs too:

```bash
kubectl delete validatingwebhookconfigurations,mutatingwebhookconfigurations \
  -l app=runai
crds=$(kubectl get crd -o name | cut -d/ -f2 |
  grep -E '\.run\.ai$|\.kai\.(resources|scheduler)$|^resourceinterfaces\.optimization\.nvidia\.com$')
for crd in $crds; do
  kubectl get "$crd" --all-namespaces \
    -o jsonpath='{range .items[*]}{.metadata.name} {.metadata.namespace}{"\n"}{end}' |
    while read -r name ns; do
      kubectl patch "$crd" "$name" ${ns:+--namespace "$ns"} \
        --type=merge -p '{"metadata":{"finalizers":null}}'
    done
done
xargs kubectl delete crd <<< "$crds"
kubectl delete priorityclass -l run.ai/priority-class-source=Run.ai
kubectl delete clusterrole -l run.ai/additional-workload-gvks-crud=true
kubectl delete clusterrole -l run.ai/additional-workload-gvks-read=true
kubectl delete namespace runai runai-backend runai-reservation runai-gb300-tas
```

Helm keeps the Prometheus Operator CRDs and, for the test-only setup, HAProxy's
CRDs. If nothing else in the cluster uses them, delete them:

```bash
kubectl get crd -o name | grep '\.monitoring\.coreos\.com$' |
  xargs kubectl delete
kubectl get crd -o name | grep '\.ingress\.v3\.haproxy\.org$' |
  xargs kubectl delete
```

References: [Run:ai source and releases](https://github.com/dsx-ai-factory/run-ai),
[install the control plane](https://github.com/dsx-ai-factory/run-ai/blob/3.0.33/docs/installation-and-configuration/installation/install-using-helm/install-control-plane.md),
[prerequisites](https://github.com/dsx-ai-factory/run-ai/blob/3.0.33/docs/installation-and-configuration/installation/install-using-helm/prerequisites-and-features.md),
[support matrix](https://github.com/dsx-ai-factory/run-ai/blob/3.0.33/docs/installation-and-configuration/support-matrix.md),
and [segment-based topology placement](https://github.com/dsx-ai-factory/run-ai/blob/3.0.33/docs/platform-management/aiinitiatives/resources/topology-aware-scheduling/segment-based-topology-placement.md).
