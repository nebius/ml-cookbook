# Train on Nebius spot GPUs and resume from checkpoints

Nebius bills [preemptible VMs](https://nebius.com/preemptible-vms) on its
[spot-priced GPUs](https://nebius.com/spot-prices) at a price that moves with supply and demand.
You can set the most you’ll pay per GPU-hour: your max price. When the spot price rises
above it, or the capacity is needed elsewhere, your VM stops on 60 seconds’ notice.

A job that saves checkpoints to a separate disk loses only the work since its last save.
Without a complete checkpoint, training starts over. This guide takes you through one short run:
you choose a max price, stop a GPU VM mid-training, watch the job resume and clean up.

You’ll create a temporary Nebius Managed Kubernetes (MK8s) cluster and use LoRA to teach
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) to generate tool calls.
The training Pod downloads [public examples](https://huggingface.co/datasets/HuggingFaceTB/smoltalk).

**You’ll stop the GPU VM at step 25.** When a GPU becomes available, MK8s reruns
your command. The trainer restores step 20, repeats five steps and finishes at step 80.

Spot GPUs suit work that can pause and resume, such as fine-tuning, hyperparameter sweeps,
evaluation and batch jobs. For work that can’t be interrupted, use regular VMs.

## How spot pricing works

- **The price moves.** The spot price is set per GPU-hour for each GPU platform and region.
  It can change as often as every 15 minutes. It isn’t capped and can rise above the regular
  on-demand price.
- **You choose how to pay.** Set a max price in a
  [pricing policy](https://docs.nebius.com/signup-billing/manage-pricing-policy) to limit what
  you pay. The VM runs while the spot price is at or below it, and you pay the spot price,
  not your max price. Or follow the spot price to prioritize access to capacity. The VM then
  accepts any price, so a price rise doesn’t stop it. Neither choice reserves a GPU.
- **A stop gives you 60 seconds.** Nebius sends `SIGTERM`, then
  [stops the VM](https://docs.nebius.com/compute/virtual-machines/preemptible).
  Network disks keep their data. MK8s brings a stopped node back when price and capacity allow.
  A standalone VM stays stopped until you start it.
- **A max price isn’t a budget.** It limits what you pay per GPU-hour, not the total.
  CPU nodes and disks cost money even with zero GPUs. A
  [budget](https://docs.nebius.com/signup-billing/budgets) can alert you, but it doesn’t stop
  resources. Delete what you no longer need.

The docs cover
[spot pricing and pricing policies](https://docs.nebius.com/signup-billing/pricing-policy)
in full. For the thinking behind this model, read
[Live pricing is all you need](https://nebius.com/blog/posts/live-pricing-is-all-you-need).

## 1. Prepare your laptop

Allow about an hour, plus any wait for a GPU. A replacement GPU arrives when price and
capacity allow, so the restart time isn’t guaranteed.

You need:

- A [Nebius project](https://docs.nebius.com/signup-billing/sign-up) with billing and a subnet
  that has internet access.
- Permissions and [quota](https://docs.nebius.com/overview/quotas) for a cluster, two CPU nodes,
  one GPU and disks.
- The [Nebius CLI](https://docs.nebius.com/cli/install), version 0.12.322 or later.
  Check with `nebius version`. The spot pricing commands are recent, so update an older CLI
  with `nebius update`.
- Helm 3, kubectl 1.35 or 1.36, jq and Python (tested with 3.12).

If you already have a CLI profile for this project, use it.
Otherwise, run `nebius profile create` to sign in and select the project.

Run every command in one Bash session, because later steps reuse earlier variables.
Replace each `<…>` placeholder. If a command fails, fix it before you continue.
Start in the root of your clone of this repository. The first command moves into this guide’s
folder. Every later command expects to run there.

```bash
cd spot-training
python -m venv .venv
source .venv/bin/activate
python -m pip install kubeflow==0.5.0 kubernetes==35.0.0
export RUN=first  # Names the job and disk first-1
ls platform.yaml finetune.py
```

The last command lists two of the guide’s files. If it says they don’t exist, you’re in the
wrong folder. Go to the folder that holds this README, then run the block again without its
first line.

## 2. Choose a GPU and max price

You create no VMs or disks in this step. You look at current spot prices and capacity, decide
the most you’ll pay and save that in a pricing policy.

Find your project ID in the [console](https://console.nebius.com/). The commands in the next
four blocks only read. Start with your tenant and your region. The last line prints both.

```bash
PROJECT_ID='<project-id>'
TENANT_ID=$(nebius iam v2 project get --id "$PROJECT_ID" --format json | jq -er .metadata.parent_id)
REGION=$(nebius iam v2 project get --id "$PROJECT_ID" --format json | jq -er .spec.region)
echo "$TENANT_ID $REGION"
```

**Check the price.** This prints the current spot price per GPU-hour for each GPU platform in
your region.

```bash
nebius billing v1alpha1 spot-price list --all --format json |
  jq -r --arg region "$REGION" '.items[] | select(.region == $region)
    | [.compute_instance.platform, .price.value, .price.currency] | @tsv'
```

If this fails with an error such as `unknown flag: --all`, your CLI predates the spot pricing
commands. Run `nebius update`, then run the command again.

**Check the capacity.** The
[capacity advisor](https://docs.nebius.com/compute/virtual-machines/capacity-advisor) estimates
how many preemptible VMs you can start right now. This prints the one-GPU options in your region.

```bash
nebius capacity resource-advice list --parent-id "$TENANT_ID" --all --format json |
  jq -r --arg region "$REGION" '
    ["PLATFORM", "PRESET", "FABRIC", "AVAILABLE", "QUOTA", "LEVEL", "DATA"],
    (.items[] | select(.spec.region == $region)
      | .spec.compute_instance as $vm | select(($vm.preset.name // "") | startswith("1gpu-"))
      | .status.preemptible as $spot
      | [$vm.platform, $vm.preset.name, .spec.fabric // "-", $spot.available // 0,
         $spot.limit // 0, ($spot.availability_level // "?" | ltrimstr("AVAILABILITY_LEVEL_")),
         ($spot.data_state // "?" | ltrimstr("DATA_STATE_"))])
    | @tsv' | column -t
```

The first line names the columns, and `column -t` lines them up. Each row after it is one kind
of one-GPU VM:

- `PLATFORM` and `PRESET`: the GPU platform and the VM size. You copy these two values later
  in this step.
- `FABRIC`: the InfiniBand fabric, or `-` if the platform has none. This job doesn’t use
  InfiniBand, so you don’t choose a fabric. Rows that differ only by fabric give you the same
  `PLATFORM` and `PRESET`.
- `AVAILABLE`: how many of these VMs you can start now as preemptible VMs, given your quota
  and the current capacity.
- `QUOTA`: your quota for these VMs.
- `LEVEL`: the chance that a VM starts: `HIGH`, `MEDIUM` or `LOW`. `LIMIT_REACHED` means
  nothing can start now.
- `DATA`: `FRESH` means the numbers are up to date. Don’t rely on a row in any other state.

Look for a row with at least one available VM and `FRESH` data.

**Check that MK8s supports the platform.** Step 3 creates GPU nodes with the `cuda13.0` drivers
on Kubernetes 1.35. This prints the GPU platforms that have a node image for that combination.

```bash
nebius mk8s node-image-version search --region "$REGION" --kubernetes-version 1.35 \
  --gpu-drivers-preset cuda13.0 --all --format json |
  jq -r '[.items[].images[].hardware_platforms[]] | unique | join(" ")'
```

Choose a platform that appears in all three lists. Prices and capacity can change at any time.
This job needs one GPU with BF16 support, such as NVIDIA H100, H200 or B200.

If a command can’t read this data with your permissions,
[get the spot prices](https://docs.nebius.com/signup-billing/spot-prices) from the website or
the console. The capacity command needs the `viewer` role in your tenant.

Now decide your max price. The [spot prices page](https://nebius.com/spot-prices) shows each
price’s history for up to 30 days. Compare that history with the current price:

- With a max price just above the current price, the VM starts now but can stop at the next rise.
- With a max price above the recent peaks, the VM rarely stops because of price.
  You still pay only the current spot price.
- When capacity is short, requests with a higher max price are served first.

For this drill, leave some room above the current price. If the price passes your max price
mid-run, the job waits and the CPU nodes keep costing money.

Save your choice in three variables. Copy `PLATFORM` and `PRESET` from the columns with the same
names in one capacity row, for example `gpu-h100-sxm` and `1gpu-16vcpu-200gb`. Write `MAX_PRICE`
as a plain number in your billing currency, without a currency sign. The last line makes a
unique name for the pricing policy and the cluster.

```bash
PLATFORM='<platform>' PRESET='<one-gpu-preset>' MAX_PRICE='<max-price-per-gpu-hour>'
NAME="spotq$(date +%s)"
```

Save your max price in a
[pricing policy](https://docs.nebius.com/signup-billing/manage-pricing-policy). A policy covers
one GPU platform. The second command asks Nebius whether VMs can start under it right now.

```bash
PRICE_ID=$(nebius billing pricing-policy create --parent-id "$PROJECT_ID" --name "$NAME" \
  --compute-instance-spec-v1-platform "$PLATFORM" --pricing-max-price-v1-max-price "$MAX_PRICE" \
  --format json | jq -er .metadata.id)
nebius billing pricing-policy get --id "$PRICE_ID" --format json | jq -r .status.scheduling_state
```

Expect `SCHEDULING_STATE_ALLOWED`: VMs that use this policy can start.
`SCHEDULING_STATE_BLOCKED` means your max price is lower than the current spot price. VMs that
use the policy can’t start until the spot price falls or you raise the max price.
To raise it, set `MAX_PRICE` to the new value and run
`nebius billing pricing-policy update "$PRICE_ID" --pricing-max-price-v1-max-price "$MAX_PRICE"`.
You can change the max price only while no VM is running under the policy.
Rerun the `get` command whenever you want to know whether the price has passed your max price.

## 3. Create a temporary cluster and queue

**Billing starts here.** [CPU nodes and disks](https://docs.nebius.com/kubernetes/resources/pricing)
cost money even with zero GPUs, until you [clean up](#7-clean-up).

### Create the cluster

The cluster needs a subnet. This prints the ID and name of each subnet in your project.

```bash
nebius vpc subnet list --parent-id "$PROJECT_ID" --all --format json |
  jq -r '.items[].metadata | [.id, .name] | @tsv'
```

Copy one ID into `SUBNET_ID` below. It starts with `vpcsubnet-`.

The cluster also needs to know who may connect. `ADMIN_CIDR` is the only address range that can
reach its
[public endpoint](https://docs.nebius.com/kubernetes/networking/limit-access-to-public-endpoint).
Use your public IPv4 address followed by `/32`, which means that one address. The second line
asks a public service which address your requests come from.

```bash
SUBNET_ID='<subnet-id>'
ADMIN_CIDR="$(curl -4 -fsS https://ifconfig.me/ip)/32"
echo "$ADMIN_CIDR"
```

Expect one address, such as `203.0.113.7/32`. If you see anything else, the lookup failed. Find
your public IP address another way and set `ADMIN_CIDR='<your-public-ipv4>/32'` yourself.
A VPN changes your public address, so keep it on or off for the whole tutorial.

The separate `KUBECONFIG` file leaves your usual kubectl settings untouched.

```bash
mkdir -p runs
export KUBECONFIG="$PWD/runs/$NAME"

CLUSTER_ID=$(nebius mk8s cluster create --parent-id "$PROJECT_ID" --name "$NAME" \
  --control-plane-subnet-id "$SUBNET_ID" --control-plane-version 1.35 \
  --control-plane-endpoints-public-endpoint \
  --control-plane-endpoints-public-endpoint-allowed-cidrs "${ADMIN_CIDR:?}" \
  --control-plane-etcd-cluster-size 1 --timeout 15m --format json | jq -er .metadata.id)
nebius mk8s cluster get-credentials --id "$CLUSTER_ID" --external --kubeconfig "$KUBECONFIG"
kubectl --request-timeout=10s get --raw=/readyz
```

The last command prints `ok` when you can reach the cluster. If it times out, wait a few
seconds and try again. If it keeps timing out, your requests aren’t coming from `ADMIN_CIDR`.
Check your public IP address and any VPN before you add nodes.

Two regular CPU nodes run Kubeflow Trainer and Kueue. They aren’t preemptible, so the queue
keeps working when every GPU VM stops. Rerun `kubectl get nodes` until both nodes are `Ready`.

```bash
CPU_ID=$(nebius mk8s node-group create --parent-id "$CLUSTER_ID" --name "$NAME-cpu" \
  --fixed-node-count 2 \
  --template-resources-platform cpu-d3 --template-resources-preset 4vcpu-16gb \
  --template-boot-disk-type network_ssd --template-boot-disk-size-gibibytes 64 \
  --timeout 15m --format json | jq -er .metadata.id)
kubectl get nodes
```

### Add spot GPUs

The [GPU node group](https://docs.nebius.com/kubernetes/node-groups/autoscaling) scales from
zero to two nodes. This job needs one. `--template-preemptible` and
`--template-spot-pricing-policy-id` make its nodes spot VMs under your max price.
To follow the spot price instead, replace the policy flag and its value with
`--template-follows-spot-price`. The nodes then accept any spot price.

```bash
GPU_ID=$(nebius mk8s node-group create --parent-id "$CLUSTER_ID" --name "$NAME-gpu" \
  --template-resources-platform "$PLATFORM" --template-resources-preset "$PRESET" \
  --template-preemptible --template-spot-pricing-policy-id "$PRICE_ID" \
  --autoscaling-min-node-count 0 --autoscaling-max-node-count 2 \
  --template-metadata-labels pool=spot --template-gpu-settings-drivers-preset cuda13.0 \
  --template-boot-disk-type network_ssd --template-boot-disk-size-gibibytes 128 \
  --timeout 15m --format json | jq -er .metadata.id)
echo "export NAME=$NAME PROJECT_ID=$PROJECT_ID TENANT_ID=$TENANT_ID REGION=$REGION" \
  "PLATFORM=$PLATFORM PRESET=$PRESET MAX_PRICE=$MAX_PRICE CLUSTER_ID=$CLUSTER_ID" \
  "CPU_ID=$CPU_ID GPU_ID=$GPU_ID PRICE_ID=$PRICE_ID" | tee "runs/$NAME.env"
```

The last command saves your names and IDs in `runs/$NAME.env`. You need them to reconnect
and to clean up, even if a later step fails.

### Install Kubeflow Trainer and Kueue

Kubeflow Trainer turns each training job (a TrainJob) into Pods.
[Kueue](https://kueue.sigs.k8s.io/docs/tasks/run/trainjobs/) queues the jobs and admits two at
a time, one per GPU. [platform.yaml](platform.yaml) sends training Pods to the `pool=spot` nodes
and allows three retries (`backoffLimit: 3`). After that, the TrainJob fails and you retry it yourself.

```bash
helm install kubeflow-trainer oci://ghcr.io/kubeflow/charts/kubeflow-trainer \
  -n kubeflow-system --create-namespace --version 2.4.0 --wait --timeout 8m
kubectl apply --server-side -f https://github.com/kubernetes-sigs/kueue/releases/download/v0.21.1/manifests.yaml
kubectl -n kueue-system rollout status deployment/kueue-controller-manager --timeout=6m
kubectl apply -f platform.yaml
kubectl -n spot-training wait --for=condition=Active localqueue/spot --timeout=2m
```

Right after the install, `kubectl apply -f platform.yaml` can fail with an error that mentions
a webhook. Kueue’s webhook can need a few seconds longer than its controller. Run that command
and the next one again.

If it says that the path `platform.yaml` doesn’t exist, your shell isn’t in the guide’s folder.
The `runs` folder with your kubeconfig and IDs is then in the wrong place too. Move it into the
guide’s folder, go there and run `export KUBECONFIG="$PWD/runs/$NAME"`. Then run that command
and the next one again.

## 4. Submit one fine-tune

Check that `kubectl config current-context` names your temporary cluster. Then store the
[trainer](finetune.py) and its [dependencies](requirements.txt) in an immutable ConfigMap,
so every restart runs the same code.

```bash
kubectl -n spot-training create configmap "code-${RUN:?}" --from-file=finetune.py \
  --from-file=requirements.txt --dry-run=client -o json |
  jq '.immutable=true' | kubectl -n spot-training create -f -
```

Submit the job once with the Kubeflow Trainer SDK. The script creates a 32 GiB network disk and
a TrainJob, both named `first-1`: your `RUN` plus the trial number. Training saves a checkpoint
to the disk at `/output` every 20 steps. `--drill 600` pauses it for ten minutes at step 25,
so you have time to stop the VM. [Make your trainer resumable](#make-your-trainer-resumable)
shows the code that saves and resumes.

Only training state goes to the disk. A stop can cut a download short, so the model cache and
the Python environment stay in the Pod’s `/tmp` and every new Pod builds them again.

```bash
python - <<'PY'
import os
from kubeflow.trainer import CustomTrainerContainer, KubernetesBackendConfig, TrainerClient
from kubeflow.trainer.options import Labels, Name, RuntimePatch, TrainerCommand
from kubernetes import client, config

ns, run = "spot-training", os.environ["RUN"]
config.load_kube_config()
backend = KubernetesBackendConfig(
    namespace=ns, client_configuration=client.Configuration.get_default_copy()
)
trainer = TrainerClient(backend)
runtime = trainer.get_runtime("spot-torch")
image = "pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime"
rates = ["0.0001"]

# Install into a temporary environment that reuses the image's CUDA PyTorch.
start = """
export HF_HOME=/tmp/hf HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
python -m venv --system-site-packages --without-pip /tmp/worker
/tmp/worker/bin/python -m pip install -q --no-compile -r /code/requirements.txt
exec /tmp/worker/bin/python -u /code/finetune.py "$@"
"""

for i, lr in enumerate(rates, 1):
    trial = f"{run}-{i}"
    command = ["bash", "-ec", start, "qwen", "--lr", lr, "--run-dir", "/output", "--drill", "600"]

    # Create the checkpoint disk once.
    client.CoreV1Api().create_namespaced_persistent_volume_claim(ns, {
        "metadata": {"name": trial, "labels": {"sweep": run}},
        "spec": {
            "storageClassName": "compute-csi-default-sc",
            "accessModes": ["ReadWriteOnce"],
            "resources": {"requests": {"storage": "32Gi"}},
        },
    })

    # Every replacement mounts the same disk and code.
    volumes = [
        {"name": "output", "persistentVolumeClaim": {"claimName": trial}},
        {"name": "code", "configMap": {"name": f"code-{run}"}},
    ]
    mounts = [
        {"name": "output", "mountPath": "/output"},
        {"name": "code", "mountPath": "/code", "readOnly": True},
    ]
    pod = {"volumes": volumes, "containers": [{"name": "node", "volumeMounts": mounts}]}
    worker = {"name": "node", "template": {"spec": {"template": {"spec": pod}}}}
    # Submit to Kueue through Kubeflow Trainer.
    job = trainer.train(
        runtime=runtime,
        trainer=CustomTrainerContainer(image=image),
        options=[
            Name(trial),
            Labels({"kueue.x-k8s.io/queue-name": "spot", "sweep": run}),
            TrainerCommand(command),
            RuntimePatch({"template": {"spec": {"replicatedJobs": [worker]}}}),
        ],
    )
    print("Submitted", job, flush=True)
PY
```

## 5. Stop the GPU VM and watch training resume

### Find your Pod

Kubernetes runs each attempt in a new Pod. The TrainJob and the disk stay the same.
`TRIAL` is the disk’s name and `JOB` is the TrainJob’s name.
They match unless you retry a failed job.

```bash
TRIAL="${RUN:?}-1"
JOB=$TRIAL
kubectl -n spot-training get trainjobs,pvc -l "sweep=$RUN"
kubectl -n spot-training get workloads.kueue.x-k8s.io
kubectl -n spot-training get pods -o wide -l "jobset.sigs.k8s.io/jobset-name=$JOB" --sort-by=.metadata.creationTimestamp
```

In the workload list, a blank or `False` `ADMITTED` column means the job is still queued.
After admission, the Pod stays `Pending` until MK8s adds a GPU node. Allow several minutes,
or longer if the spot price is above your max price or no capacity is free.
When the newest Pod is `Running`, follow its logs.

```bash
POD='<running-pod-name>'
kubectl -n spot-training logs -f "$POD" -c node
```

### Simulate an interruption

Wait for `Saved step 20`, then `Drill at step 25`. Training now pauses for ten minutes.
Press Ctrl+C to leave the logs. If you miss the pause, let training finish.
The run still completes, but it won’t have tested recovery.

**Do this only on your temporary cluster.** Find the VM that hosts the Pod. Kubernetes keeps
the VM ID in the node’s `providerID`, after a `nebius://` prefix. The last two commands show
what Nebius knows about that VM and what it should match.

```bash
NODE=$(kubectl -n spot-training get pod "$POD" -o jsonpath='{.spec.nodeName}')
VM_ID=$(kubectl get node "$NODE" -o jsonpath='{.spec.providerID}')
VM_ID=${VM_ID#nebius://}
nebius compute instance get --id "${VM_ID:?}" --format json | jq '{id: .metadata.id,
  cluster: .metadata.labels["mk8s-cluster-id"], group: .metadata.labels["mk8s-node-group-id"],
  on_preemption: .spec.preemptible.on_preemption, state: .status.state}'
echo "Yours: cluster $CLUSTER_ID, GPU node group $GPU_ID"
```

**The next command stops the entire VM.** It repeats the checks first and stops nothing unless
all of them pass: the VM belongs to your cluster and your GPU node group, it’s preemptible and
it’s running.

```bash
nebius compute instance get --id "${VM_ID:?}" --format json |
  jq -e --arg cluster "${CLUSTER_ID:?}" --arg group "${GPU_ID:?}" '
    .metadata.labels["mk8s-cluster-id"] == $cluster and
    .metadata.labels["mk8s-node-group-id"] == $group and
    .spec.preemptible.on_preemption == "STOP" and .status.state == "RUNNING"' &&
  nebius compute instance stop --id "$VM_ID" --timeout 5m
```

If it prints `false`, nothing was stopped. Compare the values above with your IDs.

### Confirm recovery

**Don’t resubmit the job.** Kubernetes creates a new Pod for it, and MK8s brings a GPU node
back when price and capacity allow, even if every GPU node stopped.
[Find the new Pod](#find-your-pod) and follow its logs.

```text
Restored step 20
Saved step 40
```

`Restored step 20` means the new Pod loaded the checkpoint from the disk. `Saved step 40` means
training moved past it. Keep following the logs until training ends, then confirm with
`kubectl -n spot-training wait --for=condition=Complete "trainjob/$JOB" --timeout=2m`.
If the job fails instead, keep the disk. It still holds the last checkpoint.

<details>
<summary>Reconnect, diagnose or retry</summary>

- **Reconnect.** In a new terminal, start Bash in `spot-training/` and run
  `source .venv/bin/activate`. Load your IDs with `source runs/<name>.env` (`ls runs` shows the
  name), then run `export RUN=first KUBECONFIG="$PWD/runs/$NAME"`. Connect from the same public
  IP address as before, because the cluster accepts only `ADMIN_CIDR`.
- **Not sure the job was submitted?** Rerun the first command in [Find your Pod](#find-your-pod).
  A submitted trial has a TrainJob and a claim. A claim alone means the script stopped before
  it created the job. For a one-trial run, submit again, but first delete the
  `create_namespaced_persistent_volume_claim(...)` call so the script reuses that claim.
- **Pod stays `Pending`.** Run `kubectl -n spot-training get events --sort-by=.lastTimestamp | tail -15`.
  `FailedScheduling` followed by `TriggeredScaleUp` is normal while the GPU group grows from zero.
  If no node arrives, check the price first with
  `nebius billing pricing-policy get --id "$PRICE_ID" --format json | jq -r .status.scheduling_state`.
  `SCHEDULING_STATE_BLOCKED` means the spot price is above your max price. Otherwise, rerun the
  capacity command from [step 2](#2-choose-a-gpu-and-max-price) to see whether capacity has
  run out. Wait, or raise the max price as described there.
- **TrainJob failed.** Check that
  `kubectl -n spot-training wait --for=condition=Failed "trainjob/$JOB" --timeout=0s` succeeds,
  then fix the cause. To retry a one-trial run on its original disk, repeat the step 4 SDK script
  with two changes: delete the `create_namespaced_persistent_volume_claim(...)` call and use
  `Name(trial + "-r1")`. Keep `claimName` unchanged. Afterwards, set `JOB="$TRIAL-r1"`.

The [agent skill](docs/skill/SKILL.md) teaches a coding agent to diagnose uncertain submissions,
replaced Pods and checkpoint recovery. CPU nodes and disks keep costing money while a job waits.

</details>

## 6. Download the adapter and verify the run

You don’t need a GPU to read the results. A temporary Pod on a CPU node mounts the disk
(`TRIAL`) read-only. The commands below create it, copy the disk to `results/$JOB` and delete
the Pod.

```bash
kubectl -n spot-training create -f - <<YAML
apiVersion: v1
kind: Pod
metadata: {name: read-${JOB:?}}
spec:
  restartPolicy: Never
  activeDeadlineSeconds: 900
  automountServiceAccountToken: false
  nodeSelector: {node.kubernetes.io/instance-type: cpu-d3}
  containers:
    - name: read
      image: busybox:1.37
      command: ["sleep", "900"]
      volumeMounts: [{name: output, mountPath: /output, readOnly: true}]
  volumes:
    - name: output
      persistentVolumeClaim: {claimName: ${TRIAL:?}, readOnly: true}
YAML
kubectl -n spot-training wait --for=condition=Ready "pod/read-$JOB" --timeout=8m &&
  mkdir -p results &&
  kubectl -n spot-training cp "read-$JOB:/output" "results/$JOB" &&
  kubectl -n spot-training delete pod "read-$JOB"
```

Check that `results/$JOB/adapter_model.safetensors` exists, then inspect the attempts.

```bash
jq '.step, (.attempts[] | {pod_uid, restored_from, last_saved_step})' "results/$JOB/result.json"
```

Expect `80` and two attempts with different `pod_uid` values. The first has `last_saved_step` 20.
The second has `restored_from` 20 and a higher `last_saved_step`: a different Pod continued
from the checkpoint. A single attempt means the run was never interrupted, so recovery is
still untested.

## 7. Clean up

To try more runs first, see [Adapt the example](#adapt-the-example). When you’re done, delete
things in this order. Checkpoint disks belong to their claims, so delete the claims while the
cluster still exists. A disk that outlives its cluster stays in your project and keeps
costing money.

### Delete jobs and checkpoint disks

Check that your downloads are complete and that kubectl points at the right cluster.
Deleting a claim permanently erases its checkpoints.

```bash
kubectl -n spot-training get trainjobs,pvc -l "sweep=${RUN:?}"
```

Delete any leftover reader Pod (`kubectl -n spot-training get pods` lists them), then the jobs
and claims. **Delete only your own resources.**

```bash
kubectl -n spot-training delete trainjobs -l "sweep=${RUN:?}" &&
  kubectl -n spot-training delete pvc -l "sweep=${RUN:?}"
```

Repeat this for every `RUN` you used. For runs that used the ConfigMap from step 4, also run
`kubectl -n spot-training delete configmap "code-${RUN:?}"`.
Then wait until `kubectl get pv` no longer lists your volumes.

### Delete the temporary cluster

**Only if you created this cluster for the guide.** In a new terminal, load your IDs first,
as described under Reconnect in step 5. Delete the GPU node group, the CPU node group,
the cluster and then the pricing policy.

```bash
nebius mk8s node-group delete --id "${GPU_ID:?}" --timeout 15m
nebius mk8s node-group delete --id "${CPU_ID:?}" --timeout 15m
nebius mk8s cluster delete --id "${CLUSTER_ID:?}" --timeout 15m
nebius billing pricing-policy delete --id "${PRICE_ID:?}"
```

If setup failed partway, a variable can be empty. That command stops with an error and
you can skip it.

<details>
<summary>Lost the IDs?</summary>

Look them up by name. `ls runs` shows the name you used.

```bash
NAME='<name>'
CLUSTER_ID=$(nebius mk8s cluster get-by-name --parent-id "$PROJECT_ID" --name "$NAME" \
  --format json | jq -er .metadata.id)
GPU_ID=$(nebius mk8s node-group get-by-name --parent-id "$CLUSTER_ID" --name "$NAME-gpu" \
  --format json | jq -er .metadata.id)
CPU_ID=$(nebius mk8s node-group get-by-name --parent-id "$CLUSTER_ID" --name "$NAME-cpu" \
  --format json | jq -er .metadata.id)
PRICE_ID=$(nebius billing pricing-policy list --parent-id "$PROJECT_ID" --all --format json |
  jq -er --arg name "$NAME" '.items[] | select(.metadata.name == $name) | .metadata.id')
```

</details>

### Check that nothing is left

This lists every cluster, VM, disk, IP address, security group and pricing policy in the
project that carries your name or one of your IDs.

```bash
left() {
  nebius "$@" list --parent-id "$PROJECT_ID" --all --format json |
    jq -r --arg kind "$*" --arg ids "$NAME $CLUSTER_ID $CPU_ID $GPU_ID $PRICE_ID" '
      ($ids | split(" ") | map(select(length > 0))) as $mine
      | .items[]? | tostring as $item
      | select(any($mine[]; . as $id | $item | contains($id)))
      | [$kind, .metadata.name, .metadata.id] | @tsv'
}
(
  set -o pipefail
  echo "Looking for ${NAME:?} ${CLUSTER_ID:?} $CPU_ID $GPU_ID $PRICE_ID" &&
    left mk8s cluster && left compute instance && left compute disk && left vpc allocation &&
    left vpc security-group && left billing pricing-policy && echo "Checked all six lists."
)
```

Each row between the first and last line is something that still exists. Wait a minute and
run the check again, or delete it. When no rows appear before `Checked all six lists.`,
nothing from this run is left. If that last line is missing, a command failed.
Fix the error and run the check again.

## Make your trainer resumable

A stop costs you the work since the last complete checkpoint, so choose the interval by how
much you can afford to repeat. For example, at 15 seconds per step, saving every 20 steps risks
at most five minutes of training per stop. Resuming continues the same run, so keep the data,
hyperparameters and code unchanged between attempts.

The [Transformers](https://huggingface.co/docs/transformers/en/trainer_recipes#checkpointing)
`Trainer` saves weights, optimizer, scheduler, step and random state. Write the checkpoints to
the separate disk and resume from the latest one.

```python
from transformers import Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

args = TrainingArguments(
    output_dir="/output", save_strategy="steps", save_steps=20, save_total_limit=2
)
trainer = Trainer(model=model, args=args, train_dataset=train_dataset)
trainer.train(resume_from_checkpoint=get_last_checkpoint(args.output_dir))
```

`get_last_checkpoint` returns the path of the latest checkpoint, or `None` before the first save,
so the same code handles the first start and every restart.
`resume_from_checkpoint=True` fails if no checkpoint exists yet.

**What if the VM stops during a save?** Transformers picks the highest-numbered checkpoint
directory even if it’s incomplete. [Our Qwen example](finetune.py) marks complete saves and
verifies data and settings before resuming.

<details>
<summary>Optional: skip incomplete checkpoints in your own trainer</summary>

Replace the `trainer.train(...)` line above with this code. `on_save` runs after a checkpoint
is written, so only complete checkpoints get the marker.

```python
from pathlib import Path
from transformers import TrainerCallback


class MarkComplete(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        (folder / "complete").touch()


trainer.add_callback(MarkComplete())
root = Path(trainer.args.output_dir)
complete = (p.parent for p in root.glob("checkpoint-*/complete"))
latest = max(complete, key=lambda p: int(p.name.split("-")[-1]), default=None)
trainer.train(resume_from_checkpoint=str(latest) if latest else None)
```

To test it, interrupt a run between two saves, start it again and check that it continues
past the saved step.

</details>

**Can you save when the notice arrives?** Nebius sends `SIGTERM`
[60 seconds before it stops the VM](https://docs.nebius.com/compute/virtual-machines/preemptible).
A save on that signal can reduce the loss, but don’t depend on it. Check that your process
receives the signal and finishes saving in time. If you use the marker above, leave
[`enable_jit_checkpoint`](https://huggingface.co/docs/transformers/en/trainer_recipes#jit-checkpointing)
off. In Transformers 5.27.1 those saves bypass `on_save` and get no marker.

For sharded training, see [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/main/distributed/checkpoint.html).

## Adapt the example

While the cluster and queue exist, each new run repeats [step 4](#4-submit-one-fine-tune) with
a new `RUN` value. Download its results as in step 6. For normal training, delete
`, "--drill", "600"` from `command` and skip the VM stop in step 5.

**Using a cluster you already have?** It needs [the runtime and queue](platform.yaml), GPU nodes
labeled `pool=spot`, `cpu-d3` CPU nodes and the `compute-csi-default-sc` storage class.
Select its kubectl context first. Never stop VMs or delete a cluster that other people use.

<details>
<summary>Did fine-tuning help?</summary>

`result.json` compares the base model with your adapter on 16 held-out replies. Fine-tuning
helped if `eval_loss` is below `base_loss` and there are more exact matches
(`eval_exact` above `base_exact`). Then try prompts the model hasn’t seen.

[try_adapter.py](try_adapter.py) downloads Qwen (4.5 GB) and loads your adapter.
If you trained on your own data, append a new prompt, for example
`--prompt 'Classify this ticket. I was charged twice.'`.

```bash
python -m pip install torch==2.10.0 transformers==5.27.1 peft==0.22.0
python try_adapter.py "results/$JOB"
```

For the public examples, expect a printed `search_papers` call with `"query": "flow matching"`.

</details>

<details>
<summary>Fine-tune Qwen on your own data</summary>

For ticket routing, pair each support ticket with its label in `train.jsonl`.

```json
{"messages":[{"role":"user","content":"Classify this ticket. My invoice is missing."},{"role":"assistant","content":"billing"}]}
```

Qwen learns to predict the final `assistant` reply (`billing`). Earlier messages give context.

Save one conversation per line (UTF-8). Alternate `user` and `assistant` after an optional
`system` message. Use nonempty, non-sensitive text.

**Check locally before paying for GPUs.** This run trains on the first 320 usable
conversations (four per step) and tests the adapter on the next 16.

```bash
export RUN=pilot
python -m pip install torch==2.10.0 transformers==5.27.1 peft==0.22.0 \
  accelerate==1.16.0 pyarrow==26.0.1 huggingface-hub==2.8.0
DATA="$HOME/my-project/train.jsonl"
python finetune.py --check-data "$DATA"
```

Expect `Using 336 examples`. If fewer qualify, add distinct prompts or shorten
conversations over 768 tokens including chat formatting.

Upload the file to a [4 GiB disk](input.yaml), so every restart reads the same data.
On a shared cluster, replace `lab-input` with a unique name everywhere: in `input.yaml`,
in these commands and in the lines below.

```bash
kubectl -n spot-training create -f input.yaml &&
  kubectl -n spot-training wait --for=condition=Ready pod/upload-lab-input --timeout=8m &&
  kubectl -n spot-training cp "${DATA:?}" upload-lab-input:/input/train.jsonl &&
  kubectl -n spot-training delete pod upload-lab-input
```

Insert these lines before `pod =` inside the step 4 loop.
Without `--data`, Qwen trains on the public examples.

```python
volumes.append(
    {"name": "input", "persistentVolumeClaim": {"claimName": "lab-input", "readOnly": True}}
)
mounts.append({"name": "input", "mountPath": "/input", "readOnly": True})
command += ["--data", "/input/train.jsonl"]
```

Check for `Using 336 examples` in the Pod logs. When you clean up, delete any leftover upload
Pod, then run `kubectl -n spot-training delete pvc lab-input`.

</details>

<details>
<summary>Use your own training image</summary>

First [make your trainer resumable](#make-your-trainer-resumable). Then change step 4:

1. Skip the ConfigMap command. Your image already contains the code.
2. Set `image` to your image, pinned by digest so every restart pulls the same one.
3. Delete the `start = """…"""` block and both lines that contain `"name": "code"`.
4. Replace the `command = …` line with your own, for example
   `command = ["python", "-u", "/app/train.py", "--output-dir", "/output"]`.
5. Change `32Gi` if your checkpoints and results need more space.

Keep secrets out of the command. Anyone who can read the job can read them.

</details>

<details>
<summary>Compare three learning rates on two GPUs</summary>

Run `export RUN=tune`, create the ConfigMap as in step 4 and set
`rates = ["0.00005", "0.0001", "0.0002"]` in the script, without `--drill`.
It creates three jobs and three disks, so check your disk quota. Two jobs run at once,
one per GPU, and the third waits in the queue. Repeat step 6 for each trial
(`TRIAL=tune-2`, `JOB=$TRIAL` and so on), then compare the results.

```bash
jq '{lr: .config.lr, eval_loss, eval_exact, elapsed_seconds, attempts: (.attempts|length)}' results/tune-{1,2,3}/result.json
```

</details>

<details>
<summary>What if both GPUs stop?</summary>

On your temporary cluster, repeat step 4 with `export RUN=lora` and
`rates = ["0.0001", "0.0001"]`, keeping `--drill`. Wait until both Pods log `Drill at step 25`.
Then [verify and stop each VM](#simulate-an-interruption): set `POD` to one Pod, run both
blocks, then do the same for the other Pod. Each pause lasts ten minutes, so start as soon as
the second Pod pauses. The cluster now has no GPU nodes. Check that both new Pods log
`Restored step 20` and `Saved step 40`.

</details>

## Use a single VM

You can practice the same recovery without Kubernetes. The main difference is that nothing
restarts a standalone VM after a stop. You start it again yourself.

The VM needs:

- one GPU on a [preemptible](https://docs.nebius.com/compute/virtual-machines/preemptible) VM
  with `on_preemption=STOP`, priced with a max price or by following the spot price
- a 128 GiB network SSD boot disk with Ubuntu 24.04 and CUDA, which keeps the checkpoint
  while the VM is stopped
- a public IPv4 address
- a user named `trainer` with your SSH key and passwordless sudo

Choose the GPU and max price as in [step 2](#2-choose-a-gpu-and-max-price). Skip the MK8s
check there. It applies only to Kubernetes nodes.

From the repository root, use the configured [CLI](https://docs.nebius.com/cli/install) and jq.
To find `SUBNET_ID`, list your subnets with the first command in
[Create the cluster](#create-the-cluster). Create the boot disk first.
**Billing starts with the disk.**

```bash
PROJECT_ID='<project-id>' SUBNET_ID='<subnet-id>' PLATFORM='<platform>' PRESET='<one-gpu-preset>'
DISK_ID=$(nebius compute disk create --parent-id "$PROJECT_ID" --name spot-vm-boot \
  --type network_ssd --size-gibibytes 128 --block-size-bytes 4096 \
  --source-image-family-image-family ubuntu24.04-cuda12 --format json | jq -er .metadata.id)
```

Three flags make the VM a spot VM. `--preemptible-on-preemption stop` makes it preemptible:
Nebius stops it without deleting or restarting it. `--recovery-policy fail` is the only
recovery policy that preemptible VMs support. `--spot-pricing-policy-id` applies your max
price. To follow the spot price instead, replace that flag and its value with
`--follows-spot-price`. The cloud-init data creates the `trainer` user with your public SSH key.

```bash
USER_DATA="#cloud-config
users:
  - name: trainer
    shell: /bin/bash
    sudo: ALL=(ALL) NOPASSWD:ALL
    ssh_authorized_keys:
      - $(cut -d' ' -f1,2 ~/.ssh/id_ed25519.pub)"
NETWORK=$(jq -cn --arg subnet "$SUBNET_ID" \
  '[{name: "eth0", subnet_id: $subnet, ip_address: {}, public_ip_address: {}}]')
nebius compute instance create --parent-id "$PROJECT_ID" --name spot-vm \
  --resources-platform "$PLATFORM" --resources-preset "$PRESET" \
  --boot-disk-existing-disk-id "$DISK_ID" --boot-disk-attach-mode READ_WRITE \
  --preemptible-on-preemption stop --recovery-policy fail \
  --spot-pricing-policy-id '<pricing-policy-id>' \
  --cloud-init-user-data "$USER_DATA" --network-interfaces "$NETWORK" \
  --format json | jq -er .metadata.id
```

The last command prints the instance ID. Use it as `VM_ID` below. `HostKeyAlias` stores the
VM’s SSH host key under that ID, so SSH still recognizes the VM when its IP address changes.

```bash
cd spot-training/vm
VM_ID='<instance-id>'
key="-oHostKeyAlias=$VM_ID"
HOST=trainer@$(nebius compute instance get --id="$VM_ID" --format=json |
  jq -er '.status.network_interfaces[0].public_ip_address.address|split("/")[0]')
```

Install once. systemd then starts [training](vm/train.py) on every boot.

```bash
scp "$key" train.py spot-training.service ../../LICENSE "$HOST:" &&
ssh "$key" "$HOST" 'set -e
cloud-init status --wait
sudo apt-get update
sudo apt-get install -y python3-venv
python3 -m venv venv
venv/bin/pip install numpy
venv/bin/pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
sudo install -m644 spot-training.service /etc/systemd/system/
sudo systemctl enable --now spot-training'

ssh -t "$key" "$HOST" 'sudo journalctl -b -u spot-training -n50 -f'
```

At `Drill at step 25`, training pauses for 90 seconds. Press Ctrl+C to leave the logs and run
the next command within that time. It stops the VM, then starts it again once it’s `STOPPED`.

```bash
nebius compute instance stop --id="$VM_ID" --timeout=5m &&
  nebius compute instance start --id="$VM_ID" --timeout=5m
```

If the start fails because the spot price is above your max price or no capacity is free,
run the `start` command again later. The VM gets a new public IP address when it starts,
so repeat the `HOST=…` command and then the log command.
Expect `Restored step 20`, then `Complete at step 200`. Press Ctrl+C.

```bash
scp "$key" "$HOST:runs/demo/latest.pt" "$VM_ID.pt"
```

Check the downloaded file. Then delete the VM with `nebius compute instance delete --id="$VM_ID"`,
the boot disk with `nebius compute disk delete --id="$DISK_ID"` and any pricing policy you created
for it. The disk costs money for as long as it exists, even while the VM is stopped.
Confirm with `nebius compute instance list --parent-id "$PROJECT_ID"` and
`nebius compute disk list --parent-id "$PROJECT_ID"` that both are gone.

### Use your own trainer on a VM

Change [`ExecStart`](vm/spot-training.service) to your command. Upload your code and install its
dependencies before you enable the service. systemd runs the command on every boot, so your
trainer must [restore its latest checkpoint](#make-your-trainer-resumable) from the disk.

Nothing restarts a standalone VM after a stop. Start it yourself, or let
[vm/watch.sh](vm/watch.sh) do it from your laptop after your first SSH connection.
`bash watch.sh "$VM_ID" --stop-on-success` starts a stopped VM again and stops it when training
succeeds. By default it watches for 30 minutes and requests at most three starts. Change that
with `WATCH_MINUTES` and `MAX_STARTS`. It also restarts a VM you stop by hand, so end the
watcher with Ctrl+C first.
