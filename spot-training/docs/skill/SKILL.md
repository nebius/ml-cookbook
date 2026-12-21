---
name: spot-training
description: Plan or diagnose Nebius ML Cookbook spot-training sweeps on an existing MK8s queue with Kueue and Kubeflow Trainer. Use for uncertain submissions, worker replacement and checkpoint recovery.
---

# Nebius spot training

Work from `spot-training/`. The README submits directly with the Kubeflow Trainer SDK and saves no record of the plan. Check the planned rates and disk sizes. A max price per GPU-hour leaves total spend open.

Start read-only. Verify `kubectl config current-context`, then run `kubectl -n spot-training get trainjobs,pvc -l "sweep=${RUN:?}"`. Only make authorized changes. The README transfer procedure creates a temporary Pod, even though it mounts the disk read-only. The README drill stops a GPU VM. Run a drill only on an authorized disposable cluster.

- **Uncertain launch.** Check every planned trial against jobs and claims. A claim can lack a job, and later trials may be absent entirely. Without the plan, `Complete` on every listed job covers only observed jobs. Avoid duplicates.
- **Recovery.** Follow the README's `kubectl` checks for the latest attempt and newest Pod per trial. Look for a restore followed by a higher saved step. A previous Pod's save alone leaves recovery unconfirmed. Jobs and charges can continue after monitoring stops.
- **Failure.** Let Kubernetes retry Pods. After a confirmed terminal failure, diagnosis and authorization, follow the README to retry only the failed trial on its original disk.
