"""Run the README submission through Kubeflow Trainer without contacting a cluster."""

import os
import re
import subprocess
import textwrap
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import yaml

CHAPTER = Path(__file__).resolve().parents[1]
README = (CHAPTER / "README.md").read_text()
SUBMIT = next(s for s in re.findall(r"<<'PY'\n(.*?)\nPY\n", README, re.S) if "trainer.train(" in s)
NORMAL_RUN = SUBMIT.replace(', "--drill", "600"', "")


class ReadmeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(CHAPTER))
        self.enterContext(patch("kubernetes.config.load_kube_config"))
        core = self.enterContext(patch("kubernetes.client.CoreV1Api")).return_value
        api = self.enterContext(patch("kubernetes.client.CustomObjectsApi")).return_value
        docs = yaml.safe_load_all(Path("platform.yaml").read_text())
        runtime = next(doc for doc in docs if doc["kind"] == "TrainingRuntime")
        api.get_namespaced_custom_object.return_value.get.return_value = runtime
        core.read_namespaced_config_map.return_value.data = {"kubeflow_trainer_version": "2.4.0"}
        self.claims = core.create_namespaced_persistent_volume_claim
        self.jobs = api.create_namespaced_custom_object

    def submit(self, source, run, rates, image=None, command=None):
        with patch.dict(os.environ, RUN=run):
            exec(compile(source, "README.md", "exec"), {})  # noqa: S102
        self.assertEqual(self.jobs.call_count, len(rates))
        self.assertEqual(self.claims.call_count, len(rates))
        for i, lr in enumerate(rates, 1):
            trial = f"{run}-{i}"
            ns, claim = self.claims.call_args_list[i - 1].args
            self.assertEqual(ns, "spot-training")
            self.assertEqual(claim["metadata"]["name"], trial)
            self.assertEqual(claim["metadata"]["labels"]["sweep"], run)
            self.assertEqual(claim["spec"]["resources"]["requests"]["storage"], "32Gi")
            _, _, namespace, kind, job = self.jobs.call_args_list[i - 1].args
            self.assertEqual((namespace, kind), (ns, "trainjobs"))
            self.assertEqual(job["metadata"]["name"], trial)
            self.assertEqual(job["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "spot")
            self.assertEqual(job["metadata"]["labels"]["sweep"], run)
            spec = job["spec"]
            self.assertEqual(spec["runtimeRef"]["name"], "spot-torch")
            runtime = spec["runtimePatches"][0]["trainingRuntimeSpec"]
            worker = runtime["template"]["spec"]["replicatedJobs"][0]
            pod = worker["template"]["spec"]["template"]["spec"]
            mounts = pod["containers"][0]["volumeMounts"]
            output = {"name": "output", "persistentVolumeClaim": {"claimName": trial}}
            self.assertIn(output, pod["volumes"])
            self.assertIn({"name": "output", "mountPath": "/output"}, mounts)
            if image:
                self.assertEqual(spec["trainer"]["image"], image)
                self.assertEqual(spec["trainer"]["command"], command)
                self.assertEqual(pod["volumes"], [output])
            else:
                argv = spec["trainer"]["command"]
                self.assertEqual(argv[:2], ["bash", "-ec"])
                self.assertIn("pip install -q --no-compile -r /code/requirements.txt", argv[2])
                self.assertIn('python -u /code/finetune.py "$@"', argv[2])
                subprocess.run(["/bin/bash", "-n"], input=argv[2], text=True, check=True)
                self.assertEqual(argv[3:8], ["qwen", "--lr", lr, "--run-dir", "/output"])
                self.assertIn(
                    {"name": "code", "configMap": {"name": f"code-{run}"}}, pod["volumes"]
                )
                self.assertIn({"name": "code", "mountPath": "/code", "readOnly": True}, mounts)

    def test_first_run_pauses_for_the_manual_stop(self):
        self.submit(SUBMIT, "first", ["0.0001"])
        argv = self.jobs.call_args.args[-1]["spec"]["trainer"]["command"]
        self.assertEqual(argv[8:], ["--drill", "600"])

    def test_both_workers_pause_in_the_two_gpu_example(self):
        rates = ["0.0001", "0.0001"]
        source = re.sub(r"(?m)^rates = .*", f"rates = {rates!r}", SUBMIT)
        self.submit(source, "lora", rates)
        for job in self.jobs.call_args_list:
            argv = job.args[-1]["spec"]["trainer"]["command"]
            self.assertEqual(argv[8:], ["--drill", "600"])

    def test_three_rates(self):
        rates = ["0.00005", "0.0001", "0.0002"]
        source = re.sub(r"(?m)^rates = .*", f"rates = {rates!r}", NORMAL_RUN)
        self.submit(source, "tune", rates)
        for job in self.jobs.call_args_list:
            self.assertNotIn("--drill", job.args[-1]["spec"]["trainer"]["command"])

    def test_local_dataset_is_writable_only_during_upload(self):
        claim, upload = yaml.safe_load_all(Path("input.yaml").read_text())
        name = claim["metadata"]["name"]
        self.assertEqual(upload["spec"]["volumes"][0]["persistentVolumeClaim"], {"claimName": name})
        self.assertEqual(upload["spec"]["containers"][0]["volumeMounts"][0]["mountPath"], "/input")
        block = next(
            b for b in re.findall(r"```python\n(.*?)\n```", README, re.S) if "volumes.append" in b
        )
        source = NORMAL_RUN.replace("    pod =", textwrap.indent(block, "    ") + "\n    pod =")
        self.submit(source, "pilot", ["0.0001"])
        spec = self.jobs.call_args.args[-1]["spec"]
        self.assertEqual(spec["trainer"]["command"][8:], ["--data", "/input/train.jsonl"])
        runtime = spec["runtimePatches"][0]["trainingRuntimeSpec"]
        pod = runtime["template"]["spec"]["replicatedJobs"][0]["template"]["spec"]["template"][
            "spec"
        ]
        self.assertIn(
            {"name": "input", "persistentVolumeClaim": {"claimName": name, "readOnly": True}},
            pod["volumes"],
        )
        self.assertIn(
            {"name": "input", "mountPath": "/input", "readOnly": True},
            pod["containers"][0]["volumeMounts"],
        )

    def test_retry_download_uses_original_claim_read_only(self):
        block = re.search(r"<<YAML\n(.*?)\nYAML\n", README, re.S).group(1)
        reader = yaml.safe_load(
            block.replace("${JOB:?}", "lab-1-r1").replace("${TRIAL:?}", "lab-1")
        )
        self.assertEqual(reader["metadata"]["name"], "read-lab-1-r1")
        pod = reader["spec"]
        self.assertEqual(pod["nodeSelector"], {"node.kubernetes.io/instance-type": "cpu-d3"})
        self.assertEqual(
            pod["volumes"][0]["persistentVolumeClaim"], {"claimName": "lab-1", "readOnly": True}
        )
        self.assertTrue(pod["containers"][0]["volumeMounts"][0]["readOnly"])

    def test_custom_image(self):
        image = "registry.example.org/trainer@sha256:" + "a" * 64
        command = ["python", "-u", "/app/train.py", "--output-dir", "/output"]
        source = re.sub(r"(?m)^image = .*", f"image = {image!r}", SUBMIT)
        source = re.sub(r'(?ms)^start = """.*?"""', "", source)
        source = re.sub(r"(?m)^    command = .*", f"    command = {command!r}", source)
        source = re.sub(r'(?m)^.*"name": "code".*$', "", source)
        self.submit(source, "lab", [None], image, command)
