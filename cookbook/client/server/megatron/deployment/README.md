# H20 GPU Runtime

The H20 image pins ms-swift in `Dockerfile.gpu`. Its worker setup hook registers Swift templates and processors. The NAS release pins the Twinkle commit and the reviewed `server_config_h20_3x8.yaml` for all three ranks. Swift clients set `--backend megatron` for a Megatron training route.

## Build and check

Run from the release commit on a Linux amd64 builder with access to the registry.

```sh
bash cookbook/client/server/megatron/deployment/build-and-push-gpu-image.sh
```

The script builds from Git, verifies package revisions, imports the worker hook, checks the H20 YAML, runs Qwen4 CPU preflight and pushes a candidate tag. Save the pushed digest. Run the same script with `--verify` on a test host with two available GPUs for the Qwen4 LoRA training and sampling check. Use `--verify-full` for the four-GPU check against the full model.

## Release on Spectrum

Use the existing GPU deployment and stage the candidate on its shared application volume. Substitute the release root read from the active Runtime and use the checked-out release commit.

```sh
release_cli=cookbook/client/server/megatron/deployment/spectrum_release.py
release_yaml=cookbook/client/server/megatron/server_config_h20_3x8.yaml
release_id=$(python3 "$release_cli" --root "$RELEASE_ROOT" stage "$(git rev-parse HEAD)" --repo "$PWD" --config "$release_yaml")
python3 "$release_cli" --root "$RELEASE_ROOT" status
```

For a dependency update, drain work and stop the active release with `stop --drained`. Verify all ranks stopped, update the original GPU deployment to the new Runtime, read back its mount and image, and activate the staged ID with `switch "$release_id" --drained`. For a source-only update, use the same Runtime and issue the switch after drainage. Use a reviewed platform rollout strategy when the pool has room for only one group.

The GPU Runtime starts `spectrum_release.py --root "$RELEASE_ROOT" run --launcher /usr/local/bin/twinkle-runtime`. The GPU image installs the launcher with support for `spectrum-group` at this path.

If the GPU Head IP changes, reload the upstream in the active CPU Gateway container and verify that its Nginx master, EAS service and credentials remain in place. Verify the GPU release and business endpoints before running one-step Swift training, Qwen4 GRPO and native Twinkle sampling through the intended Gateway.
