# Overview

Twinkle provides a complete HTTP Server/Client architecture. It deploys a model as a service and completes training, inference, and other tasks through remote calls from the client. This architecture decouples **model hosting (server)** from **training logic (client)**, so that multiple users can share the same base model for training.

## Core concepts

- **Server**: deployed on Ray Serve, hosts the model weights and the inference/training compute. The server manages model loading, forward/backward passes, weight saving, sampling and inference, and so on. The same server supports connections from both the Twinkle Client and the Tinker Client at the same time.
- **Client**: runs locally and handles data preparation, training loop orchestration, hyperparameter configuration, and so on. The client talks to the server over HTTP and sends data and commands.

### Model backends

Model loading supports three backends:

| Backend | backend | Description |
|------|---------|------|
| **Transformers** | `transformers` | Built on HuggingFace Transformers; suited to most scenarios |
| **Megatron** | `megatron` | Built on Megatron-LM; suited to very large-scale model training and supports more efficient parallel strategies |
| **Mock** | `mock` | Numpy-only simulated backend, for CPU-only development and testing |

### Two client modes

| Client | Initialization | Description |
|--------|---------|------|
| **Twinkle Client** | `init_twinkle_client` | Native client. To migrate local training code to remote calls, change the component imports from `twinkle.<subpackage>` to `twinkle_client.<same subpackage>` (for example, `twinkle.model` → `twinkle_client.model`); the `twinkle_client` top level only exports the initialization entry, and the classes live in the subpackage of the same name |
| **Tinker Client** | `init_tinker_client` | Patches the Tinker SDK so that existing Tinker training code can be reused as is |

## How to choose

### Client mode

| Scenario | Recommendation |
|------|------|
| You have local Twinkle training code and want to move to remote | Twinkle Client: only the import paths change |
| You have Tinker training code and want to reuse it | Tinker Client: only needs the initialization patch |
| New project | Twinkle Client: simpler API |

### Model backend

| Scenario | Recommendation |
|------|------|
| Small and medium-sized models such as 7B/14B | Transformers backend (`backend: transformers`) |
| Very large-scale models that need advanced parallel strategies | Megatron backend (`backend: megatron`) |
| Quick experiments and prototype validation | Transformers backend (`backend: transformers`) |
| CPU-only development/testing | Mock backend (`backend: mock`) |

## Cookbook reference

Complete runnable examples are in the `cookbook/` directory:

```
cookbook/
├── observability/                  # Observability (Grafana + OTLP)
│   ├── docker-compose.yaml         # Start the LGTM stack with one command
│   └── README.md
├── client/
│   ├── server/                     # Server launch configurations
│   │   ├── transformer/            # Transformers backend
│   │   │   ├── run.sh
│   │   │   ├── server_config.yaml
│   │   │   ├── server_config_hybrid_lora.yaml
│   │   │   ├── server_config_seq_cls.yaml
│   │   │   └── distillation.yaml
│   │   └── megatron/               # Megatron backend
│   │       ├── run.sh
│   │       ├── server_config.yaml
│   │       ├── server_config_4b.yaml
│   │       └── server_config_h20_3x8.yaml
│   ├── twinkle/                    # Twinkle Client examples
│   │   ├── dpo.py                  # DPO training client
│   │   ├── embedding.py            # Embedding training client
│   │   ├── multi_modal.py          # Multimodal training client
│   │   ├── multi_turn_rollout.py   # Multi-turn rollout client
│   │   ├── sample.py               # Inference sampling client
│   │   ├── self_cognition.py       # Self-cognition training client
│   │   ├── hybrid_self_cognition.py  # Hybrid LoRA self-cognition
│   │   ├── short_math_grpo.py      # GRPO math training client
│   │   ├── online_distillation.py  # Online distillation client
│   │   ├── seq_cls.py / reranker.py / prepare_seq_cls_model.py  # Classification and ranking
│   │   └── upload_to_hub.py        # Checkpoint upload client
│   ├── tinker/                     # Tinker Client examples
│   │   ├── dpo.py                  # DPO training client
│   │   ├── lora.py                 # LoRA training client
│   │   ├── multi_modal.py          # Multimodal training client
│   │   ├── sample.py               # Inference sampling client
│   │   ├── self_cognition.py       # Self-cognition training client
│   │   ├── short_math_grpo.py      # GRPO math training client
│   │   └── upload_to_hub.py        # Checkpoint upload client
│   ├── async_rl/                   # Async RL client examples (streaming / E2B multi-turn GRPO, etc.)
│   └── swift_model/                # Server example that uses the swift template loader
└── ...                             # Local training examples such as rl / rsi / megatron / transformers
```

Steps to run:

```bash
# 1. Start the server first
twinkle-server launch -c cookbook/client/server/transformer/server_config.yaml

# 2. Configure the client in another terminal
export TWINKLE_SERVER_URL=http://localhost:8000
export TWINKLE_SERVER_TOKEN=EMPTY_TOKEN
export TWINKLE_MODEL_ID=Qwen/Qwen3.5-4B

# 3. Run a Tinker Client example
python cookbook/client/tinker/self_cognition.py

# Or use the Twinkle Client
python cookbook/client/twinkle/self_cognition.py
```

The same set of examples also works with the ModelScope hosted service; you only need to switch the environment variables:

```bash
export TWINKLE_SERVER_URL=https://www.modelscope.cn/twinkle
export TWINKLE_SERVER_TOKEN="$MODELSCOPE_TOKEN"
export TWINKLE_MODEL_ID=Qwen/Qwen3.8-27B
```
