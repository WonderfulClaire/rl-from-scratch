.PHONY: help setup smoke deep-smoke demo-rlhf demo-agentic compile

PYTHON ?= python3

help: ## Show available commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install full dependencies (NumPy, PyTorch, Gymnasium, Matplotlib)
	$(PYTHON) -m pip install -r requirements.txt

smoke: ## Run fast deterministic tabular + Chapter 12 smoke tests (NumPy only)
	$(PYTHON) tests/smoke_test.py

deep-smoke: ## Run deep RL chapters smoke tests (requires PyTorch/Gymnasium)
	$(PYTHON) tests/smoke_deep.py

demo-rlhf: ## Run Chapter 10 RLHF / PPO / GRPO / DPO numerical mechanism demo
	$(PYTHON) 10_rlhf_dpo_grpo/mechanism_demo.py
	$(PYTHON) 10_rlhf_dpo_grpo/post_training_zoo.py

demo-agentic: ## Run Chapter 12 reward-hacking and multi-turn credit demos
	$(PYTHON) 12_agentic_post_training/agentic_grpo_demo.py
	$(PYTHON) 12_agentic_post_training/multiturn_credit_demo.py

compile: ## Byte-compile all Python modules to catch syntax errors
	$(PYTHON) -c "import compileall, sys; sys.exit(0 if compileall.compile_dir('.', quiet=1) else 1)"
