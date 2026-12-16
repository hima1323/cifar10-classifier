.PHONY: install test lint smoke train train-cnn train-strong report report-full demo weights

install:
	pip install -e ".[dev,demo]"

test:
	pytest

lint:
	ruff check src tests app scripts

smoke:
	python -m cifar10cls.train --config configs/smoke.yaml
	python -m cifar10cls.evaluate --checkpoint runs/smoke/best.pt --out runs/smoke/report --fake-data --num-workers 0

train:
	python -m cifar10cls.train --config configs/resnet18.yaml

train-cnn:
	python -m cifar10cls.train --config configs/simple_cnn.yaml

train-strong:
	python -m cifar10cls.train --config configs/resnet18_strong.yaml

report:
	python -m cifar10cls.evaluate --checkpoint runs/resnet18/best.pt --out docs/figures --tta
	python scripts/update_readme.py docs/figures/metrics.json

report-full:
	python -m cifar10cls.evaluate --checkpoint runs/resnet18/best.pt --out docs/figures --tta --robustness
	python scripts/update_readme.py docs/figures/metrics.json

weights: report
	python scripts/export_weights.py runs/resnet18/best.pt weights/resnet18_cifar10.pt --metrics docs/figures/metrics.json

demo:
	streamlit run app/app.py
