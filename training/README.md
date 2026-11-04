# Обучение и оценка

```bash
python train.py --config configs/train.yaml --output ../runs/template
python train.py --config configs/train.yaml --train-data ../datasets/agent/metadata.jsonl --output ../runs/agent
python eval.py --config configs/eval.yaml --output ../results/base
python eval.py --config configs/eval.yaml --adapter ../runs/template/adapter --output ../results/template
python eval.py --config configs/eval.yaml --adapter ../runs/agent/adapter --output ../results/agent
```
