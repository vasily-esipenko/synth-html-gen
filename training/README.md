# Обучение и оценка

Полу-агентный эксперимент на 17 восстановленных HTML описан в
`../experiments/semi-agent-comparison/README.md`. Его конфиг —
`configs/train-semi-agent-20261114.yaml`; выборка —
`../datasets/semi-agent-invoices-20261114` (500/50/50), адаптер —
`../runs/invoice-lora-semi-agent-20261114/adapter`. Значения меняются эвристиками
только внутри полей с id; обучение и оценка используют окружение прошлого
шаблонного прогона.

```bash
python train.py --config configs/train.yaml --output ../runs/template
python train.py --config configs/train.yaml --train-data ../datasets/agent/metadata.jsonl --output ../runs/agent
python eval.py --config configs/eval.yaml --output ../results/base
python eval.py --config configs/eval.yaml --adapter ../runs/template/adapter --output ../results/template
python eval.py --config configs/eval.yaml --adapter ../runs/agent/adapter --output ../results/agent
```

`configs/eval.yaml` настроен на базовую Qwen3-VL-2B-Instruct из
`/home/ve/gpb/Models/Qwen3-VL-2B-Instruct` и реальные счета из
`../../benchmark/invoices/gt.json` относительно корня репозитория.
Оценка выполняется через Transformers (BF16, SDPA, greedy decoding,
до 4096 новых токенов, изображения до 1048576 пикселей), без vLLM.
Для benchmark используется схема полей из `gt.json`; обучающий промпт
`configs/extract.txt` сохраняет прежнюю схему `gt_parse`.

`eval.py` читает как исходный JSONL-манифест, так и JSON-словарь
`имя изображения → разметка`. Ответы записываются в `predictions.jsonl`,
конфигурация — в `run_config.json`, метрики — в `metrics.json` после каждого
документа. `complete: true` означает, что обработан весь набор.
Продолжение прерванного запуска: добавьте `--resume` с теми же конфигом и
каталогом `--output`.

Метрики: доля валидных JSON, точное совпадение документа, macro и micro F1
полей, precision/recall/F1 каждого поля. Нормализация из `metrics.py`:
регистр игнорируется,
последовательности пробелов сворачиваются; числа, даты и пунктуация сохраняются.
`null` и пустая строка означают отсутствие значения; пустые поля не дают TP.
Товарные строки сравниваются по позиции. При наличии `aug_mapping.json`
дополнительно считаются метрики исходных и аугментированных изображений.
Сохраняются время генерации, число токенов и признак обрезанного ответа.

Для обучения на синтетических счетах текущий `configs/train.yaml` читает
500/50 примеров из `datasets/template-invoices-20261106`. `target_schema: invoice`
преобразует поля DOCX-генератора в схему реального benchmark; `prompt_config`
берёт ровно тот же промпт из `configs/eval.yaml`. Прежняя схема `gt_parse`
доступна без `target_schema`. Синтетические значения и разбиение не используют
разметку реального benchmark.

```bash
python training/train.py --config training/configs/train.yaml
python training/train.py --config training/configs/train.yaml --resume
python training/eval.py --config training/configs/eval.yaml --adapter runs/invoice-lora-20261106/adapter --test-data datasets/template-invoices-20261106/metadata.test.jsonl --target-schema invoice --output results/invoice-lora-20261106-synthetic
python training/eval.py --config training/configs/eval.yaml --adapter runs/invoice-lora-20261106/adapter --output results/invoice-lora-20261106-real
```

Адаптер сохраняется в `runs/invoice-lora-20261106/adapter` после выбора лучшего
checkpoint по validation loss. `run.json` фиксирует конфигурацию и хеши train/val
манифестов. `--resume` обучения продолжает последний checkpoint с тем же конфигом.
Конвейер запуска от 2026-11-06 работает в tmux `invoice-lora-20261106`;
его логи — `results/invoice-lora-pipeline-20261106/{pipeline,generator}.log`.
Перед полным обучением проверяются обратный проход LoRA и отсутствие одинаковых
изображений в трёх синтетических split. После обучения автоматически запускаются
оба eval, после завершения или ошибки восстанавливается контейнер Gemma.

Матрица 250/500 для четырёх способов синтетики описана в
[`experiments/size-ablation-250-20261121`](../experiments/size-ablation-250-20261121/README.md).
Новые адаптеры используют одни и те же 250 ID из исходных train500 (seed 42),
прежние validation/test и фактические параметры соответствующих обучений на 500.
Очередь в tmux `size-ablation-250-20261121` сначала обучает все четыре адаптера,
затем запускает real90 и исходный synthetic50 каждого способа.
Сравнение обновляется в `results/size-ablation-250-20261121/comparison.md`.

Оценка сохранённых real90 без повторного инференса:

- `experiments/metric-protocol-20261122/run.sh` — фиксированные 35 полей,
  Micro P/R/F1, неизвестные ключи и закрытая JSON-схема.
- `experiments/paired-bootstrap-20261122/run.sh` — 5000 парных кластерных
  повторов для разностей метрик, разбор по полям/документам и примеры ошибок.
  Оригиналы, аугментации и точные дубли объединяются в семейства; зависимости
  между разными неизвестными бланками остаются ограничением.

Основные отчёты: `results/metric-protocol-20261122/comparison.md` и
`results/paired-bootstrap-20261122/report.md`. Исходные метрики сохраняются.
