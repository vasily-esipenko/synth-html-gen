# LoRA и оценка

Для нового обучения нужны веса Qwen3-VL-2B-Instruct, GPU и изображения с разметкой

## Входные данные

Обучение принимает JSONL с `file_name` и `ground_truth` для каждого изображения. Путь к изображению считается от манифеста. Поддерживаются словарь разметки и строка с его JSON-представлением. Конфигурация `target_schema: invoice` переводит разметку DOCX-генератора в целевую схему

Оценка принимает тот же JSONL или JSON-словарь `имя изображения -> разметка`. Изображения для JSON-словаря лежат рядом с файлом разметки. Промпт и схема полей заданы в [eval.yaml](configs/eval.yaml)

## Запуск

Для своего запуска надо скопировать YAML в том же каталоге и задать `model.name` с локальным путем к весам или идентификатором модели, `data.train`, `data.validation`, `data.test` и `training.output_dir` в соответствующих файлах. Относительные пути вычисляются от файла конфига. Окружение экспериментов описано в [requirements.txt](../requirements.txt), сборки PyTorch в нем рассчитаны на Linux с ROCm

```bash
python training/train.py --config training/configs/train-local.yaml
python training/eval.py --config training/configs/eval-local.yaml --output runs/eval-base
python training/eval.py --config training/configs/eval-local.yaml \
  --adapter runs/invoice-lora-local/adapter --output runs/eval-lora
```
