# HTML-генератор

Генератор восстанавливает HTML-макет из изображения, меняет значения или HTML и рендерит синтетический счет на оплату. Разметка извлекается из HTML

Для генерации с моделью нужен OpenAI-совместимый API с поддержкой изображений

Из корня проекта в окружении Python 3.12:

```bash
python -m pip install -e ./synth-common -e ./agent-generation
python -m playwright install chromium
```

Пример пути к документу:

```json
{"document_id": "invoice_01", "file_name": "invoice_01.png"}
```

```bash
agent-synth templates --config agent-generation/config-local.yaml --limit 1
agent-synth variants --config agent-generation/config-local.yaml --count 2
```

Этапы сохраняют HTML, изображения и разметку в каталоге `output`. 

Все варианты генерации, вошедшие в курсовую, описаны в [протоколе](../docs/exp.md)
