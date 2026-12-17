# DOCX-генератор

Программный контроль для курсовой. Генератор заполняет DOCX-шаблон, преобразует его в PDF через LibreOffice, рендерит JPEG и сохраняет JSON-разметку и манифесты.

Для генерации нужны LibreOffice в PATH и Python 3.12. Из корня проекта:

```bash
python -m pip install PyMuPDF docxtpl Faker Jinja2 num2words Pillow PyYAML
python template-synth-gen/generate.py --limit 2
```
