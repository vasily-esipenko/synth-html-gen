# Артефакты работы

Для просмотра на GitHub достаточно README и [ноутбука](../notebooks/01_results.ipynb) с сохраненными выводами. Для пересчёта сравнения real90 достаточно кода и одного файла `notebooks/real90.npz`. В нем лежат счетчики ошибок, обезличенные номера групп и сводки прогонов.

## Датасеты

В [datasets](../datasets/) лежат шесть архивов Git LFS. Каждый архив распаковывается в одноимённую папку. Чтобы получить все наборы после клонирования, выполните из корня репозитория

```bash
git lfs pull
for archive in datasets/*.tar.gz; do
    tar -xzf "$archive" -C datasets
done
```

| Архив | Содержимое |
|---|---|
| `generation_sources.tar.gz` | 20 исходных сканов для восстановления HTML-макетов |
| `invoices_gt.tar.gz` | 90 реальных счетов с разметкой для тестирования |
| `template-invoices.tar.gz` | 600 счетов по шаблону DOCX |
| `semi-agent-invoices.tar.gz` | 600 счетов на основе HTML-макетов с заполнением по правилам |
| `semi-agent-invoices-llm.tar.gz` | 600 счетов на основе HTML-макетов со значениями от LLM |
| `agent-edits-invoices.tar.gz` | 600 счетов с агентскими правками HTML и оформления |
