# Артефакты работы

Для просмотра на GitHub достаточно README и [ноутбука](../notebooks/01_results.ipynb) с сохраненными выводами. Для пересчёта сравнения real90 достаточно кода и одного файла `notebooks/real90.npz`. В нем лежат счетчики ошибок, обезличенные номера групп и сводки прогонов.

Примеры счетов, которые использовались для референсов для HTML-репрезентации LLM-моделью лежат в datasets/`generation_sources`

Тестовый сет со счетами на оплату лежит в `datasets/invoices_gt`

Синтетические датасеты:
1. на основе эвристических шаблонов (docx + кодовая генерация), лежат в `datasets/template-invoices`
2. на основе LLM генерации: HTML + эверистик, лежат в `datasets/semi-agents-invoices`
3. на основе LLM генерации: HTML + LLM заполнение полей, лежат в `datasets/semi-agents-invoices-llm`
4. на основе LLM генерации: HTML + агенсткое изменение, лежат в  `datasets/agent-edits-invoices`
