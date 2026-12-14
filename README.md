# Оценка стоимости опционов на несколько активов

Бакалаврский диплом о ценообразовании европейского call на арифметическую корзину. Расчёты используют синтетическую историю активов и риск-нейтральные сценарии. [План диплома](plan.md).

**[Current Version](Current%20Version.pdf)** — все семь частей в порядке чтения, с закладками.

| Часть | Код | Результаты | Отчёт |
| --- | --- | --- | --- |
| Part0: Постановка задачи | [code](./Part0%3A%20Problem%20Statement/code/) | [График и пример выплаты](./Part0%3A%20Problem%20Statement/results/) | [PDF](./Part0%3A%20Problem%20Statement/Part0%3A%20Problem%20Statement.pdf) · [LaTeX](./Part0%3A%20Problem%20Statement/Part0%3A%20Problem%20Statement.tex) |
| Part1: Генерация датасета | [code](./Part1%3A%20Dataset%20Generation/code/) | [Сводка и контрольный датасет](./Part1%3A%20Dataset%20Generation/results/) | [PDF](./Part1%3A%20Dataset%20Generation/Part1%3A%20Dataset%20Generation.pdf) · [LaTeX](./Part1%3A%20Dataset%20Generation/Part1%3A%20Dataset%20Generation.tex) |
| Part2: Monte Carlo и RQMC | [code](./Part2%3A%20Monte%20Carlo/code/) | [Сходимость и ошибка по бюджетам](./Part2%3A%20Monte%20Carlo/results/) | [PDF](./Part2%3A%20Monte%20Carlo/Part2%3A%20Monte%20Carlo.pdf) · [LaTeX](./Part2%3A%20Monte%20Carlo/Part2%3A%20Monte%20Carlo.tex) |
| Part3: Оценка корреляций | [code](./Part3%3A%20Correlation%20Estimation/code/) | [Точность матриц и влияние на цену](./Part3%3A%20Correlation%20Estimation/results/) | [PDF](./Part3%3A%20Correlation%20Estimation/Part3%3A%20Correlation%20Estimation.pdf) · [LaTeX](./Part3%3A%20Correlation%20Estimation/Part3%3A%20Correlation%20Estimation.tex) |
| Part4: Moment Matching | [code](./Part4%3A%20Moment%20Matching/code/) | [Сравнение формул по двум и трём моментам](./Part4%3A%20Moment%20Matching/results/) | [PDF](./Part4%3A%20Moment%20Matching/Part4%3A%20Moment%20Matching.pdf) · [LaTeX](./Part4%3A%20Moment%20Matching/Part4%3A%20Moment%20Matching.tex) |
| Part5: MLP | [code](./Part5%3A%20MLP/code/) | [Метрики, кривые обучения и модель](./Part5%3A%20MLP/results/) | [PDF](./Part5%3A%20MLP/Part5%3A%20MLP.pdf) · [LaTeX](./Part5%3A%20MLP/Part5%3A%20MLP.tex) |
| Part6: Комбинации | [code](./Part6%3A%20Hybrid%20Models/code/) | [Поправки к формуле, предсказания и веса](./Part6%3A%20Hybrid%20Models/results/) | [PDF](./Part6%3A%20Hybrid%20Models/Part6%3A%20Hybrid%20Models.pdf) · [LaTeX](./Part6%3A%20Hybrid%20Models/Part6%3A%20Hybrid%20Models.tex) |

## Воспроизведение

- [Генерация](./Part1%3A%20Dataset%20Generation/README.md)
- [Первый эксперимент с MC, RQMC и MLP](./Part5%3A%20MLP/README.md)
- [Пилот по историческим корреляциям](./Part3%3A%20Correlation%20Estimation/README.md)
- [Сравнение moment matching и гибридов](./Part6%3A%20Hybrid%20Models/README.md)

Команды Python запускаются из корня репозитория через пространство имён `thesis`. Полные истории и прогоны лежат в локальном `runs/`. В `results/` каждого раздела версионируются таблицы, графики и компактные артефакты.

## Сборка отчётов

Скрипт собирает семь PDF из LaTeX, затем обновляет `Current Version.pdf`. Для сборки нужны Tectonic, DejaVu Serif либо Times New Roman и Python с `pypdf`.

```bash
python3 -m pip install pypdf
./build_reports.sh
```

После обновления результатов экспериментальных прогонов графики и таблицы можно пересобрать командой `python build_report_assets.py`. Общая вёрстка хранится в [report_style.tex](report_style.tex).

Двоеточия в названиях частей поддерживаются на macOS и Linux. Для работы с файлами на Windows можно использовать Git внутри файловой системы WSL.
