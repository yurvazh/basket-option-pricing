# Оценка стоимости опционов на несколько активов

Бакалаврский диплом о ценообразовании европейского call на арифметическую корзину. Расчёты используют синтетическую историю активов и риск-нейтральные сценарии. [План диплома](plan.md).

| Раздел | Код | Проверяемые результаты | Отчёт |
| --- | --- | --- | --- |
| Генерация датасета | [code](dataset_generation/code/) | [Сводка и контрольный датасет](dataset_generation/results/) | [PDF](dataset_generation/description.pdf) · [LaTeX](dataset_generation/description.tex) |
| Monte Carlo и RQMC | [code](monte_carlo/code/) | [Сходимость и ошибка по бюджетам](monte_carlo/results/) | [PDF](monte_carlo/description.pdf) · [LaTeX](monte_carlo/description.tex) |
| Оценка корреляций | [code](correlation_estimation/code/) | [Точность матриц и влияние на цену](correlation_estimation/results/) | [PDF](correlation_estimation/description.pdf) · [LaTeX](correlation_estimation/description.tex) |
| Moment Matching | [code](moment_matching/code/) | [Сравнение формул по двум и трём моментам](moment_matching/results/) | [PDF](moment_matching/description.pdf) · [LaTeX](moment_matching/description.tex) |
| MLP | [code](mlp/code/) | [Метрики, кривые обучения и модель](mlp/results/) | [PDF](mlp/description.pdf) · [LaTeX](mlp/description.tex) |
| Комбинации | [code](hybrids/code/) | [Поправки к формуле, предсказания и веса](hybrids/results/) | [PDF](hybrids/description.pdf) · [LaTeX](hybrids/description.tex) |

## Воспроизведение

- [Генерация](dataset_generation/README.md)
- [Первый эксперимент с MC, RQMC и MLP](mlp/README.md)
- [Пилот по историческим корреляциям](correlation_estimation/README.md)
- [Сравнение moment matching и гибридов](hybrids/README.md)

Команды Python запускаются из корня репозитория. Полные истории и прогоны находятся в локальном каталоге `runs/`, который Git игнорирует. В `results/` каждого раздела версионируются таблицы, графики и компактные артефакты, на которых основаны отчёты.

С готовыми графиками отчёты пересобираются командой `./build_reports.sh` с установленным Tectonic и шрифтом DejaVu Serif либо Times New Roman. Общая вёрстка хранится в [report_style.tex](report_style.tex). Для обновления таблиц и графиков после воспроизведения исходных прогонов служит [build_report_assets.py](build_report_assets.py).
