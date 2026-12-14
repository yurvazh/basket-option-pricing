# Moment matching и MLP

Сравниваем цены европейского call на арифметическую корзину из шести синтетических активов. Для всех вариантов используем годовую ковариацию, оценённую по 64 прошлым дневным доходностям.

## Варианты эксперимента

- **MM2 и MM3.** Формулы по двум и трём моментам после подстановки оценённой ковариации. Вывод приведён в [Part4](../Part4%3A%20Moment%20Matching/Part4%3A%20Moment%20Matching.pdf).
- **Прямая MLP.** Цель — нормированная цена целиком. В базовом варианте семь признаков. В трёх дополнительных вариантах добавляем нормированную цену MM2, нормированную цену MM3 или обе цены.
- **Гибрид.** Цена MM2 или MM3 входит в итоговую оценку с коэффициентом один. Цель MLP — остаток между численной и аналитической ценой в долях стоимости корзины.

Семь исходных признаков описаны в [Part5](../Part5%3A%20MLP/Part5%3A%20MLP.pdf). Во всех вариантах одна архитектура, три скрытых слоя 64, 64 и 32 с ReLU и оптимизатор Adam. Стандартизация и масштаб цели подгоняются по train, эпоху выбираем по validation. Для результата цены проецируются на безарбитражный интервал. Веса моделей и метрики сырых выходов также сохранены.

## Эталон и результаты

Метки получены методом RQMC с независимыми скремблированиями Соболя. В основном сравнении на train, validation и test используются соответственно 4 × 2 048, 8 × 4 096 и 8 × 8 192 точек на контракт. Размеры выборок — 12 000, 1 200 и 1 800. Тест использует отдельный seed генерации контрактов.

| Разбиение | Медианная SE, б.п. | Среднеквадратичная SE, б.п. |
| --- | ---: | ---: |
| Train | 1,07 | 1,87 |
| Validation | 0,50 | 0,79 |
| Test | 0,29 | 0,47 |

Два независимых расчёта на одних тестовых контрактах дали расхождение 0,67 б.п. по RMSE. По стандартным ошибкам двух расчётов ожидаемое расхождение составляет 0,67 б.п. Среднеквадратичная SE одного эталона примерно в 2,6 раза меньше тестового RMSE лучшего гибрида. [Численная проверка](results/reference_noise.csv)

В таблице медианы по трём seed обучения. Для формулы значение одно.

| Метод | MAE, б.п. | RMSE, б.п. |
| --- | ---: | ---: |
| Moment matching, три момента | 3,28 | 6,49 |
| Прямая MLP, 7 исходных признаков | 5,46 | 7,76 |
| Прямая MLP с ценой MM2 | 4,51 | 6,67 |
| Прямая MLP с ценой MM3 | 4,98 | 6,71 |
| Прямая MLP с обеими ценами | 3,94 | 5,69 |
| MM3 с MLP-поправкой | 0,66 | 1,22 |

При добавлении обеих формульных цен MAE прямой сети снизилась на всех трёх seed. По MAE формула MM3 точнее, а по RMSE выигрывает прямая MLP с обеими ценами. На seed 6194 гибрид MM3 + MLP уменьшил MAE формулы на 2,63 б.п. Парный бутстрэп-интервал по контрактам от 2,40 до 2,87 б.п. Оценки относятся к данной синтетической модели и шестимерным корзинам.

[Оценки по seed](results/seed_sensitivity.csv) · [Предсказания по контрактам](results/test_predictions.csv) · [Метрики по всем признакам](../Part5%3A%20MLP/results/price_feature_scores.csv)

## Точность обучающих меток

В отдельном прогоне пересчитали метки тех же 12 000 обучающих контрактов с бюджетом 8 × 8 192 вместо 4 × 2 048. Для MM3 + MLP сохранили настройки обучения, три seed, 1 200 валидационных и 1 800 тестовых контрактов с их численными ценами.

| Бюджет на обучающий контракт | RMS стандартной ошибки метки, б.п. | Медианный RMSE на тесте, б.п. |
| --- | ---: | ---: |
| 4 × 2 048 | 1,873 | 1,216 |
| 8 × 8 192 | 0,449 | 1,029 |

Точность выросла на всех трёх seed. Медианный RMSE снизился на 15,3%. При повторном независимом расчёте эталона на тех же тестовых контрактах медианный RMSE снизился с 1,257 до 1,049 б.п. [RMSE по seed](results/sobol_train_budget.csv) · [Стандартные ошибки меток](results/sobol_train_budget_noise.csv)

## Как повторить

Из корня репозитория в окружении и с данными первого [MLP-эксперимента](../Part5%3A%20MLP/README.md):

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/moment_feature_ablation/refs_rqmc

python -m thesis.dataset_generation.code.generate \
    --config 'Part5: MLP/code/config/moment_feature_test.json' \
    --output runs/moment_feature_ablation/test

python -m thesis.hybrids.code.labels --data runs/basket_mlp/data/train \
    --output runs/moment_feature_ablation/refs_rqmc/train.npz --seed 93111 --power 11 --repeats 4
python -m thesis.hybrids.code.labels --data runs/basket_mlp/data/validation \
    --output runs/moment_feature_ablation/refs_rqmc/validation.npz --seed 93112 --power 12 --repeats 8
python -m thesis.hybrids.code.labels --data runs/moment_feature_ablation/test \
    --output runs/moment_feature_ablation/refs_rqmc/test.npz --seed 93114 --power 13 --repeats 8

python -m thesis.hybrids.code.labels --data runs/moment_feature_ablation/test \
    --output runs/moment_feature_ablation/refs_rqmc/test_repeat.npz --seed 94625 --power 13 --repeats 8

for seed in 6194 14417 8423; do
    python -m thesis.hybrids.code.run \
        --train runs/basket_mlp/data/train --validation runs/basket_mlp/data/validation \
        --test runs/moment_feature_ablation/test \
        --references runs/moment_feature_ablation/refs_rqmc \
        --original-model 'Part5: MLP/results/model.joblib' --price-features \
        --seed "$seed" --output "runs/moment_feature_ablation/sobol_seed_$seed"
done

python -m unittest thesis.hybrids.code.test_models -v
```

Аргумент `--original-model` можно пропустить. Если данные и метки уже рассчитаны, достаточно запустить обучение с новым каталогом `--output`. Код подготовки сводных файлов и графиков находится в `build_report_assets.py` в корне проекта.

Чтобы повторить сравнение точности меток, нужны исходные данные и четыре файла эталонных цен из команд выше. Обучение остальных моделей из цикла можно пропустить.

```bash
mkdir -p runs/sobol_train_8x8192
python -m thesis.hybrids.code.labels --data runs/basket_mlp/data/train \
    --output runs/sobol_train_8x8192/train.npz --seed 93111 --power 13 --repeats 8
python -m thesis.hybrids.code.compare_sobol_budget \
    --train runs/basket_mlp/data/train --validation runs/basket_mlp/data/validation \
    --test runs/moment_feature_ablation/test --references runs/moment_feature_ablation/refs_rqmc \
    --new-train runs/sobol_train_8x8192/train.npz --output runs/sobol_train_8x8192/reproduction
```
