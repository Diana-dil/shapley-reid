# Shapley-ReID PRCC

Run on PRCC as a proxy for uniform-worker Re-ID.

```bash
pip install -r requirements.txt
python experiments/prepare_prcc_annotations.py --root data/PRCC
python experiments/check_dataset.py --config configs/prcc_config.yaml
python experiments/run_real_dataset_experiment.py --config configs/prcc_config.yaml
```

Outputs: `results/prcc_metrics.csv`, `results/shapley_values.csv`, `results/shapley_values.png`.

## Дополнительные эксперименты для более сильного доказательства

После основного запуска можно получить более убедительные таблицы:

```bash
python experiments/run_ablation_experiment.py --config configs/prcc_config.yaml
python experiments/run_alpha_sweep.py --config configs/prcc_config.yaml
python experiments/run_prcc_clothes_changing_test.py --config configs/prcc_config.yaml
```

Файлы результатов:

```text
results/ablation_results.csv
results/alpha_sweep_results.csv
results/prcc_camera_stress_results.csv
```

Смысл:

- `ablation_results.csv` показывает вклад отдельных признаков и коалиций;
- `alpha_sweep_results.csv` показывает, при какой силе Shapley-коррекции результат максимален;
- `prcc_camera_stress_results.csv` отдельно сравнивает same-clothes и clothes-changing сценарии PRCC.
