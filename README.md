# Уравнение Пуассона: вариант 2 — SEQ, OpenMP, MPI, MPI+OpenMP, MPI+CUDA

Репозиторий содержит исходный код, сценарии запуска на Polus, агрегированные результаты экспериментов, журналы и единый отчёт.

## Сборка на Polus

```bash
module unload SpectrumMPI/10.1.0 2>/dev/null || true
module load OpenMPI/4.0.0
make clean
make ARCH=sm_60 HOST_COMP=mpicc all
```

Компиляция для совместимости с cc 3.5: `make ARCH=sm_35 HOST_COMP=mpicc all` (реальное выполнение на устройстве cc 3.5 отдельно не подтверждено).

## Проверки и сравнительные запуски

```bash
bash scripts/submit_gpu2026.sh --checks
bash scripts/submit_gpu2026.sh --accuracy
REPEATS=3 bash scripts/submit_gpu2026.sh --stage3
BIG_M=6400 BIG_N=9600 STEPS=60 REPEATS=3 bash scripts/submit_gpu2026.sh --full
```

Сценарии отправляют задачи в LSF. Результаты существующих экспериментов доступны в `results/checks`, `results/accuracy`, `results/hybrid`, `results/comparison`.

## Отдельное исследование памяти P100

```bash
BIG_M=12000 BIG_N=18000 STEPS=60 bash scripts/submit_memory_audit.sh
```

Сводка и сырые замеры находятся в `results/memory_audit`. На сетке 12000×18000 максимальная наблюдённая занятость составляет 72,57% на одном GPU и по 37,14% на двух GPU. Это **не подтверждает** строгое требование о почти полном заполнении памяти каждого устройства.

Для `summarize_memory_audit.py` предусмотрена совместимость с системным Python на Polus. Запускать обработчик: `python scripts/summarize_memory_audit.py "$RUN"`.

## Интерпретация результатов

Замеры по 60 фиксированным итерациям сравнивают производительность **одинаковой работы** и сами по себе не доказывают сходимость. Численная корректность подтверждается отдельно. Время CUDA-решателя (`solver_s`) и полное время процесса нулевого ранга (`Total program rank0`) имеют разный смысл. Подробный разбор — в `report/Artemov_Arseniy_GPU2026_report.pdf`.

## Состав проекта

- `src/`, `cpu_reference/`, `common/` — вычислительные реализации и единая геометрия.
- `scripts/` — LSF, сбор статистики, сравнение и графики.
- `results/` — сводки и журналы контрольных и сравнительных прогонов.
- `report/` — единый отчёт DOCX/PDF.
- `docs/` — выданные методические указания.

Для автоматизации запусков и обработки журналов применялся ChatGPT (OpenAI). Вычисления выполнены на Polus. Ссылка на опубликованный репозиторий добавляется после фактического размещения на GitHub.
