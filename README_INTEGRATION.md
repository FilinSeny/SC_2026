# Вариант 2 — единая база MPI+OpenMP и MPI+CUDA

**Артемов Арсений.** Все версии вычисляют `-Δu=1` на треугольнике `(0,0),(1,0),(-1,1)` с `sin(x+y)` на границе прямоугольника. Штрафные коэффициенты фиктивной области, декомпозиция MPI, вычисление площади пересечения и запись CSV определены **единожды** в `common/variant2_domain.hpp`.

`cpu_reference/src/mpi_solver.cpp` содержит CPU PCG, распараллеленный MPI+OpenMP, и включает общий заголовок; `src/cuda_main.cu` использует тот же Domain, собирает Q/B/invDiag на CPU и выполняет PCG в FP64 на устройстве. CUDA-ядра используют warp-shuffle редукцию без `__shared__`, cuBLAS или cuSPARSE. GPU-версия поддерживает один/два MPI-ранга на одном/двух P100, обмен halo через host staging и MPI.

## Сборка на Polus

```
module unload SpectrumMPI/10.1.0 2>/dev/null || true
module load OpenMPI/4.0.0
make clean
make ARCH=sm_35 HOST_COMP=mpicc all
make clean
make ARCH=sm_60 HOST_COMP=mpicc all
```

Не используйте `mpisubmit.pl`: он может подключать Spectrum MPI. Используйте `scripts/submit_gpu2026.sh`, который запускает OpenMPI через LSF `bsub`.

Порядок:

```
bash scripts/submit_gpu2026.sh --checks
# Дождитесь выполнения (bjobs -a), затем
python3 scripts/collect_gpu2026.py "$(cat last_gpu2026_run.txt)"

bash scripts/submit_gpu2026.sh --accuracy
bash scripts/submit_gpu2026.sh --stage3
bash scripts/submit_gpu2026.sh --probe
# Только после проверки точности и объёма памяти:
BIG_M=12000 BIG_N=18000 STEPS=60 REPEATS=3 bash scripts/submit_gpu2026.sh --full
```

Сетка `12000×18000` приведена **только как стартовый пример**: перед длительным тестом выберите безопасный объём по фактической свободной GPU-памяти (`scripts/choose_grid.py`). Запуски на Polus **не выполнены** в среде подготовки этого архива; численная корректность GPU после интеграции требует проверки.

## Проверка, что CPU/GPU решают одну задачу

```
python3 scripts/compare_cpu_cuda.py path/to/seq_80x80.csv path/to/cuda1_80x80.csv
python3 scripts/compare_cpu_cuda.py path/to/seq_80x80.csv path/to/cuda2_80x80.csv
```

Результаты 2026 года до рефакторинга находятся в `results/previous/` и не считаются результатами этой версии.
