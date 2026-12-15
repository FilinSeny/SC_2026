#!/usr/bin/env python3
"""Create a unified course report from real records. Missing measurements stay blank.
Usage: python3 scripts/build_unified_report.py [--run-dir /path/to/gpu2026_run]
Requires python-docx; matplotlib optional for existing generated figures.
"""
import argparse,csv,datetime
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,default=None);a=p.parse_args()
root=Path(__file__).resolve().parents[1]
reportdir=root/'report';reportdir.mkdir(exist_ok=True)

def read(name):
    with (root/'results/previous'/name).open(newline='') as f:return list(csv.DictReader(f))

def table(doc,heads,records):
    tab=doc.add_table(rows=1,cols=len(heads));tab.style='Light Shading Accent 1';tab.alignment=WD_TABLE_ALIGNMENT.CENTER
    for c,x in zip(tab.rows[0].cells,heads):c.text=str(x)
    for record in records:
        row=tab.add_row()
        for c,x in zip(row.cells,record):c.text=str(x)
    doc.add_paragraph('')
    return tab

d=Document();section=d.sections[0];section.top_margin=Cm(2);section.bottom_margin=Cm(2);section.left_margin=Cm(2.2);section.right_margin=Cm(2.2)
styles=d.styles;styles['Normal'].font.name='Liberation Serif';styles['Normal'].font.size=Pt(10)
styles['Title'].font.name='Liberation Sans';styles['Title'].font.size=Pt(19)
styles['Heading 1'].font.name='Liberation Sans';styles['Heading 1'].font.size=Pt(13)
styles['Heading 2'].font.name='Liberation Sans';styles['Heading 2'].font.size=Pt(11)

def para(txt='',style=None):d.add_paragraph(txt,style=style)
def h(txt):d.add_heading(txt,level=1)
def sub(txt):d.add_heading(txt,level=2)

d.add_heading('Суперкомпьютерное моделирование и технологии',0)
p0=d.add_paragraph('Задача 1 · Вариант 2 · последовательная реализация, OpenMP, MPI, MPI+OpenMP, MPI+CUDA')
p0.alignment=WD_ALIGN_PARAGRAPH.CENTER
para('Исполнитель: Артемов Арсений')
para('Вычислительная система: IBM Polus · процессоры IBM POWER8 · GPU Tesla P100')
para('Методические указания: Task_GPU_2026.docx (11 требований).')
new_data=False
if a.run_dir:
    a.run_dir=a.run_dir.expanduser().resolve()
    new_data=(a.run_dir/'speedup_gpu2026.csv').exists()
para('Статус: '+('новая серия Polus импортирована; требуется проверить полноту и корректность.' if new_data else 'документ до новых экспериментов: значения новой серии НЕ измерены и не подменены данными образца.'))

h('1. Постановка задачи')
para('В треугольнике D с вершинами A=(0,0), B=(1,0), C=(−1,1) решается задача Дирихле: −Δu=1 в D, u=sin(x+y) на границе. Расчёт ведётся на прямоугольнике [−1.5,1.5]×[−0.5,1.5], hₓ=3/M, hᵧ=2/N. Метод фиктивных областей: ε=max(hₓ,hᵧ)², θᵢⱼ — доля ячейки в D, Fᵢⱼ=θᵢⱼ, Qᵢⱼ=(1−θᵢⱼ)/ε². На внутренних узлах применяется пятиузловый оператор −Δₕ+Q, справа F+Q·sin(x+y) и вклад граничных значений.')
para('СЛАУ решается предобусловленным методом сопряжённых градиентов с диагональным предобуславливанием diag(A)⁻¹. Для проверки сходимости дополнительно вычисляется истинная относительная невязка ||b−Aw||₂/||b||₂. Данные и арифметика — FP64.')

h('2. Реализации')
para('SEQ: исходная программа с последовательными циклами, без MPI и OpenMP-параллелизма. OpenMP: параллельные циклы со статическим расписанием и редукции по локальным векторам. MPI: декомпозиция двумерной сетки, обмены границ через MPI_Sendrecv, глобальные скалярные суммы через MPI_Allreduce. MPI+OpenMP: OpenMP внутри MPI-ранга; инициализация MPI_THREAD_FUNNELED. MPI+CUDA: один ранг на GPU, численные векторы на GPU, границы проходят через память CPU и MPI_Sendrecv, редукции выполняются двумя CUDA-ядрами с warp-shuffle без shared memory. Не используются cuBLAS или cuSPARSE; код ограничен возможностями Compute Capability 3.5.')

h('3. Ранее подтверждённые эксперименты на Polus')
para('Предыдущие эксперименты на сетках 400×600 и 800×1200 выполнялись с критерием остановки 10⁻⁸. Данные сохранены без изменения; они не подменяют новую серию сопоставимых нагрузок, предусмотренную пунктом 10 GPU-методички.')
omp=read('previous_openmp_measurements.csv')
rows=[]
for x in omp:
    if x['grid'] in ('400×600','800×1200') and x['mode'] in ('omp','seq'):
        rows.append((x['grid'],x['mode'],x['threads'],format(float(x['median_seconds']),'.4f'),format(float(x['speedup_vs_seq']),'.2f'),x['iterations']))
sub('OpenMP и последовательная версия')
table(d,['Сетка','Режим','Нити','Медиана, с','S к seq','Итерации'],rows)
mpi=read('mpi_summary.csv')
sub('MPI')
table(d,['Сетка','Ранги','Медиана, с','S к seq','Итерации'],[(f"{x['M']}×{x['N']}",x['P'],format(float(x['median_time']),'.4f'),format(float(x['speedup_vs_sequential']),'.2f'),x['iterations']) for x in mpi])
sub('MPI+OpenMP')
para('Подтверждена проверка 80×80; восемь обязательных измерений на 400×600 и 800×1200 для 2×(1,2,4,8) и 4×(1,2,4,8) в предоставленных данных отсутствуют. Необходимо заполнить отдельно; новая серия Hybrid20×8 не заменяет эти измерения предыдущего этапа.')
table(d,['Сетка','MPI ранги','Нитей/ранг','Время, с'],[(f'{m}×{n}',p,t,'не измерено') for m,n,p in [(400,600,2),(800,1200,4)] for t in (1,2,4,8)])

h('4. Проверка корректности CUDA')
para('Ранее на сетке 80×80 получено 68 итераций и максимальная разность с последовательным решением 8.8818·10⁻¹⁶ как для одного, так и для двух Tesla P100. Эти показатели относятся к ПРЕДЫДУЩЕЙ версии CUDA до переписывания редукций. После изменений необходим повторный запуск на 80×80, 81×79 и 800×1200 с сравнением полных CSV-полей.')
checks=read('correctness_80x80.csv')
table(d,['M×N','GPU','Итерации','Макс. |Δu|','Результат старой версии'],[(x['M']+'×'+x['N'],x['GPU'],x['iterations'],format(float(x['max_abs_difference_vs_cpu']),'.3g'),x['result']) for x in checks])

h('5. Обязательная новая серия GPU 2026')
para('Сравнение должно проводиться на одной и той же сетке и при одинаковом объёме итераций: исходная SEQ, MPI20, Hybrid20×8, CUDA1, CUDA2. Отдельно проверяется численная корректность полностью сошедшегося решения. Для времени применяется фиксированное число шагов (например 60) с последующей проверкой точного числа выполненных итераций. Малая сетка 800×1200 и большая, занимающая примерно 75% доступной памяти GPU, подбирается по результатам probe; время отдельного задания — целевой предел 3–5 минут.')
para('Все значения S=T_seq/T_parallel рассчитываются относительно исходного SEQ на той же сетке. Эффективность E=S/20 рассчитывается для MPI20 и Hybrid20×8 по физическим CPU-ядрам; для GPU прямое E=S/p с CPU-ядрами не является сопоставимой мерой.')
if new_data:
    data=list(csv.DictReader((a.run_dir/'speedup_gpu2026.csv').open()))
    table(d,['Сетка','Режим','GPU','Шаги','Время, с','S к seq','E CPU'],[(f"{x['M']}×{x['N']}",x['mode'],x['GPUs'],x['steps'],x['median_solver_s'],x['speedup_vs_original_seq'],x['cpu_core_efficiency']) for x in data])
    para('Примечание: эти данные автоматически считаны из предоставленного каталога измерений, но требуют независимой проверки статусов LSF, одинакового количества итераций, памяти и корректности полей.')
else:
    table(d,['Сетка','Режим','Ресурсы','Время, с','S к seq','E CPU'],[(g,m,resources,'—','—','—') for g in ('800×1200','BIG (подбор)') for m,resources in [('SEQ','1 CPU'),('MPI','20 CPU'),('Hybrid','20×8 потоков'),('CUDA','1 GPU'),('CUDA','2 GPU')]])
    para('В таблице намеренно нет придуманных чисел: новые задания на Polus ещё не запускались.')

h('6. Детализированное профилирование')
para('В инструментированной программе измеряются время сборки коэффициентов, CPU-оператора, CPU-скалярных произведений, векторных обновлений и направления; для MPI — обмены границ и глобальные редукции; для CUDA — отдельные ядра start/apply/update/direction/reduce/pack, копирование CPU→GPU и GPU→CPU, MPI_Sendrecv, MPI_Allreduce, инициализация/копирование и запись CSV. Все времена отдельных MPI-рангов сводятся максимумом. Замеры ядер включают cudaDeviceSynchronize, поэтому относятся к профилируемой версии; времена категорий могут частично пересекаться и не обязаны давать ровно итоговое время.')
if new_data and (a.run_dir/'measurements_gpu2026.csv').exists():
    timings=list(csv.DictReader((a.run_dir/'measurements_gpu2026.csv').open()))
    passed=[x for x in timings if x['status']=='PASS' and x['kind']=='benchmark']
    wanted=['mode','M','N','solver_s','kernel_apply_s','kernel_reduction_s','gpu_h2d_s','gpu_d2h_s','mpi_halo_s','mpi_allreduce_s','apply_s','dot_s']
    table(d,wanted,[[x.get(key,'') for key in wanted] for x in passed[:20]])
else:
    para('Таблица времени каждого ядра и обменов будет сформирована из measurements_gpu2026.csv после проведения экспериментов.')

h('7. Интерпретация ускорений, эффективности и отклонений')
para('Для малых сеток GPU может проигрывать CPU из-за накладных расходов запуска CUDA-ядер, синхронизации, копирования и MPI_Allreduce. При росте сетки ускорение ограничивается пропускной способностью памяти устройства и стоимостью глобальных редукций. При переходе от одной GPU к двум дополнительно появляются копирования границ GPU↔CPU и MPI-обмены. Окончательный вывод о превосходстве GPU над MPI20 и Hybrid20×8 делается исключительно по корректно собранным новым измерениям; он пока НЕ подтверждён.')

h('8. Визуализация решения')
fig=root/'report/field_800x1200.png'
if fig.exists():
    d.add_picture(str(fig),width=Cm(14.5))
    para('Поле на сетке 800×1200, получено последовательной реализацией; не выдаётся за результат CUDA.')

h('9. Воспроизводимость, исходники и репозиторий')
para('Сборка: make ARCH=sm_35 HOST_COMP=mpicc cpu (проверка совместимости CC3.5), затем make ARCH=sm_60 HOST_COMP=mpicc cpu для P100. Запуск: bash scripts/submit_gpu2026.sh --checks, --accuracy, --probe, --full. Обработка: scripts/collect_gpu2026.py, compare_checks.py, plot_gpu2026.py. Рабочие журналы LSF и первичные CSV сохраняются в run_records. Прикладывается журнал успешных запусков и реальные характеристики GPU.')
para('Git-репозиторий: [не опубликован — указать реальный URL после загрузки].')
para('При сдаче обязательно приложить: единый отчёт, исходники и Makefile, историю изменений Git, полные измерения, графики S и E, сведения об использовании памяти GPU, подтверждение CPU/GPU-корректности и времена всех фаз.')

footer=section.footer.paragraphs[0]
footer.text='Артемов Арсений · Вариант 2 · Task_GPU_2026'
footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
path=reportdir/'Artemov_Arseniy_GPU2026_unified.docx';d.save(path);print(path)
