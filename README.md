# Scientific Supercomputing Laboratory (SSL)

**English** | [العربية](#العربية)

SSL is a Windows desktop program for scientific simulation. Its main part is a cardiovascular research module that models the whole
circulation, including hypothetical hearts with DILV (double-inlet left ventricle), L-TGA (congenitally corrected transposition)
and pulmonary stenosis.

> **Research use only.** The heart models use generic values, not patient data. Do not use them for clinical decisions.

![Pressures, flows and pressure-volume loop for a single ventricle with pulmonary stenosis](reports/screens/1_beat_dark.png)

## What it does

| Area | Tasks |
|---|---|
| Cardiovascular research | 0D closed-loop circulation, parameter sweeps, oxygen transport, 1D pulse waves in arteries, 3D flow through a stenosis |
| Fluid dynamics | 2D lid-driven cavity, 2D stenosed channel |
| Finite elements | Vessel wall stress, cantilever beam |
| Numerical computing | Large sparse systems (3D Poisson equation) |
| Statistics and Monte Carlo | CSV statistics, Monte Carlo integration, uncertainty of the circulation model |
| Sensitivity, estimation, learning | Sobol indices, parameter estimation from measurements, Gaussian process surrogate |

Every run happens in its own process, with live progress, cancel, checkpoints and a log. Results can be compared side by side and
exported to CSV, Excel, JSON and PDF.

## Screenshots

**3D flow through a narrowed vessel.** The coloured slice shows blood speed. The orange surface marks the fast jet behind the narrowing.

![3D flow through a stenosis](reports/screens/3_tube_3d.png)

**Sensitivity analysis.** In this single-ventricle model, the area of the pulmonary valve has the largest effect on arterial saturation
among the six parameters tested.

![Sobol sensitivity in the light theme](reports/screens/5_sobol_light.png)

**Comparing two runs.** The same heart with and without pulmonary stenosis.

![Comparison of two runs](reports/screens/2_compare.png)

**Vessel wall stress**, and the **hardware monitor** with live readings from Windows.

![Vessel wall stress](reports/screens/6_vessel_light.png)
![Hardware monitor](reports/screens/4_hardware.png)

## Example result

Two built-in models of the same single ventricle, changing only the pulmonary valve area:

| | No stenosis (3.0 cm²) | Stenosis (0.45 cm²) |
|---|---|---|
| Lung to body flow ratio, Qp/Qs | 3.80 | 0.92 |
| Body flow | 2.6 L/min | 4.9 L/min |
| Mean lung artery pressure | 20.8 mmHg | 11.2 mmHg |
| Arterial oxygen saturation | 86% | 73% |

In this model the narrowing protects the lungs from excess flow and restores body flow, at the cost of lower oxygen saturation. The
model assumes that blood mixes completely in the ventricle, which real hearts may not do.

## How accurate and how fast

- **Accuracy:** 25 of 25 checks pass against exact solutions, published data (Ghia et al. 1982 for the cavity flow) or independent
  solvers. See the [validation report](reports/VALIDATION_REPORT.md). These checks show that the equations are solved correctly,
  not that a model matches a particular patient.
- **Speed:** measured on a laptop with a 4-core Intel i7-1180G7 and Iris Xe graphics, about 860 full circulation simulations per second
  on the CPU. The GPU runs 3D flow 3.4 times faster than the CPU. See the [benchmark report](reports/BENCHMARK_REPORT.md).

The name states an ambition. The program runs on a personal computer and does not reach supercomputer performance.

## Requirements

- 64-bit Windows 10 or 11 and a CPU with AVX2 (most PCs since about 2015).
- A GPU with OpenCL is optional. Without one, everything runs on the CPU.

## Run from source

Needs Python 3.13 and Visual Studio 2022 (or its free Build Tools) with the C++ workload.

    py -3.13 -m venv .venv
    .venv\Scripts\pip install --only-binary=:all: -r requirements.lock.txt
    core\build.cmd
    .venv\Scripts\python -m ssl_lab

`packaging\build_exe.cmd` builds a stand-alone program. The [build workflow](.github/workflows/build.yml) also builds the installer.

## How it is built

C++17 core with AVX2 and OpenMP, OpenCL kernels for the GPU, NumPy, SciPy and Numba above them, and a PySide6 interface.

| Document | Content |
|---|---|
| [User manual](docs/USER_MANUAL.md) | How to use the program (Arabic) |
| [Developer guide](docs/DEVELOPER.md) | Build, test, extend |
| [Architecture](docs/ARCHITECTURE.md) | Design and the reasons behind it |
| [Development log](docs/DEVLOG.md) | Problems found and how they were solved |
| [Hardware report](reports/HARDWARE_REPORT.md) | The computer it was designed for |

## Not included

MPI, CUDA, fluid-structure interaction, turbulence models, and valve or vessel shapes taken from patient images.

---

<div dir="rtl">

## العربية

برنامج SSL تطبيق لنظام Windows للمحاكاة العلمية. أهم أجزائه وحدة أبحاث القلب والدورة الدموية، وتشمل نماذج افتراضية لحالات DILV (البطين الأيسر مزدوج المدخل) وL-TGA (التبديل المصحح خلقيًا) وتضيّق الصمام الرئوي.

> **للبحث فقط.** تستخدم نماذج القلب قيمًا عامة وليست بيانات مرضى، ولا يجوز الاعتماد عليها في القرارات العلاجية.

### ماذا يقدّم

- **القلب والدورة الدموية:** الضغوط والجريان والإشباع وحلقات الضغط والحجم، وموجات النبض في الشرايين، والجريان ثلاثي الأبعاد عبر التضيّق.
- **تحليل النماذج:** أي العوامل أكثر تأثيرًا، ومدى عدم اليقين في النتائج، وتقدير العوامل من القياسات.
- **الموائع والإجهاد:** جريان ثنائي الأبعاد، وإجهاد جدار الوعاء الدموي بطريقة العناصر المحددة.
- **الإحصاء:** تحليل ملفات CSV وتكامل Monte Carlo.
- **إدارة العمل:** تقدّم حي، وإلغاء، واستئناف من نقطة حفظ، ومقارنة النتائج، وتصدير إلى CSV وExcel وJSON وPDF.

### الدقة والسرعة

نجح البرنامج في 25 فحصًا من 25 مقارنةً بحلول دقيقة أو بيانات منشورة أو حلّالات مستقلة. وينفّذ نحو 860 محاكاة كاملة للدورة الدموية في الثانية على حاسوب محمول رباعي النواة. هذا أداء حاسوب شخصي وليس حاسوبًا فائقًا.

طريقة الاستخدام في [دليل المستخدم](docs/USER_MANUAL.md).

</div>
