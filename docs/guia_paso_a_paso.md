# Guía paso a paso: de código terminado a resultados (en el otro ordenador)

Esta guía asume que el código ya está escrito (todo lo de este repositorio) y que vas a ejecutarlo en otra máquina:
la **L40S** (Linux o Windows), el **Mac**, o de nuevo el portátil con la RTX 3060. Los comandos están en PowerShell
(Windows) y, donde cambian, en bash (Linux/macOS). Todo se ejecuta desde la carpeta raíz del proyecto.

> Importante: el código nuevo (256x256, split valid/test, ataques black-box, sanitización, AugMix, perfiles de hardware,
> pipeline, estadística) **no se ha ejecutado nunca con torch ni con el dataset real**. Espera algún error en la primera
> ejecución: los pasos 3 y 4 sirven para encontrarlos con comandos baratos, antes de dejar nada toda la noche.

---

## 0. Qué copiar y qué no

Copia el proyecto **sin** estas carpetas (se generan o se descargan en la máquina nueva):

| Carpeta | Qué hacer |
|---|---|
| `Data/` | no copiar; se descarga (paso 2) o se copia solo `Data/Raw_dat/rvf10k` |
| `Models/`, `results/` | no copiar (los modelos viejos son de 224x224 y no sirven) |
| `checkpoints/`, `__pycache__/` | no copiar |

Si copias `Data/Raw_dat/rvf10k` desde otro ordenador, copia **la carpeta entera** (`train/` y `valid/`, con `fake/` y `real/`).
No copies `Data/Adversarial_dat` antiguo (imágenes de 224x224).

## 1. Entorno de Python

Elige el fichero de tu máquina (instala PyTorch correcto + todas las librerías):

```powershell
conda env create -f environment-gpu.yml     # GPU NVIDIA (RTX 3060 o L40S), CUDA 12.8
conda env create -f environment-mac.yml     # Mac con Apple silicon (Metal)
conda env create -f environment-cpu.yml     # sin GPU (solo pruebas)
conda activate deepfake-enigma-gpu          # o deepfake-enigma-mac / deepfake-enigma-cpu
```

Si ya tienes un entorno (por ejemplo `AML_project`) con torch instalado: `pip install -r requirements.txt`.

Comprueba la instalación:

```powershell
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python -c "from src.utils.hardware import get_profile; p = get_profile(); print(p['name'], p['train_batch_size'])"
```

Qué debe salir:

- L40S: `True` y perfil `l40s_48gb`. Portátil: `True` y `rtx3060_6gb`. Mac con Apple silicon: `False` en cuda y perfil `apple_silicon`.
- Si el perfil detectado no es el que esperas, fuérzalo: `$env:DEEPFAKE_PROFILE = "l40s_48gb"` (PowerShell) o
  `export DEEPFAKE_PROFILE=l40s_48gb` (bash). También sirve `--profile <nombre>` en cada comando.
- Mac Intel (sin Apple silicon): saldrá perfil `cpu`; entrenar ahí es muy lento, úsalo solo para pruebas.

## 2. Datos

```powershell
python -m scripts.download_dataset          # descarga RVF10K con kagglehub (si ya copiaste Data/Raw_dat/rvf10k, salta este paso)
```

Debe existir `Data/Raw_dat/rvf10k/{train,valid}/{fake,real}`. Si kagglehub pide credenciales, crea un token en Kaggle
(Account → Create New Token) y colócalo donde indique el mensaje, o copia el dataset a mano.

Después, **estos dos comandos una sola vez** (no se pueden cambiar luego sin invalidar modelos y datos):

```powershell
python -m src.evaluation.verify_datasets --raw-manifest write     # huella del dataset original
python -m src.data.splits                                          # divide valid en valid y test (semilla fija)
```

## 3. Comprobaciones baratas (10-20 minutos)

Ejecútalas en este orden y **no sigas si alguna falla**: copia el error completo y arréglalo antes de continuar.

```powershell
python -m tests.test_attack_methods                                  # ataques white-box y black-box con un modelo de juguete
python -m src.evaluation.verify_training --model resnet50 --limit 4  # entrenamiento de prueba (19 checks), sin tocar Models/
python -m src.evaluation.verify_training --model vit_b_16 --limit 4  # idem para el ViT
python -m src.pipeline.estimate --quick                              # mide la máquina y avisa si un batch no cabe en la GPU
```

Qué esperar:

- `tests.test_attack_methods`: termina con `ALL TESTS PASSED`.
- `verify_training`: todas las líneas `[PASS]` y `ALL CHECKS PASSED`. Si falla algo de AugMix o de pesos del ViT, es un tema de versión de torchvision.
- `estimate --quick`: tabla de horas por fase y, si hay problemas de memoria, líneas `[WARNING] ... does NOT fit into GPU memory`.
  En ese caso baja `train_batch_size` / `adversarial_training_batch_size` / `eval_batch_size` del perfil en `configs/hardware.yaml`.

## 4. Ensayo corto de cada pieza (30-60 minutos)

Prueba una versión pequeña de cada cosa que se usará de noche. Todo esto escribe fuera de las carpetas reales
(`results/smoke`) o en carpetas temporales:

```powershell
# entrenamiento: parada por tiempo y reanudación
python -m src.training.train --model resnet50 --model-dir results/smoke/models --results-dir results/smoke/training --limit 8 --epochs 3 --time-limit-hours 0.0003 --no-pretrained
python -m src.training.train --model resnet50 --model-dir results/smoke/models --results-dir results/smoke/training --limit 8 --epochs 3 --resume --time-limit-hours 1 --no-pretrained

# datos pequeños (usa --output-root para no ensuciar Data/)
python -m src.corruptions.generate_corruptions --corruption all --splits test --limit 4 --output-root results/smoke/corrupted
```

Los ataques white-box, el black-box, la sanitización y la evaluación necesitan un modelo ya entrenado, así que se prueban dentro
del paso 5 con sus opciones pequeñas: evaluación con `--smoke`, black-box con `--smoke` y sanitización con `--limit`. Los comandos exactos
están en el README ("Quick checks").

Cuando termines, borra `results/smoke`.

## 5. Primer lanzamiento: solo ResNet50

Primero mira cuánto tardará y si cabe en tu noche (sustituye 10 por las horas que tengas):

```powershell
python -m src.pipeline.run_all --list                       # qué pasos hay
python -m src.pipeline.run_all --estimate                   # mide y estima (ResNet50)
python -m src.pipeline.run_all --budget-hours 10            # mide, avisa si no cabe y EMPIEZA
```

Con las tasas por defecto son **18 modelos ResNet50** (baseline, label flipping 5/10/20/30, backdoor 1/5/10, adversarial,
Gaussian, AugMix y 7 sanitizados) de hasta 1 h cada uno (2 h el baseline): hasta ~20 h de entrenamiento más datos y evaluación.
Si no cabe, reduce `poisoning.label_flipping_rates` y `backdoor_rates` o `time_limit_hours` en `configs/pipeline.yaml`, o lanza
por fases (`--only "^train/resnet50$"`, etc.). Decide **antes** de empezar.

Lanza el pipeline (la primera vez recomiendo hacerlo con alguien mirando los primeros 10-15 minutos):

```powershell
python -m src.pipeline.run_all --budget-hours 10
```

Mientras corre, desde otra terminal:

```powershell
python -m src.pipeline.status --watch          # estado, modelo en entrenamiento, tiempo restante
# o abre results/pipeline/status.html en el navegador (se recarga solo)
```

Opcional, avisos al móvil: en `configs/pipeline.yaml` pon `notifications.provider: ntfy` y define
`$env:PIPELINE_WEBHOOK_URL = "https://ntfy.sh/<tu-tema-privado>"` antes de lanzar.

Antes de irte a dormir comprueba que:

1. Los pasos `setup/` y `verify/smoke_training_resnet50` han terminado (`PASS`).
2. El primer entrenamiento (`train/resnet50`) ya imprime épocas y guarda `Models/resnet50/best.pth`.
3. El perfil y el batch que imprime son los esperados (`Model: resnet50 | device: cuda | ... | batch size 128` en la L40S).

### Si algo falla o se corta

- **Vuelve a ejecutar el mismo comando.** Los pasos terminados se saltan y el entrenamiento sigue desde su último epoch.
- Un paso se reintenta solo 3 veces; después el pipeline se detiene con `PIPELINE STOPPED`. Mira `results/pipeline/logs/<paso>.log`.
- Para volver a ejecutar un paso que ya terminó: `--force "REGEX"` (por ejemplo `--force "^attack/"`). Para reentrenar un modelo desde cero,
  borra `Models/<run>` y `results/training/<run>`.
- Un modelo que paró por el límite de tiempo se puede continuar: `python -m src.pipeline.run_all --extend-hours 1`.

## 6. Qué revisar cuando termine el primer lanzamiento

1. `results/pipeline/summary.csv`: todos los pasos `done`; `pipeline.log`: busca `FAIL` y `PIPELINE FINISHED`.
2. `python -m src.pipeline.run_all --list`: sin `failed` ni `pending`.
3. Entrenamientos (`results/training/<run>/experiment_001/history.csv` y `plots/`): curvas razonables, `Models/<run>/training_state.json`
   dice por qué paró (`plateau`, `time_limit` o `max_epochs`). Si muchos modelos paran por tiempo con la accuracy todavía subiendo,
   usa `--extend-hours` o sube el límite.
4. Sanitización: `Data/Sanitized_dat/*/rate_*/summary.json`. Busca `ground_truth.precision` y `recall`. En backdoor, solo la clase
   `real` debe aparecer como flagged; si no detecta nada, baja `--silhouette-threshold`; si marca `fake`, súbelo (comando en
   `docs/step_5_checks.md`, sección 5). Si cambias umbrales hay que repetir esa sanitización y reentrenar su modelo sanitizado.
5. Black-box: `results/evaluation/<tag>/blackbox.csv`. Comprueba `mean_queries` ≤ 1000 y que `attack_success_rate` no sea 0 en todos.
6. Verificaciones: `verify/...` en el log. Una verificación fallida no detiene el pipeline, pero hay que leerla.
7. **Informe:** `results/evaluation/report/report.md` y las tablas/figuras de esa carpeta (incluye intervalos de confianza y tests de
   significación). El informe no saca conclusiones: las tienes que escribir tú, y solo debes decir "mejor/peor" donde la tabla de
   significación lo respalde.

## 7. Segundo y tercer lanzamiento: ViT y transferibilidad

```powershell
python -m src.pipeline.run_all --models vit --budget-hours 6     # entrena el ViT baseline, genera sus ataques y lo evalúa
python -m src.pipeline.run_all --models all                      # repite las evaluaciones del ResNet con los ataques del ViT
```

El tercer comando vuelve a evaluar los modelos ResNet (los datos de ataque del ViT son nuevos) y genera las matrices de
transferibilidad ResNet50 ↔ ViT del informe. Es lento (todas las evaluaciones otra vez), pero la caché de los black-box lo acorta.
Si quieres defensas también para el ViT, añade sus nombres (`advtrain`, `augmix`, ...) en `architectures.vit_b_16.configurations`
de `configs/pipeline.yaml` antes del segundo comando.

## 8. Guardar y recoger resultados

Lo que merece la pena copiar o guardar al terminar:

- `results/` (informe, tablas, historiales, tiempos, logs del pipeline) y `Models/*/best.pth`.
- `Data/Sanitized_dat`, `Data/Splits/valid_test_split.json` y `results/raw_manifest.json` (reproducibilidad).
- Las carpetas grandes de imágenes generadas (`Data/Corrupted_dat`, `Data/Adversarial_dat`, `Data/Blackbox_dat`, `Data/Poisoned_dat`)
  se pueden regenerar y suelen no copiarse.

Para comprobar al final que el dataset original no se tocó: `python -m src.evaluation.verify_datasets --raw-manifest check`.

## 9. Problemas frecuentes

| Síntoma | Qué hacer |
|---|---|
| `CUDA out of memory` | baja el batch del perfil en `configs/hardware.yaml`, o `--batch-size` en el comando; `estimate` te avisa antes |
| El entrenamiento va lento y la GPU está al 20 % | cuello de botella de CPU: sube `num_workers` del perfil (L40S: 16-20) |
| Windows se suspende por la noche | el pipeline pide no suspender; si no basta, ajusta "Suspender" en Energía a "Nunca" |
| macOS: error de operador no soportado en MPS | ya está activo `PYTORCH_ENABLE_MPS_FALLBACK`; si persiste, prueba `--profile cpu` en una prueba mínima para aislar el problema |
| `ValueError: Unknown configuration` al lanzar | nombre mal escrito en `configs/pipeline.yaml` (válidos: baseline, labelflip, backdoor, advtrain, gaussaug, augmix, sanitized_backdoor, sanitized_labelflip) |
| La evaluación avisa de imágenes "para otro tamaño" | quedan datos adversariales viejos de 224x224: muévelos fuera de `Data/Adversarial_dat` |
| `Checkpoints already exist` al reentrenar a mano | usa `--resume` para continuar o `--overwrite` para empezar de cero |
| Un paso de verificación falla | léelo en `logs/verify__*.log`; no detiene el pipeline, pero no lo ignores |

## 10. Resumen de comandos (cuando todo funciona)

```powershell
conda env create -f environment-gpu.yml ; conda activate deepfake-enigma-gpu
python -m scripts.download_dataset
python -m src.evaluation.verify_datasets --raw-manifest write
python -m src.data.splits
python -m tests.test_attack_methods
python -m src.evaluation.verify_training --model resnet50 --limit 4
python -m src.pipeline.run_all --budget-hours 10        # ResNet50
python -m src.pipeline.run_all --models vit             # ViT-B/16
python -m src.pipeline.run_all --models all             # transferibilidad ResNet50 <-> ViT
python -m src.evaluation.report                         # (ya lo hace el pipeline) para regenerar el informe
```

Documentos relacionados: `README.md` (comandos y diseño), `docs/step_5_checks.md` (qué esperar de cada pieza nueva),
`docs/handoff.md` (invariantes del proyecto), `ROADMAP.md` (decisiones tomadas).
