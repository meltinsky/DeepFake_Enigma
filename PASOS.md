# Reentrenar el modelo adversarial: pasos

## Resumen rápido (reentrenar directamente, sin prueba de humo)

1. Copia los 6 ficheros de esta carpeta sobre el repositorio, respetando las rutas (paso 1).
2. Activa el entorno y entra en la raíz del repositorio:
   ```powershell
   conda activate deepfake-enigma-gpu
   cd "<repo>"
   ```
3. Reentrena (necesita `Models\resnet50\best.pth`, el baseline):
   ```powershell
   python -m src.training.train --model resnet50 --run-name resnet50_advtrain --adversarial-training --overwrite
   ```
   Para ViT (necesita `Models\vit_b_16\best.pth`):
   ```powershell
   python -m src.training.train --model vit_b_16 --run-name vit_b_16_advtrain --adversarial-training --overwrite
   ```
4. Cuando termine, mira `results\training\<run>\experiment_NNN\history.csv` y sigue con los pasos 5 a 7 (evaluar, atacar el modelo adversarial y comparar).

Si se interrumpe, continúa con el mismo comando cambiando `--overwrite` por `--resume`. El paso 3 (prueba de humo) es opcional.

---

Esta carpeta contiene solo los 6 ficheros modificados, con la misma estructura de carpetas que el repositorio.

| Fichero | Cambio |
|---|---|
| `src/training/trainer.py` | Arranque desde el baseline (`init_from`), `lr_factor`, currículo adaptativo de ε, accuracy adversarial de entrenamiento, validación adversarial y selección de `best.pth` por puntuación |
| `src/training/train.py` | El adversarial training puede tener su propio límite de tiempo (`time_limit_hours` en el YAML) |
| `src/training/experiment.py` | `history.csv` admite las columnas `val_adv_loss`, `val_adv_acc`, `val_score`, `adv_epsilon_255`, `train_adv_acc` |
| `src/defenses/adversarial_training.py` | Currículo de ε (`initial_epsilon`, `advance_epsilon`), validación PGD en trozos pequeños y restauración del modo train/eval del modelo tras cada ataque |
| `configs/training/resnet50.yaml` | Nuevos valores de `defense.adversarial_training` (ε por niveles 0,25 / 0,5 / 1 / 2 / 4 / 8 (/255), adaptativo, límite 3 h) |
| `configs/training/vit_b_16.yaml` | Ídem para ViT (límite 3 h) |

Los demás modelos y runs no cambian: las opciones nuevas solo se activan con `--adversarial-training`.

### Qué pasaba con una sola época

El entrenamiento terminaba tras la época 1 al superar el límite de 1 h (`train.time_limit_hours`), que se comprueba al empezar cada época. La validación adversarial atacaba el batch entero de una vez y era muy lenta. Ahora el ataque de validación va en trozos de 16 imágenes y el adversarial training tiene su propio límite de 3 h, y no empieza ninguna época que no quepa en él. Si vuelve a parar pronto, mira la última línea del log: debe indicar el motivo (`Time limit reached` o `Plateau`). También lo guarda `Models\<run>\training_state.json` en `stop_reason`.

### Currículo adaptativo de ε

El modelo no pasa a un ε mayor hasta haber "entendido" el actual. Empieza con valores más pequeños que 1/255 y los saltos van creciendo, así se vuelve más difícil cada vez más rápido. Los niveles están en `levels_255` (por defecto 0,25 / 0,5 / 1 / 2 / 4 y, al final, `epsilon_255` = 8, todo en unidades de 1/255). Pasa al nivel siguiente solo cuando la accuracy de validación adversarial (`Adv Val Acc` en el log, `val_adv_acc` en `history.csv`), medida con ataques PGD al ε actual, llega al objetivo de ese nivel. Ese objetivo (`advance_val_adv_acc`) empieza en 0,9 en el primer nivel, porque es más fácil, y baja linealmente hasta 0,8 en el último nivel con objetivo (0,9 / 0,875 / 0,85 / 0,825 / 0,8 para los niveles 0,25 / 0,5 / 1 / 2 / 4). Se configura como `{start: 0.9, end: 0.8}`; un número solo (por ejemplo `0.8`) usa el mismo objetivo en todos los niveles. Con que llegue una vez es suficiente. Hasta entonces se queda en ese ε, sin límite de épocas (con `max_epochs_per_level` se puede forzar el paso tras N épocas; por defecto está en `null`). Sin `levels_255` se usan `start_255` y `step_255` (saltos fijos).

La validación adversarial usa el ε actual de entrenamiento, y `best.pth` se elige entre las épocas del nivel de ε actual (al subir de nivel, la primera época del nivel nuevo lo sustituye). No se para por plateau hasta llegar a 8/255. El paso de PGD se escala con ε. En el log salen `Epoch N: adversarial training epsilon ...` y `--> Epsilon X/255 learned: the next epoch trains with Y/255`; en `history.csv`, `adv_epsilon_255`. Se ajusta en `defense.adversarial_training.epsilon_ramp`.

Si nunca llega al valor, se queda en ese ε hasta agotar las 3 h. En ese caso baja `advance_val_adv_acc` (por ejemplo a `{start: 0.8, end: 0.7}`) o pon `max_epochs_per_level`.

### Qué datos se usan

- **Entrenamiento:** `Data\Raw_dat\rvf10k\train` (7.000 imágenes limpias). Las imágenes adversarias no se guardan en ningún dataset: para cada batch de entrenamiento se calcula PGD en memoria contra el modelo actual (el 50 % del batch) y se descartan tras ese paso. En cada época se vuelven a generar, distintas porque el modelo ha cambiado.
- **Validación limpia:** la mitad `valid` de `Data\Raw_dat\rvf10k\valid` (1.500 imágenes, según el manifiesto de split). La mitad `test` no se usa nunca en el entrenamiento.
- **Validación adversarial:** las mismas imágenes de validación, atacadas con PGD (10 iteraciones, ε actual) contra el modelo de esa época, sobre 1 de cada 3 batches (unas 500 imágenes). Tampoco se guardan.

Si ni con ε = 0,25/255 aprende (como en un primer intento: `Train Acc` ≈ 0,45 en las dos primeras épocas con 1/255), el modelo baseline es muy frágil y necesita varias épocas. Las opciones son subir `lr_factor` (0,2 a 0,5), poner un primer nivel más bajo (por ejemplo 0.1 en `levels_255`) o bajar `advance_val_adv_acc` (por ejemplo a `{start: 0.8, end: 0.7}`).

---

## 1. Copiar los ficheros

Desde la raíz del repositorio (`DeepFake_Enigma`), haz primero una copia de seguridad de los 6 ficheros por si quieres volver atrás (por ejemplo con `git stash` o copiándolos a otra carpeta). Después copia el contenido de esta carpeta encima del repositorio, respetando las rutas:

```
cambios_adversarial_training\src\...      ->  <repo>\src\...
cambios_adversarial_training\configs\...  ->  <repo>\configs\...
```

PowerShell (ajusta la ruta de origen):

```powershell
Copy-Item -Recurse -Force "<ruta>\cambios_adversarial_training\src\*"     "<repo>\src\"
Copy-Item -Recurse -Force "<ruta>\cambios_adversarial_training\configs\*" "<repo>\configs\"
```

No copies `PASOS.md` al repositorio.

> Si en tu repositorio has modificado alguno de estos 6 ficheros por tu cuenta, compara las diferencias antes de sobrescribir.

## 2. Activar el entorno y comprobar que está todo

```powershell
conda activate deepfake-enigma-gpu
cd "<repo>"
```

Comprueba que existen los baselines, porque el adversarial training parte de ellos:

```powershell
Test-Path Models\resnet50\best.pth
Test-Path Models\vit_b_16\best.pth
```

Si alguno da `False`, el entrenamiento mostrará un aviso (`init_from ... not found`) y empezará desde ImageNet, que es justo lo que se quiere evitar.

## 3. Prueba rápida (humo, opcional)

Comprueba que no hay errores antes del run largo. Usa una carpeta aparte para no tocar nada:

```powershell
python -m src.training.train --model resnet50 --run-name _smoke_adv --adversarial-training --limit 16 --epochs 3 --no-early-stopping --overwrite
```

Con `--epochs 3` se ve el currículo (ε = 0,25/255 hasta que `Adv Val Acc` llegue a 0,9).

Debes ver en la salida:
- `Adversarial training starts from ...Models\resnet50\best.pth (lr ... x 0.2)`
- `Adversarial epsilon curriculum: levels [0.25, 0.5, 1.0, 2.0, 4.0, 8.0] (/255); a level is left only once the adversarial validation accuracy at that epsilon has reached its target [0.9, 0.875, 0.85, 0.825, 0.8] (no forced advance)`
- `Adversarial validation: PGD eps 8/255, 10 iterations ...`
- una línea `Epoch 1: adversarial training epsilon 0.25/255 (epoch 1 at this level)` y, al acabar cada época, una línea con `Train Adv Acc: ...` y `Adv Val Acc: ... (score ...)`
- `Saved new best model (Val Acc: ..., Adv Val Acc: ...)` al menos una vez
- al final, `Best epoch` y `stopped: max_epochs`

Comprueba también que no se ha roto nada del entrenamiento normal (sin adversarial):

```powershell
python -m src.training.train --model resnet50 --run-name _smoke_base --limit 16 --epochs 1 --overwrite
```

Después borra las carpetas de prueba: `Models\_smoke_adv`, `Models\_smoke_base` y las de `results\training\` con esos nombres.

## 4. Reentrenar

Esto sustituye los checkpoints antiguos del adversarial (`--overwrite`). Si quieres conservarlos, renombra antes `Models\resnet50_advtrain` y `results\training\resnet50_advtrain`.

```powershell
python -m src.training.train --model resnet50 --run-name resnet50_advtrain --adversarial-training --overwrite
python -m src.training.train --model vit_b_16 --run-name vit_b_16_advtrain --adversarial-training --overwrite
```

- El límite de tiempo es el `time_limit_hours` del YAML (3 h ResNet, 3 h ViT). Para cambiarlo, añade `--time-limit-hours 5`.
- Para continuar un run interrumpido: el mismo comando con `--resume` en lugar de `--overwrite` (y `--time-limit-hours N` si hace falta).
- Cada paso es unas 3,5 veces más lento que el entrenamiento normal (ε 8, 5 iteraciones, `adv_ratio` 0,5). Si te quedas sin memoria en GPU, baja `adversarial_training_batch_size` en `configs/hardware.yaml`.

Mira `results\training\<run>\experiment_NNN\history.csv`: las columnas `val_acc` (limpia), `val_adv_acc` (adversarial) y `val_score` (media) indican qué época se guardó como `best.pth`.

## 5. Evaluar el modelo reentrenado

```powershell
python -m src.evaluation.evaluate --model resnet50 --checkpoint Models/resnet50_advtrain/best.pth --model-tag resnet50_advtrain
python -m src.evaluation.evaluate --model vit_b_16 --checkpoint Models/vit_b_16_advtrain/best.pth --model-tag vit_b_16_advtrain
```

Esto mide el modelo con los ataques ya generados contra el baseline (resultado "transfer"). Los resultados quedan en `results\evaluation\<model_tag>\`.

## 6. Ataques white-box contra el propio modelo adversarial

Para una comparación justa, genera los ataques contra el checkpoint adversarial (FGSM y PGD sobre el split de test) y vuelve a evaluarlo. El resultado "self" es el que muestra la mejora real:

```powershell
python -m src.attacks.generate_fgsm --model resnet50 --checkpoint Models/resnet50_advtrain/best.pth --model-tag resnet50_advtrain --splits test
python -m src.attacks.generate_pgd  --model resnet50 --checkpoint Models/resnet50_advtrain/best.pth --model-tag resnet50_advtrain --splits test
python -m src.evaluation.evaluate --model resnet50 --checkpoint Models/resnet50_advtrain/best.pth --model-tag resnet50_advtrain
```

Repite con `--model vit_b_16` y `vit_b_16_advtrain`. Opcionalmente añade `generate_bim` y `generate_mi_fgsm`.

Compara después, en `results\evaluation\`, la fila "self" del baseline (`resnet50`) con la de `resnet50_advtrain`:
- **Baseline:** casi 0 % de accuracy bajo ataque white-box.
- **Adversarial:** debería ser claramente superior, con una pequeña pérdida de accuracy limpia.

## 7. Informe agregado

```powershell
python -m src.evaluation.report
```

## Notas

- Los ataques generados contra `*_advtrain` se guardan en `Data\Adversarial_dat\<ataque>\<model_tag>\`. Los otros modelos, al reevaluarse, los contarán como "transfer" desde el modelo adversarial. No hace falta reevaluarlos si solo te interesa el advtrain.
- Para volver al comportamiento antiguo de selección de checkpoint, pon `robust_validation: false` en el YAML (en `defense.adversarial_training`).
- Si no quieres partir del baseline, borra la línea `init_from` del YAML. Entonces `lr_factor` no se aplica.
- `--overwrite` no retoma el modelo adversarial anterior: solo permite sustituir los checkpoints de `Models\<run>`. El entrenamiento parte siempre del baseline (`init_from`) con el optimizador, el curriculum de ε y las épocas desde cero. Para continuar un run adversarial usa `--resume` (carga `last.pth`). El baseline nunca se modifica y los resultados anteriores de `results\training\<run>` se conservan (se crea un `experiment_NNN` nuevo).
- Los datos: las imágenes adversarias (entrenamiento y validación) se calculan en memoria con el ε de cada época y no se guardan. El PGD de entrenamiento usa inicio aleatorio y el de validación es determinista, sobre las mismas ~500 imágenes de validación.
