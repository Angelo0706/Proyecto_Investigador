# Registro de Experimentos — FARMSAR Sevilla 2017

## EXP-001 — FARMSAR backscatter baseline - implementación inicial
**Fecha:** 2024-11-18
**Estado:** ✅ Completado — 7/7 niveles
**Objetivo:** Reproducir y comparar con Di Martino et al. 2023

### Configuración
- Sensor: Sentinel-1 Sevilla 2017 (BXII)
- Features: VV + VH backscatter normalizado
- Clases activas: 16 (Rice excluido en split)
- Split: 50/50 por parcelas sin solape train/test
- Parcelas fiables: intersección CAE ∩ RF sobre TEST (umbral 75%)
- CAE: Conv1D bottleneck=1, 10 pasadas FARMSAR
- RF: 500 árboles, balanced_subsample, 4-fold CV por parcela
- Datasets infectados: 7 niveles × 10 réplicas = 70 experimentos

### Diferencias respecto al paper
1. Parcelas fiables extraídas sobre TEST (sin circularidad)
2. No se implementa SVM
3. Variante propia: Margen Relativo MSE (base=0.20, 2do=0.30)

### Evaluación de parcelas fiables sobre TEST

#### Estadísticas generales
- Píxeles de test: 568.967
- Parcelas de test: 1.777
- Clases evaluadas: 16
- Fiables según CAE: 1.240 (69.8% del total)
- Fiables según RF: 1.592 (89.6% del total)
- Intersección CAE ∩ RF: 1.226 (69.0% del total)
- Solo CAE: 14 parcelas
- Solo RF: 366 parcelas
- De las fiables CAE, aceptadas también por RF: 98.9%

#### Desglose por clase
| Clase       | Total | CAE  | RF   | Intersección | Solo CAE | Nota         |
|-------------|-------|------|------|--------------|----------|--------------|
| Alfalfa     | 40    | 32   | 34   | 31           | 1        |              |
| Carrot      | 36    | 22   | 21   | 19           | 3        |              |
| Chickpea    | 14    | 1    | 5    | 1            | 0        | ⚠️ excluida  |
| Cotton      | 662   | 575  | 625  | 571          | 4        |              |
| Fallow      | 37    | 10   | 16   | 9            | 1        |              |
| Maize       | 85    | 66   | 71   | 65           | 1        |              |
| Onion       | 29    | 10   | 15   | 9            | 1        |              |
| Pepper      | 17    | 1    | 11   | 0            | 1        | ⚠️ excluida  |
| Potato      | 9     | 1    | 5    | 1            | 0        | ⚠️ excluida  |
| Pumpkin     | 13    | 4    | 7    | 4            | 0        | ⚠️ excluida  |
| Quinoa      | 17    | 7    | 17   | 7            | 0        |              |
| SugarBeet   | 270   | 224  | 263  | 224          | 0        |              |
| Sunflower   | 69    | 49   | 57   | 48           | 1        |              |
| SweetPotato | 20    | 5    | 14   | 4            | 1        | ⚠️ excluida  |
| Tomato      | 408   | 200  | 384  | 200          | 0        |              |
| Wheat       | 51    | 33   | 47   | 33           | 0        |              |

#### Clases excluidas del experimento (< 5 parcelas en intersección)
- Chickpea: 1 parcela
- Pepper: 0 parcelas
- Potato: 1 parcela
- Pumpkin: 4 parcelas
- SweetPotato: 4 parcelas

#### Observaciones sobre parcelas fiables
- Cotton domina el dataset (662 parcelas, 37% del total)
- Tomato: solo 200/408 parcelas fiables según CAE (49%) vs 384/408 según RF (94%)
  → El CAE es mucho más restrictivo con Tomato → explica los FP en validación
- Pepper: 0 parcelas en intersección → completamente excluida
- RF acepta el 98.9% de las parcelas que acepta el CAE → alta concordancia
- Archivo guardado: fiables_interseccion_v1.npz
  (CAE: 1240, RF: 1592, Intersección final usada: 1216)

### Resultados completos

#### CAE
| Ruido | Sin umb rec | Sin umb prec | Sin umb FP | Otsu rec | Otsu prec | Otsu FP | Otsu noDet | Margen rec | Margen prec | Margen FP | Margen noDet |
|-------|-------------|--------------|------------|----------|-----------|---------|------------|------------|-------------|-----------|--------------|
| 1%    | 0.91        | 0.42         | 124        | 0.80     | 0.95      | 4       | 20         | 0.91       | 0.59        | 63        | 7            |
| 5%    | 0.89        | 0.71         | 199        | 0.80     | 0.91      | 38      | 106        | 0.88       | 0.84        | 82        | 52           |
| 10%   | 0.92        | 0.84         | 189        | 0.80     | 0.95      | 39      | 225        | 0.90       | 0.91        | 82        | 100          |
| 15%   | 0.89        | 0.80         | 329        | 0.78     | 0.95      | 41      | 355        | 0.88       | 0.88        | 161       | 154          |
| 20%   | 0.90        | 0.86         | 273        | 0.78     | 0.98      | 24      | 514        | 0.89       | 0.92        | 125       | 205          |
| 25%   | 0.89        | 0.87         | 283        | 0.75     | 0.97      | 28      | 711        | 0.87       | 0.92        | 122       | 303          |
| 30%   | 0.87        | 0.86         | 352        | 0.73     | 0.95      | 50      | 873        | 0.85       | 0.91        | 159       | 379          |

#### RF
| Ruido | Sin umb rec | Sin umb prec | Sin umb FP | Otsu rec | Otsu prec | Otsu FP | Otsu noDet | Margen rec | Margen prec | Margen FP | Margen noDet |
|-------|-------------|--------------|------------|----------|-----------|---------|------------|------------|-------------|-----------|--------------|
| 1%    | 0.98        | 0.67         | 49         | 0.95     | 0.98      | 2       | 5          | 0.98       | 0.68        | 47        | 2            |
| 5%    | 0.98        | 0.91         | 56         | 0.95     | 0.99      | 6       | 29         | 0.97       | 0.91        | 55        | 15           |
| 10%   | 0.96        | 0.94         | 74         | 0.95     | 0.98      | 17      | 66         | 0.96       | 0.94        | 72        | 45           |
| 15%   | 0.96        | 0.94         | 103        | 0.95     | 0.98      | 27      | 78         | 0.96       | 0.94        | 100       | 60           |
| 20%   | 0.94        | 0.93         | 164        | 0.93     | 0.97      | 55      | 155        | 0.94       | 0.93        | 152       | 127          |
| 25%   | 0.92        | 0.91         | 236        | 0.91     | 0.97      | 63      | 265        | 0.91       | 0.92        | 217       | 241          |
| 30%   | 0.90        | 0.91         | 308        | 0.90     | 0.96      | 131     | 361        | 0.90       | 0.91        | 282       | 348          |

#### Comparativa con el artículo (Di Martino et al. 2023)
| Ruido | Art. CAE rec | Art. CAE prec | Art. RF rec | Art. RF prec |
|-------|--------------|---------------|-------------|--------------|
| 1%    | 0.92         | 0.71          | 0.95        | 0.56         |
| 5%    | 0.90         | 0.90          | 0.94        | 0.86         |
| 10%   | 0.88         | 0.92          | 0.90        | 0.91         |
| 15%   | 0.81         | 0.84          | 0.87        | 0.90         |
| 20%   | 0.71         | 0.77          | 0.83        | 0.89         |
| 25%   | 0.67         | 0.73          | 0.73        | 0.85         |
| 30%   | 0.59         | 0.71          | 0.60        | 0.77         |

### Observaciones

#### CAE vs Artículo
- CAE sin umbral supera al artículo en recall en niveles altos
  (30%: 0.87 vs 0.59, diferencia +0.28)
- CAE sin umbral tiene menor precisión en niveles bajos
  (1%: 0.42 vs 0.71) por mayor número de FP
- Causa probable: parcelas fiables extraídas sobre TEST separado →
  los CAE son menos específicos fuera de su conjunto de entrenamiento

#### Otsu
- Recall constante ≈ 0.80 en todos los niveles → confirma limitación
  de bimodalidad
- noDet crece dramáticamente con el ruido:
  10%: 225 → 30%: 873 parcelas no detectadas
- A 30% deja sin detectar el 24% de las parcelas infectadas
- Supera al artículo CAE+Otsu en recall en todos los niveles
  (30%: 0.73 vs 0.31)

#### Margen Relativo MSE (propuesta propia)
- Mejor balance recall/precisión que Otsu en todos los niveles
- Reduce FP un 55% respecto a sin umbral manteniendo recall -2%
  (30%: FP 352→159, recall 0.87→0.85)
- Superior a Otsu en recall en niveles altos
  (30%: 0.85 vs 0.73, diferencia +0.12)
- Al 10-30% iguala o supera la precisión del artículo CAE

#### RF
- Supera al artículo en recall en TODOS los niveles
  (30%: 0.90 vs 0.60, diferencia +0.30)
- RF sin umbral ya es competitivo con CAE+Margen MSE
- Margen Prob para RF es irrelevante (diferencia < 0.01 en todos los niveles)
- RF+Otsu mejora precisión pero reduce recall innecesariamente

#### Observaciones generales
- Cotton-Tomato: solapamiento SAR épocas 0-25 explica FP altos en CAE
- Tomato: solo 49% de parcelas fiables según CAE vs 94% según RF →
  el CAE penaliza fuertemente a Tomato en la purga iterativa
- Diferencia metodológica (TEST separado) explica el gap de precisión
  en niveles bajos y el mejor recall en niveles altos


## EXP-002 — Introduccion de la distancia PB como metrica (ST normalizadas 0-1)
### Objetivo
Comparar el rendimiento de los CAE expertos entrenados con MSE y PB
para identificar inconsistencias en el censo de parcelas agrícolas.

### Experimento
Se evaluaron cuatro configuraciones:

| Clase       | PB/PB | MSE/PB | MSE/MSE | PB/MSE |
|-------------|------:|-------:|--------:|-------:|
| Alfalfa     | 0.940 | 0.952  | 0.930   | 0.929  |
| Carrot      | 0.589 | 0.650  | 0.658   | 0.633  |
| Chickpea    | 0.022 | 0.028  | 0.032   | 0.028  |
| Cotton      | 0.840 | 0.852  | 0.836   | 0.837  |
| Fallow      | 0.217 | 0.213  | 0.713   | 0.663  |
| Maize       | 0.636 | 0.715  | 0.732   | 0.709  |
| Onion       | 0.171 | 0.171  | 0.181   | 0.199  |
| Pepper      | 0.379 | 0.487  | 0.188   | 0.197  |
| Potato      | 0.224 | 0.230  | 0.211   | 0.201  |
| Pumpkin     | 0.291 | 0.416  | 0.383   | 0.286  |
| Quinoa      | 0.699 | 0.758  | 0.886   | 0.850  |
| SugarBeet   | 0.820 | 0.894  | 0.884   | 0.816  |
| Sunflower   | 0.689 | 0.751  | 0.800   | 0.705  |
| SweetPotato | 0.390 | 0.437  | 0.387   | 0.358  |
| Tomato      | 0.536 | 0.575  | 0.601   | 0.578  |
| Wheat       | 0.692 | 0.740  | 0.726   | 0.680  |
| **TOTAL**   | **0.723** | **0.759** | **0.760** | **0.738** |

| Entrenamiento | Evaluación | Separabilidad |
|---|---|---:|
| PB | PB | 72.3 % |
| PB | MSE | 75.9 % |
| MSE | MSE | 76.0 % |
| MSE | PB | 73.8 % |

### Conclusión
MSE/MSE obtuvo la mayor separabilidad global (76.0 %).
La comparación se realizó sobre 16 cultivos disponibles.
Barley, Oats y Rice quedaron excluidos por falta de modelos.


---

## EXP-003 — CAE PBLoss backscatter BT=4

**Fecha:** 2026-12-03  
**Estado:** Resultados parciales (entrenamiento BT=4 completado)

### Configuración

Sensor Sentinel-1 Sevilla 2017 
Features VV + VH backscatter (amplitud lineal, sin normalizar) 
Clases activas 16 
Split  50/50 por parcelas sin solape train/test 
Arquitectura CAE Conv1D, 2 canales × 61 timesteps 
Bottleneck dim  4 
Pasadas FARMSAR  10 
Función de pérdida  PBLoss (Sica et al. 2015) 
Margen de decisión  DELTA = 0.00 (argmin directo, sin margen) 
MIN_MUESTRAS_CLASE 500

### Resultados

Parcelas fiables identificadas | 1368 / 1777 (77.0 %) |
EXP-001 referencia (MSE + margen relativo 20 %) | 1240 / 1777 (69.8 %)
Mejora sobre EXP-001 +128 parcelas (+7.2 pp)

**Rango matriz PB (BT=4):** 86 – 113  
**Rango matriz PB (BT=1):** 86 – 98 (menor discriminación)

### Diferencias respecto a EXP-001

1. **Función de pérdida:** PBLoss en lugar de MSE — mide divergencia entre distribuciones Gamma de amplitud SAR
2. **Sin margen relativo:** El margen absoluto PB tiene mediana 0.86 unidades sobre una base de ~87; cualquier delta colapsa el número de parcelas fiables (DELTA=2.0 → solo 34 parcelas). Se usa argmin directo.
3. **Bottleneck = 4:** Mayor capacidad de representación; rango PB más amplio y mejor discriminación entre clases

### Observación sobre clases problemáticas

- **Fallow y Chickpea** permanecen como clases difíciles independientemente del BT: señal SAR ambigua, alta tasa de purga en entrenamiento (Fallow ~81.5 %, Onion ~71.1 %)
- El BT=4 mejora la separabilidad espectral general pero no resuelve la ambigüedad intrínseca de estas clases

---

## EXP-004 — CAE MSELoss backscatter BT=4

**Fecha:** 2026-12-04
**Estado:** Entrenamiento completado — validación pendiente

### Configuración

Sensor Sentinel-1 Sevilla 2017
Features VV + VH backscatter (valores en dB, normalizados)
Clases activas 16
Split 50/50 por parcelas sin solape train/test
Arquitectura CAE Conv1D, 2 canales × 61 timesteps
Bottleneck dim 4
Pasadas FARMSAR 10
Función de pérdida MSELoss
Margen de decisión Margen relativo MSE (igual que EXP-001)
MIN_MUESTRAS_CLASE 500

### Objetivo

Réplica de EXP-001 con BT=4 para aislar el efecto del bottleneck
respecto a EXP-001 (MSE BT=1) y EXP-003 (PB BT=4).

### Resultados de separabilidad (% píxeles con argmin correcto)

| Clase       | MSE BT=1 (EXP-001) | MSE BT=4 (EXP-004) | PB BT=1 (EXP-003*) | PB BT=4 (EXP-003) |
|-------------|-------------------:|-------------------:|-------------------:|------------------:|
| Alfalfa     | 93.0%              | 77.9%              | 90.8%              | 85.3%             |
| Carrot      | 65.8%              | 49.2%              | 74.5%              | 57.5%             |
| Chickpea    |  3.2%              |  2.8%              |  3.5%              |  3.0%             |
| Cotton      | 83.6%              | 95.2%              | 67.1%              | 92.9%             |
| Fallow      | 71.3%              | 31.8%              |  6.0%              |  0.0%             |
| Maize       | 73.2%              | 87.0%              | 78.2%              | 91.5%             |
| Onion       | 18.1%              | 39.1%              | 19.9%              | 14.7%             |
| Pepper      | 18.8%              | 17.6%              | 57.1%              | 26.2%             |
| Potato      | 21.1%              | 16.8%              | 58.2%              | 19.2%             |
| Pumpkin     | 38.3%              | 48.9%              | 44.5%              |  7.9%             |
| Quinoa      | 88.6%              | 75.6%              | 88.9%              | 33.9%             |
| SugarBeet   | 88.4%              | 58.7%              | 95.5%              | 96.0%             |
| Sunflower   | 80.0%              | 73.1%              | 85.1%              | 74.2%             |
| SweetPotato | 38.7%              |  9.5%              | 32.3%              | 20.3%             |
| Tomato      | 60.1%              | 71.5%              | 43.7%              | 76.7%             |
| Wheat       | 72.6%              | 90.4%              | 83.9%              | 86.4%             |
| **GLOBAL**  | **57.2%**          | **52.8%**          | **58.1%**          | **49.1%**         |

*PB BT=1: modelos EXP-003 con bottleneck=1, evaluados con PBLoss sobre dataset de amplitud.

### Resultados

Parcelas fiables identificadas | 1222 / 1777 (68.7 %)
EXP-001 referencia (MSE BT=1) | 1240 / 1777 (69.8 %)
EXP-003 referencia (PB BT=4)  | 1368 / 1777 (77.0 %)
Diferencia vs EXP-001: −18 parcelas (−1.1 pp)
Diferencia vs EXP-003: −146 parcelas (−8.3 pp)

### Observaciones

- Aumentar BT de 1 a 4 **no mejora** la separabilidad global en ninguna métrica:
  MSE: 57.2% → 52.8% (−4.4 pp); PB: 58.1% → 49.1% (−9.0 pp)
- **PB BT=1 es la configuración con mayor separabilidad global** (58.1%),
  ganando en 11 de 16 clases frente a MSE BT=1
- **Excepción estructural — Fallow:** amplitud SAR cercana a 0 → ratios
  x/y o y/x muy grandes → PBLoss numéricamente inestable para esta clase
- BT=4 mejora clases con señal SAR fuerte y bien diferenciada
  (Cotton, Maize, Wheat, Tomato) pero perjudica clases de señal débil o
  ambigua (Fallow, Quinoa, SweetPotato, Pumpkin)
- La separabilidad a nivel de píxel y el número de parcelas fiables no son
  equivalentes: EXP-003 (PB BT=4) obtuvo más parcelas fiables (1368)
  que EXP-001 (MSE BT=1, 1240) a pesar de menor separabilidad global