<!-- VERSION: EXP-P4-bitacora-v1 -->
# EXP-P4 — Bitácora

**Experimento 4: Cuantización de los modelos de denoising con TensorRT y efecto de la precisión numérica sobre la calidad**

- Identificador: EXP-P4. Inicio: 2026-12-11.
- Etiquetas: [V] verificado en la Jetson o en un CSV/log; [E] estimación; [I] inferencia.
- Las decisiones D<n> continúan la numeración de EXP-P3. El primer número se fija al leer el último D de EXP-P3_bitacora.md (Paso 1a, fichero P4_paso1_repo.txt).

## Objetivo

Convertir los 7 modelos de P3 en engines de TensorRT en FP32, FP16 e INT8; medir cuánta calidad pierde cada precisión y en qué capas; y dejar los engines y su manifiesto listos para que P5 mida el coste por perfil. Todo en MAXN. Los números de coste de esta fase son sondas de cordura y no resultados.

## Entradas heredadas de P3 (según el contexto; pasan a [V] cuando el Paso 1a lo compruebe)

- 7 ONNX (opset 17, entrada "entrada" (N, 2, 1024), salida "salida", batch dinámico de 1 a 32): unet64_no_s2; unet16_no_s1, unet16_resp_a0.3_s1, unet16_akd_b0.03_s3; unet4_no_s3, unet4_resp_a0.3_s3, unet4_akd_b0.03_s3. Pendiente de verificar.
- El .onnx del teacher solo existe en la Jetson (D70). Pendiente de verificar.
- Datos: train 40.000, val 5.000, test 5.000 (5 × 1.000 a 0/5/10/15/20 dB). Pendiente de verificar con hashes.txt.
- Referencia de calidad: modelos/calidad.csv (PyTorch, "FP32 (TF32 permitido)").

## Paso 1 — Entorno y punto de partida

Estado: en curso.

- Dividido en 1a (diagnóstico de solo lectura, puede hacerse con escritorio) y 1b (paso a MAXN y condiciones de medida). Motivo: antes de cambiar el modo hay que ver qué controla el lanzador de P2, qué ID tiene MAXN en /etc/nvpmodel.conf y si el cambio desde 25W pide reinicio. No es una decisión metodológica, solo el orden de ejecución.

## Reglas fijadas antes de ver resultados (A5)

Pendientes (se fijan en el Paso 2). No se construye ni se evalúa ningún engine hasta tener escrita esta sección.

## Decisiones

(Ninguna todavía.)

## Avisos metodológicos abiertos

- Optimization profile 1/8/32: TensorRT elige las tácticas para la forma "opt" (8). Si P5 mide batch 1 y 32 con ese engine, las dos latencias se miden con tácticas que no se eligieron para ellas [I]. Se resuelve en el Paso 2 (un perfil con opt=8, varios perfiles en un mismo engine o un engine por batch).

## Pendientes

- Paso 1a: versiones, SHA-256 de ONNX y datos, parse de TensorRT, estado del modo.
- Paso 1b: MAXN y condiciones de medida, versión de medir.py.
- Último D de EXP-P3, para numerar las decisiones de P4.
