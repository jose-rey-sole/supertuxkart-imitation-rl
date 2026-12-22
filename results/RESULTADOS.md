# Resultados medidos

Todas las cifras son **evaluaciones internas del equipo** (el motor no es determinista, así que diferencias pequeñas
son ruido). No son el resultado de la competencia final del curso. Cada fila indica condiciones y fuente.

## Modelo propio de imitación (FusionNet "large", llamado v11L)
Entrenado desde cero, 10 épocas (≈43–45 min por época en una GPU de portátil), con demostraciones del profesor
privilegiado + DAgger + episodios humanos. Registro de entrenamiento: pérdida 19.44 (época 1) → 7.99 (época 10);
error medio absoluto del volante en validación 0.265 → 0.1895.

| Evaluación (20 pistas, 8 karts, dificultad 2, 1 vuelta) | Terminadas | Tiempo medio | Puesto medio |
|---|---|---|---|
| v11L + guardia anti-atasco, 2 semillas (40 carreras) | 35/40 | 88.4 s | 6.85 |
| v11L, 3 semillas (60 carreras) | 53/60 | 90.7 s | 6.88 |
| Modelo pequeño previo (v9), sin guardia | 29/40 | 119.8 s | 7.60 |

## Modelo entregado al curso (N2 + RL, "PC2")
N2 es el modelo ActionNet (ResNet-18 de 4 canales), implementado a partir del código de un compañero de equipo; aquí
solo se incluye su arquitectura reconstruida. El equipo lo afinó con PPO (≈270 iteraciones, mejor copia = "PC2").

| Evaluación | Resultado |
|---|---|
| 20 pistas, 8 karts, nivel medio, 20 carreras (semilla 41900) | puesto medio 7.10 / 8, llega en el 100 % |
| Rutas fáciles (hacienda y scotland), 5 semillas | 1.º en 10/10 carreras |

## Lo que NO funcionó (importante para interpretar lo anterior)
- El RL posterior no superó de forma demostrable a su modelo de partida: los intervalos de confianza al 95 % de casi
  todas las variantes incluyen el cero.
- Ensamble v11L + v14L: peor que cada modelo por separado (50/60, puesto 7.28).
- Rondas adicionales de DAgger: meseta; sin ganador claro.
- Ajustar parámetros del profesor: menos de 1 % de cambio.
- Sin guardia anti-atasco los agentes terminan bastantes menos carreras.
