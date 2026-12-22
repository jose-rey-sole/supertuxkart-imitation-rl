# Agente de carreras en SuperTuxKart: imitación (profesor → estudiante) + RL

Agente que conduce **SuperTuxKart** usando solo la imagen RGB del juego (con HUD). Combina aprendizaje por imitación
con un profesor que usa estado privilegiado del simulador y ajuste posterior con aprendizaje por refuerzo (PPO) con una
función de recompensa propia. Proyecto final del curso de Deep Learning (UTEC, Lima).

> El juego es **SuperTuxKart** (software libre), controlado con el toolkit del curso (`stk_agent`, sobre PySuperTuxKart2).
> No se usa ningún juego, ROM ni emulador de Nintendo.

![El agente entregado conduciendo en candela_city](media/agente_pc2.gif)

*El agente entregado (PC2) en `candela_city`, en una carrera de 8 karts contra los bots del juego.*

## Problema y objetivo
Un único agente por grupo debía completar circuitos y obtener la mejor posición frente a los agentes de otros grupos.
Restricciones de ejecución: la política solo ve el **RGB con HUD** (30 Hz); controla `steer`, `acceleration`, `brake`,
`nitro`, `drift`, `fire` y `rescue`; máximo 5 GB de VRAM. El estado privilegiado del simulador y los conductores
automáticos solo se usaron **para entrenar** (profesor, crítico, recompensa), con autorización del profesor del curso.

## Enfoque
```
 episodios humanos ─────────────┐
 profesor privilegiado ─────────┼─► imitación (BC) ─► DAgger ─► política RGB ─► PPO (crítico privilegiado,
 (pure pursuit sobre línea      │   (estudiante)      (el estudiante           recompensa propia) ─► agente final
  de mínima curvatura)          │                      conduce, el profesor
 estado del simulador ──────────┘                      etiqueta)
```
1. **Profesor** ([racing/teacher.py](racing/teacher.py), [racing/raceline.py](racing/raceline.py)): línea de mínima
   curvatura + perfil de velocidad + pure pursuit; usa nitro (con comprobación de frenado), derrape, recoge cajas y
   nitro, usa objetos y se recupera de atascos. Solo existe en entrenamiento.
2. **Estudiante** ([fusion/model.py](fusion/model.py), `FusionNet`): encoder residual sobre un par de cuadros
   (72×128, 6 canales), memoria de 8 pasos con GRU de 512 y cabezas auxiliares (acciones futuras, velocidad/en pista,
   geometría). Pérdida: 5·volante (smooth L1) + BCE de botones con `pos_weight` + términos auxiliares. Pesos por cuadro
   (atasco ×20, DAgger ×3, extra fuera de pista, tope 30).
3. **DAgger** ([racing/collect_teacher.py](racing/collect_teacher.py)): el estudiante conduce y el profesor etiqueta.
4. **ActionNet / "N2"** ([fusion/actionnet.py](fusion/actionnet.py)): ResNet-18 de 4 canales (RGB 160×90 + canal de
   diferencia con el cuadro de 5 decisiones atrás), 7 salidas, sin memoria. Investigué ActionNet y lo implementé en el agente
   a partir del código que me proporcionó un compañero de equipo. Aquí está su arquitectura reconstruida a partir de los
   pesos, no el código de su imitación original.
   El agente entregado al curso fue N2 afinado con PPO.
5. **RL** ([fusion/train_ppo_vec.py](fusion/train_ppo_vec.py), [fusion/train_rl_hybrid.py](fusion/train_rl_hybrid.py),
   [fusion/rl_env.py](fusion/rl_env.py)): actor solo RGB, crítico privilegiado de 151 variables, penalización KL hacia
   el modelo de partida, simuladores en paralelo.
6. **Guardia anti-atasco** ([imitation/unstuck.py](imitation/unstuck.py)): detector basado en diferencia de cuadros y
   velocidad predicha; reversa y, si no basta, rescate.

### Función de recompensa (por paso, valores base de `rl_env.W`)
| Término | Peso |
|---|---|
| Progreso (Δ distancia, recortada a ±4) | +0.10 |
| Tiempo | −0.005 |
| Fuera de pista (× velocidad) | −0.0025 |
| Parado (>15 pasos con \|v\|<1) | −0.05 |
| Reversa sostenida (>45 pasos) | −0.04 |
| Choque (caída brusca de velocidad) | −0.10 × caída (máx. 3) |
| Plátano / chicle | −1.0 |
| Adelantamiento | +0.02 |
| Volantazo (\|Δ steer\|) | −0.01 |
| Acaparar objeto (>180 pasos) | −0.005 |
| Usar objeto / usarlo con sentido / recogerlo | +0.2 / +0.8 / +0.25 |
| Nitro con efecto | +0.03 |
| Vuelta completada | +3.0 |
| Meta | +10 + 2.0 × (posición normalizada) |
| Atasco que corta el episodio | −4.0 |

Existe además una receta "agresiva" (`AGGRESSIVE_REWARD`) y las corridas sobrescriben pesos por línea de comandos
(`--reward clave=valor ...`). La receta exacta de cada corrida está en sus scripts de lanzamiento y registros, que
**no** se incluyen en este repositorio.

## Contribución y créditos
- **Autor del repositorio:** José Rey Solé (Ingeniería Mecatrónica, UTEC).
- **Trabajo en equipo:** el proyecto se desarrolló en equipo. Investigué ActionNet y lo implementé en el agente; el código base
  del modelo me lo proporcionó un compañero. No se publican sus pesos ni su código de imitación original.
- **Código de este repositorio:** profesor privilegiado, recolección DAgger, FusionNet, entrenamiento BC, entorno y
  recompensa de RL y herramientas de evaluación.
- **Curso y terceros:** curso de Deep Learning, UTEC. Toolkit `stk_agent` entregado por el profesor (no incluido),
  [SuperTuxKart](https://supertuxkart.net/) (GPL) y PySuperTuxKart2.
- Referencias usadas en decisiones de diseño: DAgger (Ross et al., 2011), PPO (Schulman et al., 2017), model soups
  (Wortsman et al., 2022), InfoNCE temporal (ATC) para el preentrenamiento SSL opcional.

## Resultados
**4.º puesto en la competencia final del curso.**

Ver [results/RESULTADOS.md](results/RESULTADOS.md). Resumen (evaluaciones internas, 8 karts, dificultad 2):
- FusionNet v11L con guardia: 35/40 carreras terminadas, puesto medio 6.85, 88.4 s de media a 1 vuelta.
- Modelo entregado (N2 + RL): puesto medio 7.10/8 con 100 % de llegadas en 20 carreras de nivel medio; 1.º en 10/10 en
  las rutas fáciles.
- El RL posterior **no** mostró una mejora estadísticamente demostrable sobre su modelo de partida.

El motor no es determinista y la mayoría de las diferencias entre variantes están dentro del ruido.

## Cómo ejecutarlo
**Lo que debes conseguir por tu cuenta** (no está en el repositorio):
1. El toolkit `stk_agent` del curso (requiere `PySuperTuxKart2==0.7.4`) y los assets de SuperTuxKart.
2. Episodios humanos de demostración y los pesos entrenados (no se publican; los datos incluyen episodios de otros
   grupos).

```bash
python -m venv .venv && .venv/Scripts/activate      # Python 3.11+ recomendado
pip install -r requirements.txt
pip install -e /ruta/al/toolkit/stk_agent             # toolkit del curso
```

El código usa módulos planos con `sys.path` relativo: ejecuta los scripts desde la raíz del repositorio.

```bash
# 1. dataset desde episodios (ver imitation/select_episodes.py y imitation/build_dataset.py)
python imitation/build_dataset.py --help
# 2. demostraciones del profesor (+ DAgger)
python racing/collect_teacher.py --help
# 3. imitación (estudiante)
python fusion/train_bc.py --help
# 4. RL (PPO con simuladores en paralelo)
python fusion/train_ppo_vec.py --help
# 5. evaluación emparejada en varias pistas y semillas
python racing/eval_variants.py --help
```
El agente de entrega ([agent_entrega/agent.py](agent_entrega/agent.py)) espera `weights/model.pt` junto a él y
expone `act(rgb)`, `reset()` y `close()`. Configuraciones de carrera en [configs/](configs).

> Estado: el código se publica como registro del proyecto. Los datos usados para entrenar se eliminaron, así que
> **reproducir el entrenamiento completo requiere recolectar o conseguir datos nuevos**. Los scripts no se han
> reprobado después de reorganizarlos en este repositorio.

## Limitaciones y qué mejoraría
- **Brecha profesor → estudiante:** en diagnósticos internos de estudiantes anteriores (modelo pequeño), el estudiante RGB
  llegaba a ~70 % de la velocidad del profesor en pista y se salía de la pista con más frecuencia que él.
- **Generalización:** pistas no vistas (p. ej. `hacienda`, `xr591`) siguen siendo las más difíciles; `mines` hace
  caer el motor.
- **Dependencia de la guardia anti-atasco** y de umbrales de acciones raras (nitro, objetos) que casi no se disparan.
- **RL:** no superó de forma demostrable al modelo de partida; la recompensa por paso no sirve para juzgar progreso.
- **Evaluación ruidosa:** el motor no es determinista; harían falta más carreras emparejadas (≈130 para detectar 1 puesto).
- **Mejoras:** evasión de obstáculos entrenada, datos de recuperación, validar umbrales calibrados en carreras y
  comparar contra más baselines con semillas reservadas.
