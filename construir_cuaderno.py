"""Arma Avance1_Grupo.ipynb (celdas markdown + código). Se ejecuta luego con nbconvert."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Avance 1 – Simulación de la Revisión Técnica Vehicular (RTV) en Loja
**Simulación y Realidad Virtual · 6-ITIL-A · UIDE Loja**
Integrantes: Eduardo Pardo, James Romero, Ángel Paladines

Pregunta de simulación: ¿cuánto espera en promedio un vehículo liviano desde que llega al Centro de RTV de Loja hasta que entra a la línea de revisión, y cuántos vehículos se acumulan en la fila, durante las tres primeras horas de atención de un día laborable, con (A) orden de llegada, (B) turnos por franja de 30 minutos y (C) turnos más una línea adicional?

**Datos:** registros de pagos del rubro *REVISION VEHICULAR* del GAD Municipal de Loja (enero 2021 – 27 de noviembre de 2026). Cada fila es un vehículo que pagó la revisión; la fecha de emisión coincide con la fecha del servicio, así que cada fila equivale a un vehículo atendido ese día.
**LOPDP:** las placas se reemplazaron por un seudónimo HMAC-SHA256 con una clave aleatoria que se descartó; solo se conserva el último dígito (necesario para el calendario). No hay nombres, cédulas ni datos de contacto.""")

code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
import simpy
rng = np.random.default_rng(2026)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10})

# En Colab: subir el CSV al panel de archivos o usar la URL raw del repositorio
RUTA = "datos/Datos_Grupo_RTV_Loja.csv"
datos = pd.read_csv(RUTA, parse_dates=["fecha"], dtype={"digito_placa": "string"})
print(datos.shape)
datos.head()""")

md("## 4. Revisión de la hoja de datos")
code("""print("Rango de fechas:", datos.fecha.min().date(), "a", datos.fecha.max().date())
print("Registros por año:"); print(datos.anio.value_counts().sort_index())
print("\\nEstado del pago:"); print(datos.estado.value_counts())
# Revisiones por día (variable principal)
diario = datos.groupby("fecha").size().rename("revisiones").to_frame()
diario["dia_semana"] = diario.index.dayofweek
print("\\nDías con registros:", len(diario))""")

code("""# El calendario por último dígito de placa se ve en los datos (2025)
d25 = datos[datos.anio == 2025]
tabla = pd.crosstab(d25.mes, d25.digito_placa)
fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(tabla.values, cmap="Greys", aspect="auto")
ax.set_xticks(range(tabla.shape[1]), tabla.columns); ax.set_yticks(range(12), range(1, 13))
ax.set_xlabel("Último dígito de la placa"); ax.set_ylabel("Mes de 2025")
ax.set_title("Revisiones por mes y dígito de placa (2025)")
fig.colorbar(im, ax=ax, label="vehículos"); plt.tight_layout(); plt.savefig("fig_calendario.png", dpi=200); plt.show()""")

md("""## 5. Primer análisis
**Variable principal:** número de vehículos revisados por día hábil (lunes a viernes) en 2025, el último año completo. Se excluyen sábados (son excepcionales: 11 en todo el periodo).""")
code("""x = diario[(diario.index.year == 2025) & (diario.dia_semana < 5)]["revisiones"]
n, media, desv = len(x), x.mean(), x.std(ddof=1)
print(f"n = {n} días hábiles")
print(f"Media = {media:.2f} vehículos/día | Desviación estándar = {desv:.2f}")
print(f"Mínimo = {x.min()} | Mediana = {x.median():.0f} | Máximo = {x.max()}")
print(f"Asimetría = {stats.skew(x):.3f} | Varianza/Media = {x.var()/media:.2f}")""")

code("""fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(x, bins=20, density=True, color="lightgrey", edgecolor="black", label="Datos 2025")
g = np.linspace(x.min(), x.max(), 300)
ax.plot(g, stats.norm.pdf(g, media, desv), "k-", lw=2, label=f"Normal({media:.0f}, {desv:.0f})")
ax.set_xlabel("Vehículos revisados por día hábil"); ax.set_ylabel("Densidad")
ax.set_title("Histograma de la demanda diaria de RTV – Loja 2025"); ax.legend()
plt.tight_layout(); plt.savefig("fig_histograma.png", dpi=200); plt.show()""")

md("""**Distribución sospechada.** Un conteo diario de llegadas suele modelarse como Poisson, pero aquí la varianza es unas 16 veces la media, así que Poisson queda descartada: hay mucha más variabilidad de la que permite. Como cada día es la suma de muchas decisiones independientes de propietarios, por el teorema central del límite esperamos una forma aproximadamente **Normal**. La alternativa discreta que admite sobredispersión es la **Binomial Negativa**. Probamos ambas.""")

code("""# Kolmogorov-Smirnov con parámetros estimados de los propios datos:
# se usa goodness_of_fit (Monte Carlo), que corrige el sesgo del KS clásico en ese caso.
res_n = stats.goodness_of_fit(stats.norm, x.values, statistic="ks", rng=rng, n_mc_samples=2000)
print(f"Normal  -> D = {res_n.statistic:.4f}, p = {res_n.pvalue:.4f}")

# Chi-cuadrado contra Binomial Negativa (método de momentos)
p_nb = media / x.var(); r_nb = media * p_nb / (1 - p_nb)
cortes = np.quantile(x, np.linspace(0, 1, 9)); cortes[0], cortes[-1] = -np.inf, np.inf
obs = np.histogram(x, bins=cortes)[0]
cdf = stats.nbinom.cdf(np.floor(cortes[1:-1]), r_nb, p_nb)
esp = n * np.diff(np.concatenate([[0], cdf, [1]]))
chi2 = ((obs - esp) ** 2 / esp).sum(); gl = len(obs) - 1 - 2
print(f"BinNeg (r={r_nb:.2f}, p={p_nb:.4f}) -> chi2 = {chi2:.2f}, gl = {gl}, p = {stats.chi2.sf(chi2, gl):.4f}")""")
C_INTERP = len(C)
md("""**Interpretación.** Con α = 0,05 ambas pruebas rechazan el ajuste (Normal: D = 0,062, p ≈ 0,03; Binomial Negativa: χ² = 14,4 con 5 gl, p ≈ 0,01). El rechazo de la Normal es marginal (no se rechaza con α = 0,01) y viene de la **cola izquierda**: la asimetría es negativa (−0,53) porque hay días con muy pocas revisiones (feriados, jornadas cortas, primeros días de mes). Para el prototipo usamos la Normal como aproximación de trabajo; en el Avance 2 vamos a separar los días atípicos o muestrear directamente de la distribución empírica, y a probar si la demanda cambia según el día de la semana y la semana del mes.""")

md("""## 6. Prototipo mínimo del modelo (SimPy)
Un día laborable del centro con tres escenarios. La **demanda diaria sale de nuestros datos** (Normal ajustada arriba). El número de líneas (3) lo observamos en la visita al centro. Lo que la base no trae (horas de llegada, tiempos de servicio) va marcado como `# SUPUESTO` y se reemplaza en el Avance 2 con la medición en el centro.""")

code("""DEMANDA_MEDIA, DEMANDA_DESV = media, desv        # de los datos 2025
APERTURA_MIN = 9 * 60          # SUPUESTO: jornada de 9 horas (p. ej. 07:30-16:30)
VENTANILLAS = 2                # SUPUESTO: ventanillas de recepción
T_VENTANILLA = 3.0             # SUPUESTO: media exponencial de 3 min en ventanilla
LINEAS_HOY = 3                 # OBSERVADO en la visita: el centro tiene 3 líneas (Línea 1, 2 y 3)
T_LINEA = (3, 5, 8)            # SUPUESTO calibrado con los datos: tiempo de ciclo por vehículo en cada línea
                               # (varios carros avanzan a la vez por las estaciones). Con 3 líneas y 9 h, un ciclo
                               # medio de ~5,3 min da capacidad para ~300 vehículos/día, por encima del máximo
                               # observado en 2025 (259). Se reemplaza con la medición en el centro.
P_DOCS_MAL = 0.05              # SUPUESTO: 5 % sale en ventanilla por pagos o documentos
P_MADRUGADA = 0.35             # SUPUESTO: en el escenario A, 35 % ya está en la fila al abrir
FRANJA = 30                    # turnos cada 30 min (escenarios B y C)
VENTANA = 180                  # métrica: primeras 3 horas
REPLICAS = 100

def llegadas(escenario, n):
    if escenario == "A":
        k = rng.binomial(n, P_MADRUGADA)
        madrugada = np.zeros(k)                                   # todos esperan al abrir
        resto = np.sort(rng.uniform(0, APERTURA_MIN * 0.7, n - k))  # SUPUESTO: el resto llega antes de las 6 h
        return np.concatenate([madrugada, resto])
    franjas = APERTURA_MIN // FRANJA
    cupo = int(np.ceil(n / franjas))
    t = np.repeat(np.arange(franjas) * FRANJA, cupo)[:n]
    return np.sort(np.clip(t + rng.uniform(-5, 10, n), 0, None))  # SUPUESTO: puntualidad -5/+10 min

def un_dia(escenario):
    env = simpy.Environment()
    vent = simpy.Resource(env, VENTANILLAS)
    lineas = simpy.Resource(env, LINEAS_HOY + (1 if escenario == "C" else 0))
    n = max(int(round(rng.normal(DEMANDA_MEDIA, DEMANDA_DESV))), 1)
    esperas, cola_max, atendidos, docs = [], [0], [0], [0]

    def vehiculo(t_lleg):
        yield env.timeout(t_lleg)
        with vent.request() as r:
            yield r
            yield env.timeout(rng.exponential(T_VENTANILLA))
        if rng.random() < P_DOCS_MAL:
            docs[0] += 1
            return
        with lineas.request() as r:
            cola_max[0] = max(cola_max[0], len(lineas.queue))
            yield r
            if t_lleg <= VENTANA:
                esperas.append(env.now - t_lleg)
            yield env.timeout(rng.triangular(*T_LINEA))
            atendidos[0] += 1

    for t in llegadas(escenario, n):
        env.process(vehiculo(t))
    env.run(until=APERTURA_MIN)          # al cierre, los que siguen en fila no se atienden
    return np.mean(esperas) if esperas else 0.0, cola_max[0], n - atendidos[0] - docs[0]

resultados = []
for esc in "ABC":
    for rep in range(REPLICAS):
        e, q, s = un_dia(esc)
        resultados.append({"escenario": esc, "espera_min": e, "cola_max": q, "sin_atender": s})
res = pd.DataFrame(resultados)

def ic95(s):
    m, h = s.mean(), stats.t.ppf(0.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s))
    return f"{m:.1f} ± {h:.1f}"
resumen = res.groupby("escenario").agg(espera_min=("espera_min", ic95), cola_max=("cola_max", ic95),
                                       sin_atender=("sin_atender", ic95))
resumen.index = ["A: orden de llegada", "B: turnos 30 min", "C: turnos + 1 línea"]
resumen.columns = ["Espera antes de la línea, 3 primeras h (min)", "Cola máxima (vehículos)", "Sin atender al cierre"]
resumen""")

code("""fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot([res[res.escenario == e].espera_min for e in "ABC"], tick_labels=["A", "B", "C"],
           patch_artist=True, boxprops=dict(facecolor="lightgrey"))
ax.set_ylabel("Espera promedio antes de la línea (min)"); ax.set_xlabel("Escenario")
ax.set_title(f"Espera en las 3 primeras horas · {REPLICAS} días simulados por escenario")
plt.tight_layout(); plt.savefig("fig_escenarios.png", dpi=200); plt.show()""")
C_CONCL = len(C)
md("""**Lectura del resultado.** Con las 3 líneas observadas y el ciclo calibrado con los datos, pasar de orden de llegada a turnos baja la espera de las tres primeras horas de unos 50 minutos a unos 5, y la cola máxima de unos 15 vehículos a 3 o 4. Agregar una cuarta línea casi no cambia nada en un día promedio y en ningún escenario quedan vehículos sin atender al cierre: el problema de las mañanas es que todos llegan a la misma hora, no que falte capacidad. Estos números sirven para comparar escenarios, no como predicción: las horas de llegada y los tiempos de ventanilla y de línea son supuestos que vamos a medir en el centro para el Avance 2, junto con el escenario de los días pico y de diciembre.""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Avance1_Grupo.ipynb")
print(C_INTERP, C_CONCL)
