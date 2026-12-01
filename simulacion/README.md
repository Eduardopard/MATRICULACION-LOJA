# Simulación y Realidad Virtual – Avance 1

Simulación de eventos discretos (SimPy) de la Revisión Técnica Vehicular en el Centro de RTV de Loja.
Integrantes: Eduardo Pardo, James Romero y Ángel Paladines.

| Carpeta / archivo | Contenido |
|---|---|
| `Avance1_Grupo.ipynb` | Cuaderno ejecutado: revisión de datos, primer análisis (histograma, media, desviación, KS y chi-cuadrado) y prototipo SimPy con escenarios A, B y C |
| `construir_cuaderno.py` | Script que genera el cuaderno |
| `datos/Datos_Grupo_RTV_Loja.csv` | 196.363 pagos del rubro REVISION VEHICULAR del GAD Municipal de Loja (2021 – nov 2026), seudonimizados |
| `datos/Datos_Grupo_RTV_diario.csv` | Vehículos revisados por día |
| `figuras/` | Modelo conceptual y figuras del análisis |
| `fotos/` | Fotos de la visita al centro (placas difuminadas) |
| `docs/Avance1_Grupo.docx` | Documento del avance |

## Datos personales (LOPDP)
Las placas se reemplazaron por un seudónimo HMAC-SHA256 con una clave aleatoria descartada; solo se conserva el último dígito.
Se eliminó la columna de texto libre «Detalle» porque repetía placas. El Excel original **no** se sube al repositorio.

## Cómo correr
```bash
pip install simpy pandas numpy scipy matplotlib
jupyter nbconvert --to notebook --execute simulacion/Avance1_Grupo.ipynb
```
En Colab: abrir el cuaderno y subir `datos/Datos_Grupo_RTV_Loja.csv` a la misma ruta.
