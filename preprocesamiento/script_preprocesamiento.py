import argparse
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.fft import rfft, rfftfreq
from scipy.signal import spectrogram, butter, sosfilt
from scipy.ndimage import uniform_filter1d


#######################################
# Carga de datos
#######################################

def carga_espacio_temporal(ruta_df, fs):
    """
    Carga un archivo CSV con señales HD-EMG. Calcula la media espacial (global) de los canales
    para las gráficas exploratorias y conserva también la matriz de los 64 canales por separado
    (necesaria para construir la entrada multicanal de la red), además del canal AUX (Trigger).

    El canal AUX es opcional: algunos ficheros (p.ej. grabaciones MVC antiguas) solo tienen
    65 columnas (tiempo + 64 canales EMG) sin columna AUX. En ese caso se devuelve None
    como cuarto elemento y cargar_mvc lo gestiona usando la grabación completa.

    Args:
        ruta_df (str): Ruta al archivo CSV que contiene los datos.
        fs (int o float): Frecuencia de muestreo en Hz.

    Returns:
        tuple:
            - numpy.ndarray: Vector de tiempo.
            - numpy.ndarray: Señal EMG global promediada (64 canales -> 1), solo para visualización.
            - numpy.ndarray: Matriz (n_muestras, n_canales) con los 64 canales sin promediar.
            - numpy.ndarray | None: Canal AUX (Trigger) completo, sin recortar. None si el
              fichero no tiene columna AUX.
    """
    df = pd.read_csv(ruta_df, sep=';', header=None, skiprows=4, decimal=',')

    n_nan = df.iloc[:, 1:65].isna().sum().sum()
    if n_nan > 0:
        print(f'  [!] {n_nan} valores NaN detectados en {ruta_df}, interpolando antes de filtrar '
              '(un NaN sin corregir aquí se propaga a todo el canal al pasar por el filtro IIR)')
        df.iloc[:, 1:65] = df.iloc[:, 1:65].interpolate(
            method='linear', limit_direction='both', axis=0
        )

    emg_canales = df.iloc[:, 1:65].values          # (n_muestras, n_canales)
    aux = df.iloc[:, 65].values if df.shape[1] > 65 else None   # None si no hay columna AUX
    emg_global = emg_canales.mean(axis=1)          # solo para los plots exploratorios
    n_muestras = emg_canales.shape[0]
    tiempo = np.arange(n_muestras) / fs
    return tiempo, emg_global, emg_canales, aux


#######################################
# Recorte por Trigger (canal AUX)
#######################################

def recortar_por_trigger(aux, fs, umbral=None, margen_ms=0):
    """
    Determina los índices de inicio y fin de la contracción a partir del canal AUX.

    Detecta automáticamente el número de pulsos y adapta el recorte.

    Args:
        aux (numpy.ndarray): Canal AUX / Trigger (valores analógicos o digitales).
        fs (int o float): Frecuencia de muestreo en Hz.
        umbral (float | None): Umbral para binarizar la señal AUX. Si es None se usa
            la mitad del rango (max + min) / 2, lo que funciona con cualquier escala.
        margen_ms (int): Margen adicional en milisegundos que se descarta en los
            extremos del recorte para evitar artefactos de transición (default: 0).

    Returns:
        tuple:
            - int: Índice de inicio (inclusive).
            - int: Índice de fin (exclusive).

    Raises:
        ValueError: Si no se detecta ningún flanco de subida en la señal AUX.
    """
    if umbral is None:
        umbral = (aux.max() + aux.min()) / 2.0

    activo = (aux > umbral).astype(int)
    flancos_subida = np.where(np.diff(activo) == 1)[0] + 1
    n_flancos = len(flancos_subida)

    if n_flancos == 1:
        idx_inicio = 0
        idx_fin = int(flancos_subida[0])

    elif n_flancos >= 2:
        idx_inicio = int(flancos_subida[0])
        idx_fin = int(flancos_subida[-1])

    else:
        raise ValueError(
            "No se ha detectado ningún flanco de subida en el canal AUX. "
            "Comprueba el umbral o la columna del trigger."
        )

    # Aplicar margen
    margen_muestras = int(margen_ms * fs / 1000)
    idx_inicio = min(idx_inicio + margen_muestras, idx_fin)
    idx_fin = max(idx_fin - margen_muestras, idx_inicio)

    return idx_inicio, idx_fin


def extraer_sujeto_y_sesion(ruta_fichero):
    """
    Extrae el ID numérico de sujeto y la sesión/carga (kg) a partir del nombre del fichero,
    asumiendo la convención usada en todo el pipeline: 'S00X_Carga.csv' (p.ej. 'S007_8.csv').

    Args:
        ruta_fichero (str): Ruta (o solo nombre) del fichero CSV de la contracción.

    Returns:
        tuple[int | None, int | None]: (id_sujeto, sesion). None en la posición que no se
        haya podido parsear (p.ej. nombres de fichero que no siguen la convención).
    """
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    partes = nombre.split('_')

    id_sujeto = None
    if partes:
        m = re.search(r'(\d+)', partes[0])
        if m:
            id_sujeto = int(m.group(1))

    sesion = None
    if len(partes) > 1:
        try:
            sesion = int(float(partes[1]))
        except ValueError:
            sesion = None

    return id_sujeto, sesion


def cargar_tabla_recortes(ruta_tabla):
    """
    Carga la tabla de correcciones de recorte final por sujeto+sesión.

    El trigger final de la grabación se dispara varios segundos DESPUÉS de que el sujeto
    termine realmente la contracción (el botón se queda pulsado unos segundos de más).
    Esta tabla registra, para cada combinación sujeto+sesión (carga en kg), cuántos
    segundos hay que recortar del final del recorte por trigger para llegar al instante
    real de fallo muscular.

    Formato esperado (columnas separadas por '|', cabecera y líneas en blanco/separadoras
    ignoradas), p.ej.:
        ID sujeto | Sesion | Tiempo (s)
        4 | 8 | 15
        5 | 10 | 1.5

    Si el campo Tiempo está vacío para una fila, se asume 0 (sin corrección) para esa
    combinación sujeto+sesión. Si una combinación no aparece en absoluto en la tabla,
    el llamante debe decidir el valor por defecto (ver uso en `main`).

    Args:
        ruta_tabla (str): Ruta al fichero de texto con la tabla.

    Returns:
        dict[tuple[int, int], float]: Mapeo (id_sujeto, sesion) -> segundos a recortar.
    """
    correcciones = {}
    with open(ruta_tabla, 'r', encoding='utf-8') as fh:
        lineas = fh.readlines()

    for linea in lineas:
        linea = linea.strip()
        if not linea or '|' not in linea or linea.lower().startswith('id sujeto'):
            continue

        campos = [c.strip() for c in linea.split('|')]
        if len(campos) < 2:
            continue
        try:
            id_sujeto = int(float(campos[0]))
            sesion = int(float(campos[1]))
        except ValueError:
            continue

        tiempo_str = campos[2] if len(campos) > 2 else ''
        tiempo_s = float(tiempo_str) if tiempo_str else 0.0
        correcciones[(id_sujeto, sesion)] = tiempo_s

    return correcciones


def plot_trigger(tiempo, aux, idx_inicio, idx_fin, ruta_fichero, ruta_guardado):
    """
    Genera y guarda un gráfico del canal AUX mostrando el trigger y los límites de recorte.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo completo (antes del recorte).
        aux (numpy.ndarray): Canal AUX completo.
        idx_inicio (int): Índice de inicio del recorte.
        idx_fin (int): Índice de fin del recorte.
        ruta_fichero (str): Ruta del archivo original.
        ruta_guardado (str): Directorio donde se guardará la imagen.
    """
    fig, ax = plt.subplots(figsize=(12, 3))
    fig.suptitle(f'Trigger AUX — recorte ({os.path.basename(ruta_fichero)})', fontsize=14)

    ax.plot(tiempo, aux, color='gray', linewidth=0.8, label='AUX')
    ax.axvline(tiempo[idx_inicio], color='green', linewidth=1.5, linestyle='--', label='Inicio')
    ax.axvline(tiempo[idx_fin - 1], color='red', linewidth=1.5, linestyle='--', label='Fin')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Amplitud AUX')
    ax.legend()

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'trigger_{nombre}.png'))
    # plt.show()


#######################################
# Filtro pasa banda (8-500 Hz)
#######################################

def aplicar_filtro_pasa_banda(senal, fs=2000, f_low=8.0, f_high=500.0, orden=4):
    """
    Aplica un filtro pasa banda a una señal 1D o 2D.

    Args:
        senal (numpy.ndarray): Señal de entrada. Puede ser:
            - 1D (n_muestras,): señal global o de un único canal.
            - 2D (n_muestras, n_canales): todos los canales se filtran de forma independiente.
        fs (float): Frecuencia de muestreo en Hz (default: 2000).
        f_low (float): Frecuencia de corte inferior en Hz (default: 8.0).
        f_high (float): Frecuencia de corte superior en Hz (default: 500.0).
        orden (int): Orden del filtro (default: 4). A mayor orden, la
            transición es más pronunciada pero el retardo de grupo aumenta.

    Returns:
        numpy.ndarray: Señal filtrada, con la misma forma que la entrada.
    """
    nyq = fs / 2.0
    sos = butter(orden, [f_low / nyq, f_high / nyq], btype='bandpass', output='sos')
    if senal.ndim == 1:
        return sosfilt(sos, senal)
    # 2D: filtrar cada canal (columna) independientemente
    return np.stack([sosfilt(sos, senal[:, c]) for c in range(senal.shape[1])], axis=1)


def plot_senal_filtrada(tiempo, emg_global_cruda, emg_global_filtrada, ruta_fichero, ruta_guardado):
    """
    Compara la señal EMG global antes y después del filtro pasa banda (Matplotlib).

    Comparte el eje Y entre ambos paneles: si cada uno se autoescala por separado, un
    cambio real de amplitud/offset entre la señal cruda y la filtrada no se aprecia.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo en segundos (ya recortado por trigger).
        emg_global_cruda (numpy.ndarray): Señal global antes de filtrar.
        emg_global_filtrada (numpy.ndarray): Señal global tras aplicar el filtro pasa banda.
        ruta_fichero (str): Ruta del archivo original.
        ruta_guardado (str): Directorio donde se guardará la imagen generada.
    """
    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True, sharey=True)
    fig.suptitle('Señal EMG — Antes y después del filtro pasa banda', fontsize=14)

    axs[0].plot(tiempo, emg_global_cruda, color='darkblue', linewidth=0.7)
    axs[0].set_title('Sin filtrar')
    axs[0].set_ylabel('Amplitud (V)')

    axs[1].plot(tiempo, emg_global_filtrada, color='blue', linewidth=0.7)
    axs[1].set_title('Filtrada')
    axs[1].set_xlabel('Tiempo (s)')
    axs[1].set_ylabel('Amplitud (V)')

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'filtro_pasa_banda_{nombre}.png'))
    # plt.show()


def plotly_senal_filtrada(tiempo, emg_global_cruda, emg_global_filtrada, ruta_fichero):
    """
    Versión interactiva (Plotly) de la comparativa antes/después del filtro pasa banda.
    Usa el mismo rango en ambos ejes Y por el mismo motivo que la versión Matplotlib.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo en segundos (ya recortado por trigger).
        emg_global_cruda (numpy.ndarray): Señal global antes de filtrar.
        emg_global_filtrada (numpy.ndarray): Señal global tras aplicar el filtro pasa banda.
        ruta_fichero (str): Ruta del archivo original.
    """
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
        subplot_titles=('Sin filtrar', 'Filtrada')
    )

    fig.add_trace(
        go.Scatter(x=tiempo, y=emg_global_cruda, mode='lines',
                   line=dict(color='darkblue', width=0.8), name='Sin filtrar'),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=tiempo, y=emg_global_filtrada, mode='lines',
                   line=dict(color='blue', width=0.8), name='Filtrada'),
        row=2, col=1
    )

    y_min = min(np.min(emg_global_cruda), np.min(emg_global_filtrada))
    y_max = max(np.max(emg_global_cruda), np.max(emg_global_filtrada))
    fig.update_yaxes(title_text='Amplitud (V)', range=[y_min, y_max], row=1, col=1)
    fig.update_yaxes(title_text='Amplitud (V)', range=[y_min, y_max], row=2, col=1)
    fig.update_xaxes(title_text='Tiempo (s)', row=2, col=1)
    fig.update_layout(
        title_text=f'Señal EMG — Antes y después del filtro pasa banda ({os.path.basename(ruta_fichero)})',
        height=800, width=1200, showlegend=False
    )
    # fig.show()


def plot_verificacion_filtro(emg_global_cruda, emg_global_filtrada, fs, ruta_fichero, ruta_guardado,
                              f_low=8.0, f_high=500.0):
    """
    Compara el espectro de amplitud (FFT) de la señal cruda y la filtrada, superpuestos en escala
    logarítmica, marcando las frecuencias de corte del filtro pasa banda. Es la forma fiable de
    comprobar que el filtro está actuando, ya que en el dominio temporal el cambio puede ser sutil
    (el EMG ya oscila rápido alrededor de 0 y su energía está mayormente dentro de la banda).

    Args:
        emg_global_cruda (numpy.ndarray): Señal global antes de filtrar.
        emg_global_filtrada (numpy.ndarray): Señal global tras aplicar el filtro pasa banda.
        fs (float): Frecuencia de muestreo en Hz.
        ruta_fichero (str): Ruta del archivo original.
        ruta_guardado (str): Directorio donde se guardará la imagen.
        f_low (float): Frecuencia de corte inferior del filtro, en Hz.
        f_high (float): Frecuencia de corte superior del filtro, en Hz.
    """
    cruda_c = emg_global_cruda - np.mean(emg_global_cruda)
    filt_c = emg_global_filtrada - np.mean(emg_global_filtrada)

    amp_cruda = np.abs(rfft(cruda_c))
    amp_filt = np.abs(rfft(filt_c))
    freqs = rfftfreq(len(cruda_c), d=1 / fs)

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle(f'Verificación del filtro pasa banda — Espectro antes vs. después ({os.path.basename(ruta_fichero)})',
                 fontsize=14)

    ax.plot(freqs, amp_cruda, color='darkblue', linewidth=0.8, alpha=0.7, label='Sin filtrar')
    ax.plot(freqs, amp_filt, color='red', linewidth=0.8, alpha=0.8, label='Filtrada')
    ax.axvline(f_low, color='gray', linestyle='--', linewidth=1)
    ax.axvline(f_high, color='gray', linestyle='--', linewidth=1)
    ax.set_yscale('log')  # escala log: imprescindible para ver la atenuación fuera de banda
    ax.set_xlim(0, fs / 2)
    ax.set_xlabel('Frecuencia (Hz)')
    ax.set_ylabel('Amplitud (escala log)')
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'verificacion_filtro_{nombre}.png'))
    # plt.show()


#######################################
# Señal en bruto + rectificada
#######################################

def plot_hd_emg(tiempo, emg_global, ruta_fichero, ruta_guardado):
    """
    Genera y guarda un gráfico estático (Matplotlib) comparando la señal HD-EMG en bruto y rectificada.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo.
        emg_global (numpy.ndarray): Señal EMG global (ya filtrada).
        ruta_fichero (str): Ruta del archivo original (usado para el título y nombre del guardado).
        ruta_guardado (str): Directorio donde se guardará la imagen generada.
    """
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex='col')
    fig.suptitle(f'Comparativa HD-EMG ({os.path.basename(ruta_fichero)})', fontsize=14)

    axs[0].plot(tiempo, emg_global, color='blue', linewidth=0.8)
    axs[0].set_title('En Bruto')
    axs[0].set_ylabel('Amplitud (V)')

    axs[1].plot(tiempo, np.abs(emg_global), color='blue', linewidth=0.8)
    axs[1].set_title('Rectificada')
    axs[1].set_xlabel('Tiempo (s)')
    axs[1].set_ylabel('Amplitud (V)')

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'{nombre}.png'))
    # plt.show()


def plotly_hd_emg(tiempo, emg_global, ruta_fichero, ruta_guardado):
    """
    Genera un gráfico interactivo (Plotly) comparando la señal HD-EMG en bruto y rectificada.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo.
        emg_global (numpy.ndarray): Señal EMG global (ya filtrada).
        ruta_fichero (str): Ruta del archivo original (usado para el título).
        ruta_guardado (str): Directorio de salida.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=('En Bruto', 'Rectificada')
    )

    fig.add_trace(
        go.Scatter(x=tiempo, y=emg_global, mode='lines',
                   line=dict(color='blue', width=0.8)),
        row=1, col=1
    )
    fig.update_yaxes(title_text='Amplitud (V)', row=1, col=1)

    fig.add_trace(
        go.Scatter(x=tiempo, y=np.abs(emg_global), mode='lines',
                   line=dict(color='blue', width=0.8)),
        row=2, col=1
    )
    fig.update_xaxes(title_text='Tiempo (s)', row=2, col=1)
    fig.update_yaxes(title_text='Amplitud (V)', row=2, col=1)

    fig.update_layout(
        title_text=f'Comparativa HD-EMG ({os.path.basename(ruta_fichero)})',
        title_font=dict(size=14),
        height=800,
        width=1200,
        showlegend=False
    )
    # fig.show()


#######################################
# Rectificado + envolvente (media móvil)
#######################################

def filtro_mm(emg_global, ventana):
    """
    Aplica un filtro de media móvil a la señal EMG rectificada (para los plots globales).

    Args:
        emg_global (numpy.ndarray): Señal EMG global en bruto (ya filtrada en banda).
        ventana (int): Número de muestras para la ventana de la media móvil.

    Returns:
        pandas.Series: Señal suavizada tras aplicar la media móvil.
    """
    return pd.Series(np.abs(emg_global)).rolling(window=ventana, center=True).mean()


def calcular_envolvente_canales(emg_canales, ventana):
    """
    Rectifica y suaviza (media móvil) cada uno de los canales por separado, para obtener
    la envolvente de activación canal a canal. Esta envolvente es la que se usa como
    referencia de amplitud para la normalización por MVC (nunca para el análisis en
    frecuencia: una media móvil de varios cientos de muestras actúa como un filtro
    paso-bajo muy agresivo y eliminaría casi todo el contenido espectral útil).

    Args:
        emg_canales (numpy.ndarray): Señal (n_muestras, n_canales), ya filtrada en banda.
        ventana (int): Tamaño de la ventana de la media móvil, en muestras.

    Returns:
        numpy.ndarray: Envolvente (n_muestras, n_canales).
    """
    return uniform_filter1d(np.abs(emg_canales), size=ventana, axis=0)


def plot_filtro_mm(tiempo, emg_global, emg_suavizada, ventana_fmm, ruta_fichero, ruta_guardado):
    """
    Genera y guarda un gráfico (Matplotlib) comparando la señal rectificada original con la suavizada.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo.
        emg_global (numpy.ndarray): Señal EMG global original (filtrada en banda).
        emg_suavizada (pandas.Series): Señal suavizada por la media móvil.
        ventana_fmm (int): Tamaño de la ventana utilizada.
        ruta_fichero (str): Ruta del archivo original.
        ruta_guardado (str): Directorio donde se guardará la imagen generada.
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle(f'Filtro Media Móvil ({os.path.basename(ruta_fichero)})', fontsize=14)

    ax.plot(tiempo, np.abs(emg_global), color='lightblue', label='Señal Rectificada Original')
    ax.plot(tiempo, emg_suavizada, color='blue', linewidth=1,
            label=f'Media Móvil (Ventana: {ventana_fmm} m.)')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Amplitud (V)')
    ax.legend()

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'fmm_{nombre}.png'))
    # plt.show()


def plotly_filtro_mm(tiempo, emg_global, emg_suavizada, ventana_fmm, ruta_fichero):
    """
    Genera un gráfico interactivo (Plotly) del filtro de media móvil aplicado a la señal rectificada.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo.
        emg_global (numpy.ndarray): Señal EMG global original (filtrada en banda).
        emg_suavizada (pandas.Series): Señal suavizada por la media móvil.
        ventana_fmm (int): Tamaño de la ventana utilizada.
        ruta_fichero (str): Ruta del archivo original.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=tiempo, y=np.abs(emg_global), mode='lines',
        line=dict(color='lightblue'),
        name='Señal Rectificada Original'
    ))
    fig.add_trace(go.Scatter(
        x=tiempo, y=emg_suavizada, mode='lines',
        line=dict(color='blue', width=1),
        name=f'Media Móvil (Ventana: {ventana_fmm} m.)'
    ))

    fig.update_layout(
        title=dict(text=f'Filtro Media Móvil ({os.path.basename(ruta_fichero)})', font=dict(size=14)),
        xaxis_title='Tiempo (s)',
        yaxis_title='Amplitud (V)',
        width=1200, height=400,
        showlegend=True
    )
    # fig.show()


#######################################
# Normalización por MVC (Contracción Voluntaria Máxima)
#######################################

def cargar_mvc(ruta_mvc, fs, f_low=8.0, f_high=500.0, orden=4, ventana_fmm=500,
               margen_trigger_ms=0):
    """
    Carga el fichero MVC, aplica el mismo preprocesamiento que a la señal de contracción
    (recorte por trigger si existe, filtro pasa banda, rectificado, media móvil) y
    devuelve el valor máximo de la envolvente por cada canal.

    Args:
        ruta_mvc (str): Ruta al fichero CSV de la contracción MVC.
        fs (float): Frecuencia de muestreo en Hz.
        f_low (float): Frecuencia de corte inferior del filtro pasa banda, en Hz.
        f_high (float): Frecuencia de corte superior del filtro pasa banda, en Hz.
        orden (int): Orden del filtro pasa banda.
        ventana_fmm (int): Ventana de la media móvil en muestras.
        margen_trigger_ms (int): Margen en ms a descartar en los extremos del recorte por trigger.

    Returns:
        numpy.ndarray: Array de forma (n_canales,) con el valor máximo de la
            envolvente suavizada de cada canal durante la MVC.
    """
    _, _, emg_mvc, aux_mvc = carga_espacio_temporal(ruta_mvc, fs)

    # Recorte por trigger solo si el fichero tiene canal AUX
    if aux_mvc is not None:
        try:
            idx_ini, idx_fin = recortar_por_trigger(aux_mvc, fs, margen_ms=margen_trigger_ms)
            emg_mvc = emg_mvc[idx_ini:idx_fin, :]
            print(f'  MVC recortada por trigger: {emg_mvc.shape[0]} muestras')
        except ValueError:
            print('  MVC: no se detectaron flancos en AUX, se usa la grabación completa')
    else:
        print('  MVC: sin canal AUX, se usa la grabación completa')

    # Filtro pasa banda
    emg_mvc = aplicar_filtro_pasa_banda(emg_mvc, fs=fs, f_low=f_low, f_high=f_high, orden=orden)

    # Rectificado + media móvil canal a canal -> envolvente
    envolvente = calcular_envolvente_canales(emg_mvc, ventana_fmm)

    # Máximo de la envolvente por canal
    mvc_max = envolvente.max(axis=0)          # (n_canales,)
    mvc_max = np.clip(mvc_max, 1e-8, None)     # evitar división por cero
    print(f'  MVC cargada: {emg_mvc.shape[0]} muestras | '
          f'pico medio entre canales: {mvc_max.mean():.4f} V')
    return mvc_max


def normalizar_mvc(emg_canales, mvc_max):
    """
    Divide cada canal por el valor máximo MVC de ese mismo canal. Es una división por
    constante: no cambia la forma de la señal, solo su escala (de voltios a fracción de
    activación máxima), por eso es igualmente válida tanto para la envolvente (amplitud)
    como para la señal filtrada sin rectificar (frecuencia).

    Args:
        emg_canales (numpy.ndarray): Señal de forma (n_muestras, n_canales).
        mvc_max (numpy.ndarray): Array (n_canales,) con el pico MVC por canal,
            obtenido de `cargar_mvc`.

    Returns:
        numpy.ndarray: Señal normalizada de forma (n_muestras, n_canales), en la
            misma unidad relativa donde 1.0 equivale al pico MVC de ese canal.
    """
    return emg_canales / mvc_max[np.newaxis, :]   # (n_muestras, n_canales)


def plot_normalizacion_mvc(tiempo, emg_canales_pre, emg_canales_post, ruta_fichero, ruta_guardado, canal=0):
    """
    Compara un canal antes y después de la normalización MVC (Matplotlib), con una
    línea de referencia en el 100% MVC.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo en segundos.
        emg_canales_pre (numpy.ndarray): Envolvente (n_muestras, n_canales) antes de normalizar.
        emg_canales_post (numpy.ndarray): Envolvente (n_muestras, n_canales) después de normalizar.
        ruta_fichero (str): Ruta del archivo original.
        ruta_guardado (str): Directorio donde se guardará la imagen.
        canal (int): Índice de canal a visualizar (default: 0).
    """
    fig, axs = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    fig.suptitle(f'Normalización MVC — Canal {canal} ({os.path.basename(ruta_fichero)})', fontsize=14)

    axs[0].plot(tiempo, emg_canales_pre[:, canal], color='steelblue', linewidth=0.7)
    axs[0].set_title('Antes de normalizar')
    axs[0].set_ylabel('Amplitud (V)')

    axs[1].plot(tiempo, emg_canales_post[:, canal], color='darkorange', linewidth=0.7)
    axs[1].axhline(1.0, color='gray', linestyle='--', linewidth=1, label='100% MVC')
    axs[1].set_title('Normalizado por MVC (fracción de activación máxima)')
    axs[1].set_xlabel('Tiempo (s)')
    axs[1].set_ylabel('% MVC')
    axs[1].legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'mvc_norm_{nombre}.png'))
    # plt.show()


def plotly_normalizacion_mvc(tiempo, emg_canales_pre, emg_canales_post, ruta_fichero, canal=0):
    """
    Versión interactiva (Plotly) de la comparativa antes/después de la normalización MVC.

    Args:
        tiempo (numpy.ndarray): Vector de tiempo en segundos.
        emg_canales_pre (numpy.ndarray): Envolvente (n_muestras, n_canales) antes de normalizar.
        emg_canales_post (numpy.ndarray): Envolvente (n_muestras, n_canales) después de normalizar.
        ruta_fichero (str): Ruta del archivo original.
        canal (int): Índice de canal a visualizar (default: 0).
    """
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                         subplot_titles=('Antes de normalizar',
                                         'Normalizado por MVC (fracción de activación máxima)'))
    fig.add_trace(go.Scatter(x=tiempo, y=emg_canales_pre[:, canal], mode='lines',
                              line=dict(color='steelblue', width=0.8), name='Sin normalizar'),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=tiempo, y=emg_canales_post[:, canal], mode='lines',
                              line=dict(color='darkorange', width=0.8), name='Normalizado'),
                  row=2, col=1)
    fig.add_hline(y=1.0, line=dict(color='gray', dash='dash', width=1),
                  annotation_text='100% MVC', annotation_position='top left', row=2, col=1)
    fig.update_yaxes(title_text='Amplitud (V)', row=1, col=1)
    fig.update_yaxes(title_text='% MVC', row=2, col=1)
    fig.update_xaxes(title_text='Tiempo (s)', row=2, col=1)
    fig.update_layout(title_text=f'Normalización MVC — Canal {canal} ({os.path.basename(ruta_fichero)})',
                       height=500, width=1200, showlegend=False)
    # fig.show()


#######################################
# MNF (Frecuencia Media)
#######################################

def mnf_ventana(senal, fs, tam_ventana):
    """
    Calcula la Frecuencia Media (MNF) de una señal dividiéndola en ventanas temporales.

    Args:
        senal (numpy.ndarray): Señal EMG a analizar (filtrada, normalizada por MVC).
        fs (int): Frecuencia de muestreo en Hz.
        tam_ventana (float): Tamaño de cada ventana temporal en segundos.

    Returns:
        tuple: Lista de valores MNF por ventana y lista de las marcas de tiempo centrales de cada ventana.
    """
    muestras_por_ventana = int(tam_ventana * fs)
    n_ventanas = len(senal) // muestras_por_ventana

    lista_mnf = []
    lista_tiempos = []

    for i in range(n_ventanas):
        inicio = i * muestras_por_ventana
        fin = inicio + muestras_por_ventana
        fragmento = senal[inicio:fin]

        frag_centrado = fragmento - np.mean(fragmento)
        fft_valores = rfft(frag_centrado)
        psd = np.abs(fft_valores) ** 2
        frecuencias = rfftfreq(len(frag_centrado), d=1 / fs)

        mnf = np.sum(frecuencias * psd) / np.sum(psd)

        lista_mnf.append(mnf)
        lista_tiempos.append((inicio + fin) / (2 * fs))

    return lista_mnf, lista_tiempos


def plot_mnf(tiempos_mnf, mnf, ruta_fichero, ruta_guardado):
    """
    Genera y guarda un gráfico (Matplotlib) de la evolución de la Frecuencia Media (MNF).

    Args:
        tiempos_mnf (list): Tiempos centrales de cada ventana.
        mnf (list): Valores de Frecuencia Media calculados.
        ruta_fichero (str): Ruta del archivo original.
        ruta_guardado (str): Directorio donde se guardará la imagen.
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle(f'Evolución de la Frecuencia Media (MNF) ({os.path.basename(ruta_fichero)})', fontsize=14)

    ax.plot(tiempos_mnf, mnf, color='blue', linewidth=1.5)
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Frecuencia Media (Hz)')
    ax.grid(True)

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'mnf_{nombre}.png'))
    # plt.show()


def plotly_mnf(tiempos_mnf, mnf, ruta_fichero):
    """
    Genera un gráfico interactivo (Plotly) de la evolución de la Frecuencia Media (MNF).

    Args:
        tiempos_mnf (list): Tiempos centrales de cada ventana.
        mnf (list): Valores de Frecuencia Media calculados.
        ruta_fichero (str): Ruta del archivo original.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=tiempos_mnf, y=mnf, mode='lines',
        line=dict(color='blue', width=1.5)
    ))

    fig.update_layout(
        title=dict(
            text=f'Evolución de la Frecuencia Media (MNF) ({os.path.basename(ruta_fichero)})',
            font=dict(size=14)
        ),
        xaxis_title='Tiempo (s)',
        yaxis_title='Frecuencia Media (Hz)',
        width=1200, height=400,
        xaxis=dict(showgrid=True),
        yaxis=dict(showgrid=True)
    )
    # fig.show()


#######################################
# FFT global
#######################################

def fft_global(emg_global, fs):
    """
    Calcula la Transformada Rápida de Fourier (FFT) de la señal completa.

    Args:
        emg_global (numpy.ndarray): Señal EMG global (filtrada, normalizada por MVC).
        fs (int): Frecuencia de muestreo en Hz.

    Returns:
        tuple: Vector de frecuencias y su correspondiente vector de amplitudes.
    """
    emg_centrado = emg_global - np.mean(emg_global)
    fft = rfft(emg_centrado)
    amplitud = np.abs(fft)
    frecuencias = rfftfreq(len(emg_centrado), d=1 / fs)
    return frecuencias, amplitud


def plot_fft(frecuencias, amplitud, ruta_fichero, ruta_guardado, f_high=500.0):
    """
    Genera y guarda el espectro de frecuencias usando Matplotlib.

    Args:
        frecuencias (numpy.ndarray): Vector de frecuencias devuelto por la FFT.
        amplitud (numpy.ndarray): Magnitudes correspondientes a las frecuencias.
        ruta_fichero (str): Ruta del archivo original.
        ruta_guardado (str): Directorio donde se guardará la imagen.
        f_high (float): Límite superior del eje X, en Hz (banda del filtro pasa banda).
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle(
        f'Espectro de Frecuencias (Amplitud / Frecuencia) ({os.path.basename(ruta_fichero)})',
        fontsize=14
    )

    ax.plot(frecuencias, amplitud, color='blue', linewidth=0.8)
    ax.set_xlabel('Frecuencia (Hz)')
    ax.set_ylabel('Amplitud / Magnitud')
    ax.set_xlim(0, f_high)  # Acotamos a la banda del filtro pasa banda
    ax.grid(True)

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'fft_{nombre}.png'))
    # plt.show()


def plotly_fft(frecuencias, amplitud, ruta_fichero, f_high=500.0):
    """
    Genera un gráfico interactivo (Plotly) del espectro de frecuencias.

    Args:
        frecuencias (numpy.ndarray): Vector de frecuencias devuelto por la FFT.
        amplitud (numpy.ndarray): Magnitudes correspondientes a las frecuencias.
        ruta_fichero (str): Ruta del archivo original.
        f_high (float): Límite superior del eje X, en Hz (banda del filtro pasa banda).
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=frecuencias, y=amplitud, mode='lines',
        line=dict(color='blue', width=0.8)
    ))

    fig.update_layout(
        title=dict(
            text=f'Espectro de Frecuencias (Amplitud / Frecuencia) ({os.path.basename(ruta_fichero)})',
            font=dict(size=14)
        ),
        xaxis=dict(title='Frecuencia (Hz)', range=[0, f_high], showgrid=True),
        yaxis=dict(title='Amplitud / Magnitud', showgrid=True),
        width=1200, height=400
    )
    # fig.show()


#######################################
# Espectrograma (STFT)
#######################################

def calcular_espectograma(emg_global, fs, nperseg, noverlap):
    """
    Calcula el espectrograma de la señal utilizando la Transformada de Fourier a Corto Tiempo (STFT).

    Args:
        emg_global (numpy.ndarray): Señal EMG global (filtrada, normalizada por MVC).
        fs (int): Frecuencia de muestreo en Hz.
        nperseg (int): Longitud de cada segmento.
        noverlap (int): Número de puntos de superposición entre segmentos.

    Returns:
        tuple: Array de frecuencias de muestra (f), array de tiempos (t_stft) y espectro (Sxx).
    """
    emg_centrado = emg_global - np.mean(emg_global)
    f, t_stft, Sxx = spectrogram(emg_centrado, fs=fs, nperseg=nperseg, noverlap=noverlap)
    return f, t_stft, Sxx


def plot_espectograma(f, t, Sxx, ruta_fichero, ruta_guardado, f_high=500.0):
    """
    Genera y guarda una representación visual (Heatmap) del espectrograma usando Matplotlib.

    Args:
        f (numpy.ndarray): Array de frecuencias.
        t (numpy.ndarray): Array de tiempos de los segmentos.
        Sxx (numpy.ndarray): Espectrograma.
        ruta_fichero (str): Ruta del archivo original.
        ruta_guardado (str): Directorio donde se guardará la imagen.
        f_high (float): Límite superior del eje Y, en Hz (banda del filtro pasa banda).
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle(
        f'Análisis del Espectrograma en el Tiempo (STFT) ({os.path.basename(ruta_fichero)})',
        fontsize=14
    )

    pcm = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), cmap='Blues')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Frecuencia (Hz)')
    ax.set_ylim(0, f_high)
    fig.colorbar(pcm, ax=ax, label='Potencia (dB)')

    plt.tight_layout()
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    plt.savefig(os.path.join(ruta_guardado, f'espectograma_{nombre}.png'))
    # plt.show()


def plotly_espectograma(f, t, Sxx, ruta_fichero, f_high=500.0):
    """
    Genera un Heatmap interactivo (Plotly) del espectrograma de la señal.

    Args:
        f (numpy.ndarray): Array de frecuencias.
        t (numpy.ndarray): Array de tiempos de los segmentos.
        Sxx (numpy.ndarray): Espectrograma.
        ruta_fichero (str): Ruta del archivo original.
        f_high (float): Límite superior del eje Y, en Hz (banda del filtro pasa banda).
    """
    z_data = 10 * np.log10(Sxx + 1e-10)

    fig = go.Figure(data=go.Heatmap(
        z=z_data, x=t, y=f,
        colorscale='Blues',
        colorbar=dict(title='Potencia (dB)')
    ))

    fig.update_layout(
        title=dict(
            text=f'Análisis del Espectrograma en el Tiempo (STFT) ({os.path.basename(ruta_fichero)})',
            font=dict(size=14)
        ),
        xaxis_title='Tiempo (s)',
        yaxis_title='Frecuencia (Hz)',
        yaxis=dict(range=[0, f_high]),
        width=1200, height=400
    )
    # fig.show()


#######################################
# Espectrograma multicanal -> X = [Frecuencia, Tiempo, Canales]
#######################################

def calcular_espectrogramas_multicanal(emg_canales, fs, nperseg, noverlap):
    """
    Calcula el espectrograma (STFT) de cada uno de los canales por separado y los apila
    en un único array 3D, listo para usarse como entrada (X) [Frecuencia, Tiempo, Canales].

    IMPORTANTE: `emg_canales` debe ser la señal FILTRADA (banda 8-500 Hz) y normalizada por
    MVC, sin rectificar ni suavizar. Si se usara la envolvente aquí, la media móvil actúa
    como un filtro paso-bajo agresivo y los espectrogramas resultantes quedarían prácticamente
    vacíos de contenido útil por encima de unos pocos Hz.

    Args:
        emg_canales (numpy.ndarray): Matriz (n_muestras, n_canales) con la señal de cada canal.
        fs (int): Frecuencia de muestreo en Hz.
        nperseg (int): Longitud de cada segmento STFT.
        noverlap (int): Número de puntos de solapamiento entre segmentos.

    Returns:
        tuple:
            - numpy.ndarray: Array de frecuencias (f), igual para todos los canales.
            - numpy.ndarray: Array de tiempos (t), igual para todos los canales.
            - numpy.ndarray: Array 3D Sxx_multicanal de forma (n_frecuencias, n_ventanas, n_canales).
    """
    n_canales = emg_canales.shape[1]
    espectrogramas = []

    f = t = None
    for c in range(n_canales):
        canal = emg_canales[:, c]
        canal_centrado = canal - np.mean(canal)
        f, t, Sxx_canal = spectrogram(canal_centrado, fs=fs, nperseg=nperseg, noverlap=noverlap)
        espectrogramas.append(Sxx_canal)

    # (n_frecuencias, n_ventanas, n_canales)
    Sxx_multicanal = np.stack(espectrogramas, axis=-1)
    return f, t, Sxx_multicanal


#######################################
# Etiquetas por porcentaje de tiempo relativo -> y = t_actual / t_total_hasta_fallo
#######################################

def calcular_etiquetas_tiempo(t, duracion_total):
    """
    Calcula la etiqueta de cada ventana como el porcentaje de tiempo transcurrido respecto
    al tiempo total de la contracción (ya recortada por trigger).

    y = segundo_actual_de_la_ventana / tiempo_total_de_la_contraccion

    De este modo la etiqueta evoluciona linealmente desde 0.0 (inicio de la contracción)
    hasta 1.0 (fin de la contracción / fallo muscular).

    Args:
        t (numpy.ndarray): Tiempos centrales de cada ventana del espectrograma, referenciados
            al inicio del recorte (t=0 en el primer muestra tras el trigger).
        duracion_total (float): Duración total de la contracción recortada en segundos.

    Returns:
        numpy.ndarray: Array 1D de etiquetas en el rango [0.0, 1.0], una por cada ventana de Sxx.
    """
    etiquetas = np.asarray(t) / duracion_total
    etiquetas = np.clip(etiquetas, 0.0, 1.0)
    return etiquetas


#######################################
# Guardado
#######################################

def guardar_dataset(f, t, Sxx_multicanal, etiquetas, ruta_fichero, out_dir, metadata=None):
    """
    Empaqueta y guarda el espectrograma multicanal junto con sus etiquetas de tiempo relativo en
    un archivo comprimido (.npz), dejándolo listo para alimentar una red.

    Entrada (X): espectrograma de cada uno de los 64 canales, forma (n_frecuencias, n_ventanas, n_canales).
    Salida (y): porcentaje de tiempo transcurrido hasta el fallo, forma (n_ventanas,), en [0.0, 1.0].

    Se incluye también el metadata del sujeto (si se proporciona) para permitir
    splits por sujeto sin necesidad de recurrir al CSV original.

    Args:
        f (numpy.ndarray): Array de frecuencias (eje Y de cada imagen Frecuencia x Tiempo).
        t (numpy.ndarray): Array de tiempos de cada ventana (eje X de cada imagen Frecuencia x Tiempo).
        Sxx_multicanal (numpy.ndarray): Array 3D (n_frecuencias, n_ventanas, n_canales) — entrada (X).
        etiquetas (numpy.ndarray): Array 1D (n_ventanas,) con el porcentaje de tiempo relativo — salida (y).
        ruta_fichero (str): Ruta del archivo original CSV, usada para extraer el nombre base.
        out_dir (str): Directorio de destino donde se guardará el archivo .npz.
        metadata (dict | None): Diccionario opcional con información del sujeto. Campos esperados:
            subject_id, weight_kg, sex, height_cm, arm_perimeter_cm, laterality, injuries.
    """
    nombre = os.path.splitext(os.path.basename(ruta_fichero))[0]
    ruta_salida = os.path.join(out_dir, f"{nombre}.npz")

    meta = metadata or {}
    np.savez(
        ruta_salida,
        X=Sxx_multicanal,              # (n_frecuencias, n_ventanas, n_canales)
        f=f,                           # eje de frecuencias
        t=t,                           # eje temporal (referenciado al inicio de la contracción)
        y=etiquetas,                   # (n_ventanas,) — % de tiempo hasta el fallo, 0.0 a 1.0
        #  Metadata del sujeto
        subject_id=np.array([meta.get('subject_id', 'unknown')]),
        weight_kg=np.array([meta.get('weight_kg', np.nan)]),
        sex=np.array([meta.get('sex', 'unknown')]),
        height_cm=np.array([meta.get('height_cm', np.nan)]),
        arm_perimeter_cm=np.array([meta.get('arm_perimeter_cm', np.nan)]),
        laterality=np.array([meta.get('laterality', 'unknown')]),
        injuries=np.array([meta.get('injuries', 'unknown')]),
    )
    print(f'Dataset guardado en: {ruta_salida}')


#######################################
# Main
#######################################

def main(args):
    """
    Flujo principal de ejecución: carga de datos, recorte por trigger, filtro pasa banda,
    rectificado + envolvente, normalización por MVC, métricas de frecuencia (MNF/FFT/
    espectrograma) y construcción + guardado del dataset multicanal. Crea el directorio
    de salida si este no existe.

    Args:
        args (argparse.Namespace): Argumentos de línea de comandos procesados.
    """
    os.makedirs(args.out_dir, exist_ok=True)
    noverlap = int(args.nperseg * 0.75)

    #  Carga completa (tiempo + señal global + 64 canales + AUX)
    tiempo, emg_global, emg_canales, aux = carga_espacio_temporal(args.fichero, args.fs)

    #  Recorte por trigger
    idx_inicio, idx_fin = recortar_por_trigger(aux, args.fs, margen_ms=args.margen_trigger_ms)

    #  Corrección del retardo del trigger final: el trigger se dispara unos segundos
    #  después de que el sujeto termine realmente la contracción. --recorte_final_s
    #  tiene prioridad; si no se indica, se busca en --tabla_recortes por sujeto+sesión
    #  (sesión/carga inferida del nombre del fichero, p.ej. 'S007_8.csv' -> sujeto=7, sesión=8).
    recorte_final_s = args.recorte_final_s
    if recorte_final_s is None and args.tabla_recortes:
        id_sujeto, sesion = extraer_sujeto_y_sesion(args.fichero)
        tabla = cargar_tabla_recortes(args.tabla_recortes)
        clave = (id_sujeto, sesion)
        if clave in tabla:
            recorte_final_s = tabla[clave]
            print(f'  Corrección de trigger: sujeto {id_sujeto}, sesión {sesion}kg -> '
                  f'recortando {recorte_final_s:.2f}s del final (tabla: {args.tabla_recortes})')
        else:
            recorte_final_s = 0.0
            print(f'  [!] Sujeto/sesión {clave} no encontrado en {args.tabla_recortes}; '
                  'no se aplica corrección de trigger para este fichero.')
    elif recorte_final_s is None:
        recorte_final_s = 0.0

    if recorte_final_s > 0:
        muestras_recorte = int(round(recorte_final_s * args.fs))
        duracion_bruta = (idx_fin - idx_inicio) / args.fs
        idx_fin_corregido = max(idx_inicio + 1, idx_fin - muestras_recorte)
        if muestras_recorte >= (idx_fin - idx_inicio):
            print(f'  [!] Aviso: la corrección ({recorte_final_s:.2f}s) es mayor o igual que la '
                  f'duración detectada por trigger ({duracion_bruta:.2f}s) para {args.fichero}. '
                  'Revisa la tabla de recortes; se limita el recorte para no vaciar la contracción.')
        idx_fin = idx_fin_corregido

    duracion_total = (idx_fin - idx_inicio) / args.fs
    sufijo_recorte = f' [-{recorte_final_s:.2f}s por corrección de trigger]' if recorte_final_s > 0 else ''
    print(f'Contracción: {tiempo[idx_inicio]:.3f}s — {tiempo[idx_fin - 1]:.3f}s ({duracion_total:.2f}s){sufijo_recorte}')

    plot_trigger(tiempo, aux, idx_inicio, idx_fin, args.fichero, args.out_dir)

    # A partir de aquí trabajamos solo con el segmento de la contracción
    tiempo = tiempo[idx_inicio:idx_fin] - tiempo[idx_inicio]   # t=0 en el inicio
    emg_global = emg_global[idx_inicio:idx_fin]
    emg_canales = emg_canales[idx_inicio:idx_fin, :]

    #  Filtro pasa banda
    emg_global_cruda = emg_global.copy()  # guardar para el plot comparativo
    emg_global = aplicar_filtro_pasa_banda(emg_global, fs=args.fs, f_low=args.f_low,
                                            f_high=args.f_high, orden=args.orden)
    emg_canales = aplicar_filtro_pasa_banda(emg_canales, fs=args.fs, f_low=args.f_low,
                                             f_high=args.f_high, orden=args.orden)
    print(f'Filtro pasa banda aplicado | emg_global: {emg_global.shape} | emg_canales: {emg_canales.shape}')

    plot_senal_filtrada(tiempo, emg_global_cruda, emg_global, args.fichero, args.out_dir)
    plotly_senal_filtrada(tiempo, emg_global_cruda, emg_global, args.fichero)
    plot_verificacion_filtro(emg_global_cruda, emg_global, args.fs, args.fichero, args.out_dir,
                              f_low=args.f_low, f_high=args.f_high)

    plot_hd_emg(tiempo, emg_global, args.fichero, args.out_dir)
    plotly_hd_emg(tiempo, emg_global, args.fichero, args.out_dir)

    #  Rectificado + envolvente (media móvil)
    emg_canales_env = calcular_envolvente_canales(emg_canales, args.ventana_fmm)  # (n_muestras, 64)
    emg_suavizada = filtro_mm(emg_global, args.ventana_fmm)                        # señal global suavizada
    print(f'Rectificado y envolvente calculados | emg_canales_env: {emg_canales_env.shape}')

    plot_filtro_mm(tiempo, emg_global, emg_suavizada, args.ventana_fmm, args.fichero, args.out_dir)
    plotly_filtro_mm(tiempo, emg_global, emg_suavizada, args.ventana_fmm, args.fichero)

    #  Normalización por MVC
    mvc_max = cargar_mvc(args.ruta_mvc, fs=args.fs, f_low=args.f_low, f_high=args.f_high,
                          orden=args.orden, ventana_fmm=args.ventana_fmm,
                          margen_trigger_ms=args.margen_trigger_ms)

    # Envolvente normalizada -> uso: plots de amplitud / activación en % MVC
    emg_canales_norm = normalizar_mvc(emg_canales_env, mvc_max)

    # Señal FILTRADA (sin rectificar/suavizar) normalizada -> uso: MNF, FFT, espectrograma
    # y espectrogramas multicanal para la red (conserva el contenido en frecuencia).
    emg_canales_filt_norm = normalizar_mvc(emg_canales, mvc_max)
    emg_global_filt_norm = emg_canales_filt_norm.mean(axis=1)

    print(f'Normalización MVC aplicada | envolvente (amplitud): '
          f'[{emg_canales_norm.min():.3f}, {emg_canales_norm.max():.3f}] | '
          f'señal filtrada (frecuencia): [{emg_canales_filt_norm.min():.3f}, {emg_canales_filt_norm.max():.3f}]')

    plot_normalizacion_mvc(tiempo, emg_canales_env, emg_canales_norm, args.fichero, args.out_dir,
                            canal=args.canal_ejemplo)
    plotly_normalizacion_mvc(tiempo, emg_canales_env, emg_canales_norm, args.fichero,
                              canal=args.canal_ejemplo)

    #  MNF sobre la señal global filtrada y normalizada por MVC
    mnf, tiempos_mnf = mnf_ventana(emg_global_filt_norm, fs=args.fs, tam_ventana=args.ventana_mnf)
    plot_mnf(tiempos_mnf, mnf, args.fichero, args.out_dir)
    plotly_mnf(tiempos_mnf, mnf, args.fichero)

    #  FFT global (sobre la misma señal filtrada normalizada)
    frecuencias, amplitud = fft_global(emg_global_filt_norm, args.fs)
    plot_fft(frecuencias, amplitud, args.fichero, args.out_dir, f_high=args.f_high)
    plotly_fft(frecuencias, amplitud, args.fichero, f_high=args.f_high)

    #  Espectrograma global (visualización de referencia, misma señal)
    f_global, t_global, Sxx_global = calcular_espectograma(
        emg_global_filt_norm, args.fs, args.nperseg, noverlap
    )
    plot_espectograma(f_global, t_global, Sxx_global, args.fichero, args.out_dir, f_high=args.f_high)
    plotly_espectograma(f_global, t_global, Sxx_global, args.fichero, f_high=args.f_high)

    #  Dataset multicanal
    # X = espectrograma de cada uno de los 64 canales FILTRADOS y normalizados por MVC
    # -> (n_frecuencias, n_ventanas, 64)
    f, t, Sxx_multicanal = calcular_espectrogramas_multicanal(
        emg_canales_filt_norm, args.fs, args.nperseg, noverlap
    )

    # y = porcentaje de tiempo transcurrido dentro de la contracción (0.0 inicio -> 1.0 fallo)
    etiquetas = calcular_etiquetas_tiempo(t, duracion_total)

    #  Metadata del sujeto (opcional, pasada por argumento)
    metadata = {
        'subject_id': args.subject_id,
        'weight_kg': args.weight_kg,
        'sex': args.sex,
        'height_cm': args.height_cm,
        'arm_perimeter_cm': args.arm_perimeter_cm,
        'laterality': args.laterality,
        'injuries': args.injuries,
    }

    guardar_dataset(f, t, Sxx_multicanal, etiquetas, args.fichero, args.out_dir, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocesamiento HD-EMG: recorte por trigger, filtro pasa banda, "
                    "rectificado + envolvente, normalización por MVC, MNF, FFT, "
                    "espectrograma y dataset multicanal para la red."
    )
    parser.add_argument(
        "--fichero", type=str, default="./S001/S001_10.csv",
        help="Ruta al fichero CSV de la contracción a procesar (default: ./S001/S001_10.csv)"
    )
    parser.add_argument(
        "--ruta_mvc", type=str, default="./S001/S001_10_MVC.csv",
        help="Ruta al fichero CSV de la MVC del mismo sujeto y carga "
             "(default: ./S001/S001_10_MVC.csv)"
    )
    parser.add_argument(
        "--out_dir", type=str, default="./resultados",
        help="Directorio de salida para las figuras y el dataset (default: ./resultados)"
    )
    parser.add_argument(
        "--fs", type=int, default=2000,
        help="Frecuencia de muestreo en Hz (default: 2000)"
    )
    parser.add_argument(
        "--f_low", type=float, default=8.0,
        help="Frecuencia de corte inferior del filtro pasa banda, en Hz (default: 8.0)"
    )
    parser.add_argument(
        "--f_high", type=float, default=500.0,
        help="Frecuencia de corte superior del filtro pasa banda, en Hz (default: 500.0)"
    )
    parser.add_argument(
        "--orden", type=int, default=4,
        help="Orden del filtro pasa banda Butterworth (default: 4)"
    )
    parser.add_argument(
        "--ventana_fmm", type=int, default=500,
        help="Tamaño de ventana del filtro/envolvente de media móvil en muestras (default: 500)"
    )
    parser.add_argument(
        "--ventana_mnf", type=float, default=1.0,
        help="Tamaño de ventana MNF en segundos (default: 1.0)"
    )
    parser.add_argument(
        "--nperseg", type=int, default=1024,
        help="Muestras por segmento para el espectrograma STFT (default: 1024)"
    )
    parser.add_argument(
        "--margen_trigger_ms", type=int, default=0,
        help="Margen en ms a descartar en los extremos del recorte por trigger (default: 0)"
    )
    parser.add_argument(
        "--canal_ejemplo", type=int, default=0,
        help="Índice del canal usado como ejemplo en los plots de normalización MVC (default: 0)"
    )
    parser.add_argument(
        "--tabla_recortes", type=str, default=None,
        help="Ruta a la tabla de correcciones de recorte final por sujeto+sesión "
             "(columnas 'ID sujeto | Sesion | Tiempo (s)', ver cargar_tabla_recortes). "
             "Si se indica, sujeto y sesión se infieren del nombre de --fichero "
             "y el recorte se busca automáticamente. Ignorado si se pasa --recorte_final_s."
    )
    parser.add_argument(
        "--recorte_final_s", type=float, default=None,
        help="Segundos a recortar manualmente del final de la contracción (tras el trigger), "
             "para corregir el retardo entre el fin real del ejercicio y el trigger. "
             "Tiene prioridad sobre --tabla_recortes. Por defecto no se recorta nada."
    )

    parser.add_argument("--subject_id", type=str, default="unknown")
    parser.add_argument("--weight_kg", type=float, default=float('nan'))
    parser.add_argument("--sex", type=str, default="unknown")
    parser.add_argument("--height_cm", type=float, default=float('nan'))
    parser.add_argument("--arm_perimeter_cm", type=float, default=float('nan'))
    parser.add_argument("--laterality", type=str, default="unknown")
    parser.add_argument("--injuries", type=str, default="unknown")

    args = parser.parse_args()
    main(args)